import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from safetensors import safe_open
from safetensors.torch import save_file
import torch

from weight_space_decoder import generated_movement as movement
from weight_space_decoder.grasp_camera import camera_inputs
from weight_space_decoder.grasp_pickup import Pickup
from weight_space_decoder.grasp_table import saturation_filter
from weight_space_decoder.grasp_transfer import features
from weight_space_decoder.so101 import JOINTS


def example(seed):
    generator = torch.Generator().manual_seed(seed)
    return {name: torch.rand(shape, generator=generator) + .5 if name.endswith("scale")
            else torch.randn(shape, generator=generator) * .1
            for name, shape in movement.shapes().items()}


def reference(state, x):
    """Run the original pickup and the ten-input transfer one policy at a time."""
    with torch.device("meta"):
        model = Pickup(62)
    pickup = {k.removeprefix("pickup."): v for k, v in state.items() if k.startswith("pickup.")}
    path = torch.func.functional_call(model, pickup, (x,), strict=True)
    z = (features(path).float() - state["transfer.center"]) / state["transfer.scale"]
    tail = state["transfer.mean"] + z @ state["transfer.coefficients"]
    return torch.cat((path, tail.reshape(len(x), 88, 6)), dim=1)


class GeneratedMovementTests(unittest.TestCase):
    def test_round_trip_layout_and_batch_gradients_match_training(self):
        states = [example(i) for i in range(3)]
        # Insertion order in a safetensors file is not the generator output order.
        flat = torch.stack([movement.flatten(dict(reversed(s.items()))) for s in states])
        self.assertEqual(movement.flat_size(), 24_800)
        self.assertEqual(flat.shape, (3, 24_800))
        for key, values in movement.unpack(flat).items():
            self.assertTrue(torch.equal(values, torch.stack([s[key] for s in states])))

        x = torch.randn(3, 5, 18, generator=torch.Generator().manual_seed(123), requires_grad=True)
        got = movement.predict(flat.requires_grad_(), x)
        self.assertEqual(got.shape, (3, 5, 150, 6))
        self.assertEqual(got.dtype, torch.float32)
        expected = []
        for s, inputs in zip(states, x, strict=True):
            for value in s.values():
                value.requires_grad_()
            expected.append(reference(s, inputs))
        expected = torch.stack(expected)
        torch.testing.assert_close(got, expected, rtol=1e-5, atol=1e-6)

        # A loss on the transfer alone must reach the generated pickup weights too.
        got[:, :, 62:].square().sum().backward()
        input_grad = x.grad
        x.grad = None
        expected[:, :, 62:].square().sum().backward()
        torch.testing.assert_close(input_grad, x.grad, rtol=1e-4, atol=1e-5)
        for key, gradient in movement.unpack(flat.grad).items():
            self.assertTrue(gradient.isfinite().all() and gradient.any(), key)
            torch.testing.assert_close(gradient, torch.stack([s[key].grad for s in states]),
                                       rtol=1e-4, atol=1e-5)

    def test_standalone_policy_uses_filtered_wrist_and_raw_radian_targets(self):
        state = example(5)
        state["transfer.mean"][0] = 8.0
        weights = movement.flatten(state)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "policy.safetensors"
            movement.save_policy(weights, path)
            with safe_open(path, framework="pt") as f:
                self.assertEqual(set(f.keys()), set(state))
                schema = json.loads(f.metadata()["generated_movement"])
                self.assertEqual(schema["joints"], list(JOINTS))
                self.assertEqual(schema["units"], "radians")
            loaded = movement.load_policy(path)
        self.assertTrue(torch.equal(loaded, weights))
        wrist = np.zeros((256, 256, 3), dtype=np.uint8)
        wrist[15, 10] = (200, 150, 150)  # Colored background excluded by saturation.
        wrist[1, 1] = (250, 0, 0)
        start = np.arange(6) / 10
        x = camera_inputs(start[None], saturation_filter(wrist)[None])
        actual = movement.plan(loaded, start, wrist)
        self.assertEqual(actual.shape, (150, 6))
        self.assertEqual(actual.dtype, np.float32)
        self.assertGreater(actual[62, 0], 2)
        np.testing.assert_allclose(actual, reference(state, x)[0].numpy(), rtol=1e-5, atol=1e-6)

    def test_feedback_round_trip_keeps_independent_corrections_and_identical_initial_plans(self):
        base = example(7)
        initial = movement.flatten(base)
        self.assertEqual(movement.flat_size(feedback=True), 25_576)
        self.assertEqual(movement.shapes(feedback=True), movement.shapes() | {
            "feedback.weight": (775,), "feedback.bias": (1,),
        })

        # Select one joint, planned pan and one blue cell from the second raw RGB view.
        weight = torch.zeros(775)
        weight[4] = .25
        weight[6] = .5
        weight[7 + (2 * 16 + 3) * 3 + 2] = .25
        policies = []
        with TemporaryDirectory() as tmp:
            for sign in (-1, 1):
                state = base | {"feedback.weight": sign * weight, "feedback.bias": torch.tensor([sign * .01])}
                flat = movement.flatten(dict(reversed(state.items())))
                self.assertTrue(torch.equal(flat[:movement.flat_size()], initial))
                path = Path(tmp) / f"policy-{sign}.safetensors"
                movement.save_policy(flat, path)
                with safe_open(path, framework="pt") as f:
                    self.assertEqual(set(f.keys()), set(state))
                    schema = json.loads(f.metadata()["generated_movement"])
                    self.assertEqual(schema["feedback_frame"], 88)
                    self.assertEqual(schema["feedback_full_frame"], 100)
                loaded = movement.load_policy(path)
                self.assertTrue(torch.equal(loaded, flat))
                policies.append(loaded)
        stacked = torch.stack(policies)
        self.assertTrue(torch.equal(movement.unpack(stacked)["feedback.weight"], torch.stack([-weight, weight])))
        x = torch.ones(2, 3, 18)
        self.assertTrue(torch.equal(movement.predict(stacked, x), movement.predict(initial.expand(2, -1), x)))

        wrist = np.zeros((256, 256, 3), dtype=np.uint8)
        wrist[32:48, 48:64] = (100, 100, 128)
        state = np.zeros(6)
        state[4] = .2
        path = np.zeros((150, 6))
        path[100, 0] = .1
        original = path.copy()
        np.testing.assert_array_equal(movement.adjust(initial, path, state, wrist), original)
        first = movement.plan(initial, state, wrist)
        for sign, policy in zip((-1, 1), policies, strict=True):
            np.testing.assert_array_equal(movement.plan(policy, state, wrist), first)
            adjusted = movement.adjust(policy, path, state, wrist)
            delta = sign * (.01 + .25 * .2 + .5 * .1 + .25 * 128 / 255)
            expected = original.copy()
            expected[88:, 0] += delta * np.r_[np.linspace(0., 1., 13), np.ones(49)]
            np.testing.assert_allclose(adjusted, expected, atol=1e-7)
            np.testing.assert_array_equal(path, original)
            saturated = movement.adjust(policy, path, state * 20, wrist)
            np.testing.assert_allclose(saturated[100:, 0] - original[100:, 0], sign * .3)

    def test_feedback_tensors_and_camera_metadata_must_agree(self):
        base = example(9)
        weights = base | {"feedback.weight": torch.zeros(775), "feedback.bias": torch.zeros(1)}
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "policy.safetensors"
            movement.save_policy(movement.flatten(weights), path)
            with safe_open(path, framework="pt") as f:
                metadata = f.metadata()
            save_file(base, path, metadata=metadata)
            with self.assertRaisesRegex(ValueError, "metadata"):
                movement.load_policy(path)
            weights["feedback.bias"][0] = float("nan")
            save_file(weights, path, metadata=metadata)
            with self.assertRaisesRegex(ValueError, "finite"):
                movement.load_policy(path)
            del weights["feedback.bias"]
            with self.assertRaisesRegex(ValueError, "Missing"):
                movement.flatten(weights)

    def test_invalid_files_are_rejected_at_save_and_load(self):
        weights = movement.flatten(example(2))
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "policy.safetensors"
            movement.save_policy(weights, path)
            with safe_open(path, framework="pt") as f:
                metadata = f.metadata()
            for key, bad in (("pickup.basis", float("nan")), ("transfer.mean", float("inf")),
                             ("transfer.scale", 0), ("pickup.x_scale", -1), ("pickup.y_scale", 0)):
                with self.subTest(key=key):
                    state = example(5)
                    state[key].flatten()[0] = bad
                    with self.assertRaises(ValueError):
                        movement.save_policy(movement.flatten(state), Path(tmp) / "bad")
                    save_file(state, path, metadata=metadata)
                    with self.assertRaises(ValueError):
                        movement.load_policy(path)
            state = example(3)
            schema = json.loads(metadata["generated_movement"])
            schema["joints"].reverse()
            save_file(state, path, metadata={"generated_movement": json.dumps(schema)})
            with self.assertRaisesRegex(ValueError, "metadata"):
                movement.load_policy(path)
            for value in (torch.zeros(10, 529), torch.zeros(10, 528, dtype=torch.float64)):
                save_file(state | {"transfer.coefficients": value}, path, metadata=metadata)
                with self.assertRaisesRegex(ValueError, "transfer.coefficients"):
                    movement.load_policy(path)
            with self.assertRaises(ValueError):
                movement.save_policy(weights[:-1], Path(tmp) / "invalid")
            with self.assertRaises(ValueError):
                movement.predict(weights[None], torch.zeros(2, 1, 18))
