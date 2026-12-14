"""Check the per-turn network and its complete standalone weight file."""

import json
import tempfile
import unittest
from pathlib import Path

import torch
from torch.nn import functional as F

from weight_space_decoder import vla_policy as vla


class VLATests(unittest.TestCase):
    def setUp(self):
        rng = torch.Generator().manual_seed(23)
        self.model = vla.VLA()
        self.channels = torch.randn(vla.VISION_WIDTH, 32, generator=rng) / vla.VISION_WIDTH**0.5
        self.weights = vla.pack(self.model.state_dict(), self.channels)
        self.system, self.command, self.other = F.normalize(
            torch.randn(3, 2, vla.TEXT_WIDTH, generator=rng), dim=-1
        )
        self.images = torch.randn(2, 5, 2, 64, vla.VISION_WIDTH, generator=rng)

    def test_common_initialization_gradient_and_weight_coverage(self):
        before = torch.random.get_rng_state()
        same = vla.VLA()
        self.assertTrue(torch.equal(torch.random.get_rng_state(), before))
        self.assertEqual(list(self.model.state_dict()), list(vla.SHAPES))
        images = (self.images @ self.channels).requires_grad_()
        actions, hidden = self.model(images, self.system, self.command)
        self.assertEqual(actions.shape, (2, 5, 6))
        self.assertEqual(hidden.shape, (1, 2, 48))
        actions[:, -1].square().sum().backward()
        # The last output has a path to both views from the first and final turns.
        self.assertTrue((images.grad.abs().sum((-1, -2)) > 0).all())
        for name, p in self.model.named_parameters():
            self.assertTrue(torch.equal(p, same.state_dict()[name]))
            self.assertTrue(torch.isfinite(p.grad).all(), name)
            self.assertGreater(p.grad.abs().sum(), 0, name)

    def test_reloaded_file_matches_training_sequence_and_changed_command(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.safetensors"
            vla.save(self.weights, path)
            loaded = vla.load(path)
        record = json.loads(bytes(loaded["schema"].tolist()))
        self.assertEqual(record["encoder"], vla.ENCODER)
        self.assertEqual(record["channels_sha256"], vla.channels_sha256(self.channels))
        self.assertEqual([k for k, _ in record["layers"]], list(vla.SHAPES))
        self.assertEqual(record["joints"], list(vla.JOINTS))
        policy = vla.Policy([loaded, loaded], self.system, self.command)
        commands = torch.stack([self.command] * 2 + [self.other] * 3, dim=1)
        expected, _ = self.model(self.images @ self.channels, self.system, commands)
        actual = torch.stack([
            policy.step(frame, instructions=self.other if t == 2 else None)
            for t, frame in enumerate(self.images.unbind(1))
        ], dim=1)
        torch.testing.assert_close(actual, expected)
        self.assertFalse(actual.requires_grad)
        self.assertEqual(actual.device.type, "cpu")
        policy.reset()
        torch.testing.assert_close(policy.step(self.images[:, 0], self.command), actual[:, 0])
        with self.assertRaises(ValueError):
            policy.step(self.images[:, 0] @ self.channels)

    def test_each_input_can_change_the_next_action(self):
        def second(view, system, command):
            policy = vla.Policy([self.weights] * 2, system, self.command)
            policy.step(self.images[:, 0])
            return policy.step(view, instructions=command)

        frame = self.images[:, 1]
        base = second(frame, self.system, self.command)
        for camera in (0, 1):
            swapped = frame.clone()
            swapped[:, camera] = frame[:, camera].flip(0)
            self.assertFalse(torch.allclose(base, second(swapped, self.system, self.command)))
        self.assertFalse(torch.allclose(base, second(frame, self.system, self.other)))
        self.assertFalse(torch.allclose(base, second(frame, self.other, self.command)))

    def test_distinct_weight_files_control_independent_batch_rows(self):
        changed = dict(self.weights)
        changed["action.bias"] = self.weights["action.bias"] + 0.25
        control = vla.Policy([self.weights] * 2, self.system, self.command)
        trial = vla.Policy([changed, self.weights], self.system, self.command)
        for frame in self.images.unbind(1):
            expected = control.step(frame).clone()
            expected[0] += 0.25
            torch.testing.assert_close(trial.step(frame), expected)

    def test_projection_schema_and_all_weights_checked_before_execution(self):
        invalid = [
            {k: v for k, v in self.weights.items() if k != "action.bias"},
            dict(self.weights, channels=self.channels.flip(0)),
            dict(self.weights, schema=self.weights["schema"].flip(0)),
            dict(self.weights, extra=torch.zeros(1)),
            {**self.weights, "action.bias": torch.full((6,), float("nan"))},
            {**self.weights, "action.bias": torch.zeros(5)},
        ]
        for weights in invalid:
            with self.assertRaises(ValueError):
                vla.unpack(weights)
