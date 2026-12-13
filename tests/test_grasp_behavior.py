"""Test trajectory imitation through live generated LoRA factors without SmolVLA."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from safetensors.torch import save_file
import torch
from torch import nn
from torch.nn import functional as F

from weight_space_decoder import grasp_behavior
from weight_space_decoder.adapters import AdapterSchema, LayerSpec
from weight_space_decoder.grasp_decode import GraspDecoder
from weight_space_decoder.grasp_objective import grasp_mse
from weight_space_decoder.multilayer_generator import HEAD


class ObservationTests(unittest.TestCase):
    def test_dense_only_recovery_is_subsampled_for_fifty_action_training(self):
        frames = np.arange(0, 150, 10)
        wrist = np.zeros((15, 256, 256, 3), dtype=np.uint8)
        wrist[5:, 0, 0, 0] = frames[5:]
        states = np.repeat(np.arange(150, dtype=np.float32)[:, None], 6, axis=1)
        episode = dict(success=True, seed=17, recovery_frame=50, states_rad=states,
                       targets_rad=states + 100, wrist_dense=wrist, wrist_dense_frames=frames)
        with TemporaryDirectory() as temp:
            path = Path(temp) / "recovery.npz"
            np.savez_compressed(path, **episode)
            batch = grasp_behavior.load_batch(path, actions_per_observation=50, view_count=2)
            self.assertEqual(batch.rows.tolist(), [1, 2])
            self.assertEqual(batch.recovery.tolist(), [True, True])
            self.assertEqual(batch.images[:, 0, 0, 0].tolist(), [50, 100])
            self.assertEqual(batch.states[:, 0].tolist(), [50.0, 100.0])
            torch.testing.assert_close(
                batch.targets[:, :, 0], torch.arange(150, 250, dtype=torch.float32).reshape(2, 50),
            )
            bad_frames = frames.copy()
            bad_frames[8] += 1
            np.savez_compressed(path, **dict(episode, wrist_dense_frames=bad_frames))
            with self.assertRaisesRegex(ValueError, "saved wrist image every 10 actions"):
                grasp_behavior.load_batch(path, actions_per_observation=50, view_count=2)

    def test_dense_correction_and_sparse_normal_use_the_matching_frames(self):
        frames = np.arange(0, 150, 10)
        wrist = np.zeros((15, 256, 256, 3), dtype=np.uint8)
        wrist[:, 0, 0, 0] = frames
        states = np.repeat(np.arange(150, dtype=np.float32)[:, None], 6, axis=1)
        with TemporaryDirectory() as temp:
            paths = [Path(temp) / f"{kind}.npz" for kind in ("normal", "recovery")]
            for correcting, file in enumerate(paths):
                extras = {"recovery_frame": np.array(50)} if correcting else {}
                np.savez_compressed(
                    file, success=True, seed=17, states_rad=states, targets_rad=states + 100,
                    wrist=wrist[::5], wrist_dense=wrist, wrist_dense_frames=frames, **extras,
                )
            for stride, path in ((10, paths[1]), (50, paths[0])):
                args = {"seed": 19, "actions_per_observation": stride, "view_count": 2}
                batch = grasp_behavior.load_batch(path, **args)
                again = grasp_behavior.load_batch(path, **args)
                torch.testing.assert_close(batch.noise, again.noise)
                torch.testing.assert_close(batch.rows, again.rows)
                self.assertEqual(batch.noise.shape, (2, 50, 32))
                self.assertEqual(batch.episode_seed, 17)
                indices = batch.rows * stride
                torch.testing.assert_close(batch.states[:, 0], indices.float())
                torch.testing.assert_close(batch.images[:, 0, 0, 0].long(), indices)
                torch.testing.assert_close(batch.targets[:, :, 0], (
                    indices[:, None] + torch.arange(stride) + 100
                ).float())
                self.assertEqual(batch.recovery.tolist(), [stride == 10] * 2)
                if stride == 10:
                    self.assertTrue((indices >= 50).all())

            for stride in (10, 50):
                for path, closure in ((paths[0], 32), (paths[1], 72)):
                    args = dict(seed=21, actions_per_observation=stride, view_count=2, grasp_views=True)
                    one = grasp_behavior.load_batch(path, **args)
                    two = grasp_behavior.load_batch(path, noise_draws=2, **args)
                    self.assertIn(closure // stride, two.rows.tolist())
                    torch.testing.assert_close(one.rows, two.rows)
                    self.assertEqual(two.noise.shape, (2, 2, 50, 32))
                    torch.testing.assert_close(two.noise[:, 0], one.noise)
                    eight = grasp_behavior.load_batch(path, noise_draws=8, **args)
                    torch.testing.assert_close(eight.noise[:, :2], two.noise)
            with self.assertRaisesRegex(ValueError, "1, 2, 4 or 8"):
                grasp_behavior.load_batch(paths[0], noise_draws=3)

    def test_failed_and_wrong_cadence_recordings_are_rejected(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "episode.npz"
            np.savez(path, success=False)
            with self.assertRaisesRegex(ValueError, "Failed demonstration"):
                grasp_behavior.load_batch(path)
            states = np.zeros((150, 6), dtype=np.float32)
            np.savez(path, success=True, seed=1, states_rad=states, targets_rad=states)
            with self.assertRaisesRegex(ValueError, "saved wrist image every 10"):
                grasp_behavior.load_batch(path)


class BehaviorGradientTests(unittest.TestCase):
    def test_generated_trajectory_matches_dense_math_and_only_updates_generator(self):
        with torch.random.fork_rng(devices=[]), TemporaryDirectory() as temp:
            torch.manual_seed(17)
            policy = nn.Module()
            policy.input = nn.Linear(6, 2)
            policy.model = nn.Module()
            policy.model.action_out_proj = nn.Linear(2, 6)
            policy.config = SimpleNamespace(num_steps=1)
            runner = SimpleNamespace(policy=policy, profile=SimpleNamespace(units="radians"))
            generator = nn.Linear(4, 6)
            text = torch.randn(4)
            schema = AdapterSchema("test", "rev", (
                LayerSpec("input", 6, 2, 1), LayerSpec(HEAD, 2, 6, 1),
            ))
            space = [Path(temp) / f"{index}.safetensors" for index in range(2)]
            save_file(
                {"mean": torch.randn(2), "a": torch.randn(1, 6), "basis": torch.randn(3, 2)},
                space[0],
            )
            save_file({"mean": torch.randn(8), "basis": torch.randn(3, 8)}, space[1])
            decoder = GraspDecoder(schema, space)
            original = {name: value.clone() for name, value in policy.state_dict().items()}

            states = torch.randn(2, 6)
            noise = torch.randn(2, 2, 50, 32)
            wrist = torch.randint(0, 256, (2, 4, 4, 3), dtype=torch.uint8)
            wrist_signal = wrist[:, :1, :1, :1].reshape(2, 1, 1).float() / 255
            count = 0

            def predict(actual_runner, command, actual_states, images, actual_noise):
                nonlocal count
                count += 1
                self.assertEqual(command, "Lift the tile.")
                self.assertIs(actual_runner, runner)
                self.assertIs(actual_states, states)
                self.assertIs(images, wrist)
                self.assertEqual(actual_noise.shape, (2, 50, 32))
                inputs = states[:, None] + actual_noise[:, :, :6] + wrist_signal
                return policy.model.action_out_proj(policy.input(inputs).tanh())

            for stride, checkpoint, draws in ((10, True, 2), (50, False, 1)):
                with self.subTest(stride=stride, checkpoint=checkpoint, draws=draws):
                    batch_noise = noise[:, 0] if draws == 1 else noise
                    batch = grasp_behavior.ImitationBatch(
                        states=states, images=wrist, targets=torch.randn(2, stride, 6),
                        noise=batch_noise, rows=torch.tensor([3, 7] if stride == 10 else [0, 1]),
                        recovery=torch.tensor([False, True]), episode_seed=12,
                    )
                    before = count
                    with patch.object(grasp_behavior, "predict", side_effect=predict):
                        value = grasp_behavior.behavior_loss(
                            generator(text).reshape(2, 3), decoder, runner, {"command": "Lift the tile."},
                            batch, actions_per_observation=stride, checkpoint_policy=checkpoint,
                            noise_draws=draws,
                        )
                        gradients = torch.autograd.grad(value, tuple(generator.parameters()))
                    self.assertEqual(count - before, draws * (2 if checkpoint else 1))

                    factors = decoder(generator(text).reshape(2, 3))
                    chunks = []
                    for draw in noise[:, :draws].unbind(dim=1):
                        dense = states[:, None] + draw[:, :, :6] + wrist_signal
                        for name in ("input", HEAD):
                            layer = policy.get_submodule(name)
                            a, b = factors[name]
                            dense = F.linear(dense, layer.weight.detach() + b @ a, layer.bias.detach())
                            if name == "input":
                                dense = dense.tanh()
                        chunks.append(dense)
                    expected = grasp_mse(
                        torch.stack(chunks).mean(dim=0), batch.targets, batch.rows, 2.0,
                        actions_per_observation=stride, recovery=batch.recovery,
                    )
                    if draws == 2:
                        individual_mean = torch.stack([
                            grasp_mse(
                                chunk, batch.targets, batch.rows, 2.0,
                                actions_per_observation=stride, recovery=batch.recovery,
                            )
                            for chunk in chunks
                        ]).mean()
                        self.assertLess(value.item(), individual_mean.item())
                    expected_grad = torch.autograd.grad(expected, tuple(generator.parameters()))
                    torch.testing.assert_close(value, expected)
                    for actual, reference in zip(gradients, expected_grad, strict=True):
                        torch.testing.assert_close(actual, reference)
                        self.assertGreater(actual.abs().sum().item(), 0.0)

            for name, parameter in policy.named_parameters():
                self.assertIsNone(parameter.grad)
                torch.testing.assert_close(parameter, original[name])
            self.assertFalse(policy.input._forward_hooks)
            self.assertFalse(policy.model.action_out_proj._forward_hooks)


if __name__ == "__main__":
    unittest.main()
