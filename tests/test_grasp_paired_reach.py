"""Check the optional paired wrist objective without loading SmolVLA."""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from weight_space_decoder import grasp_behavior, grasp_generator


class PairedReachLossTests(unittest.TestCase):
    def test_exact_arm_window_and_opposing_gradients(self):
        target = torch.zeros(2, 50, 6, dtype=torch.double)
        target[1, 18, 0] = 2.
        target[0, 43, 4] = -3.
        prediction = torch.zeros_like(target, requires_grad=True)
        scalar = grasp_behavior.paired_reach_loss(prediction, target)
        self.assertAlmostEqual(scalar.item(), (4 + 9) / (26 * 5))
        gradient, = torch.autograd.grad(scalar, prediction)
        expected = torch.zeros_like(gradient)
        expected[1, 18, 0] = -4. / (26 * 5)
        expected[0, 18, 0] = 4. / (26 * 5)
        expected[1, 43, 4] = -6. / (26 * 5)
        expected[0, 43, 4] = 6. / (26 * 5)
        torch.testing.assert_close(gradient, expected)
        # Follow the gradient and confirm that both predicted changes move
        # toward their corresponding demonstrated changes.
        self.assertLess(
            grasp_behavior.paired_reach_loss(prediction - gradient, target).item(),
            scalar.item(),
        )

    def test_common_offset_jaw_and_outside_window_do_not_change_loss(self):
        target = torch.zeros(2, 50, 6, dtype=torch.double)
        target[1, 32, 2] = 1.
        prediction = target + torch.arange(50, dtype=torch.double)[None, :, None]
        prediction[0, 17, :5] += 7.
        prediction[1, 44, :5] -= 9.
        prediction[0, :, 5] -= 20.
        prediction[1, :, 5] += 20.
        self.assertEqual(grasp_behavior.paired_reach_loss(prediction, target).item(), 0.)

    def test_wrong_pair_or_chunk_shape_is_rejected(self):
        legitimate = torch.zeros(2, 50, 6)
        for shape in ((1, 50, 6), (3, 50, 6), (2, 49, 6), (2, 50, 5)):
            with self.subTest(shape=shape):
                with self.assertRaises(ValueError):
                    grasp_behavior.paired_reach_loss(torch.zeros(shape), legitimate)
                with self.assertRaises(ValueError):
                    grasp_behavior.paired_reach_loss(legitimate, torch.zeros(shape))


class PairedReachRecordingTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def episode(self, name, seed, base_target, marker, *, distractor=0., recovery=False, success=True):
        states = np.zeros((150, 6), dtype=np.float32)
        targets = np.zeros_like(states)
        states[:, 0] = marker / 100 + np.arange(150, dtype=np.float32) / 1000
        targets[32, 0] = base_target
        # Do not select a partner by frame 31, a later chunk, or another axis.
        targets[31, 0] = distractor
        targets[82, 0] = distractor
        targets[32, 1] = distractor
        wrist = np.zeros((3, 256, 256, 3), dtype=np.uint8)
        wrist[:, 0, 0, 0] = marker + np.arange(3, dtype=np.uint8)
        path = self.root / (name + ".npz")
        extras = {"recovery_frame": np.array(50)} if recovery else {}
        np.savez_compressed(path, seed=seed, success=success, states_rad=states,
                            targets_rad=targets, wrist=wrist, **extras)
        return path

    def test_pair_loads_farthest_frame_32_target_and_reuses_each_noise_draw(self):
        first = self.episode("anchor", 501, .125, 10)
        nearest = self.episode("distractor", 502, .25, 20, distractor=1.5)
        farthest = self.episode("winner", 503, -.625, 30)
        original = {path: path.read_bytes() for path in (first, nearest, farthest)}
        batch, receipt = grasp_generator.paired_batch(
            first, [nearest, farthest, first], seed=17, noise_draws=2,
        )
        self.assertEqual(batch.rows.tolist(), [0, 0])
        self.assertEqual(batch.recovery.tolist(), [False, False])
        self.assertEqual(batch.episode_seed, 501)
        self.assertEqual(receipt["paired_episode"], farthest.name)
        self.assertEqual(receipt["paired_episode_seed"], 503)
        self.assertEqual(receipt["paired_episode_sha256"], grasp_generator.digest(farthest))
        self.assertEqual(batch.images[:, 0, 0, 0].tolist(), [10, 30])
        torch.testing.assert_close(batch.states[:, 0], torch.tensor([.1, .3]))
        self.assertEqual(batch.targets.shape, (2, 50, 6))
        torch.testing.assert_close(batch.targets[:, 32, 0], torch.tensor([.125, -.625]))
        self.assertEqual(batch.noise.shape, (2, 2, 50, 32))
        self.assertTrue(torch.equal(batch.noise[0], batch.noise[1]))
        self.assertFalse(torch.equal(batch.noise[0, 0], batch.noise[0, 1]))
        one_draw, again = grasp_generator.paired_batch(
            first, [first, farthest, nearest], seed=17, noise_draws=1,
        )
        self.assertEqual(receipt, again)
        self.assertTrue(torch.equal(one_draw.noise[0], one_draw.noise[1]))
        self.assertEqual(original, {path: path.read_bytes() for path in original})
        # Ordinary single-episode behavior still reads distinct wrist
        # observations and uses a different random draw for each one.
        ordinary = grasp_behavior.load_batch(first, seed=17, actions_per_observation=50,
                                             view_count=2, grasp_views=True)
        self.assertEqual(ordinary.rows[0].item(), 0)
        self.assertNotEqual(ordinary.images[0, 0, 0, 0], ordinary.images[1, 0, 0, 0])
        self.assertFalse(torch.equal(ordinary.noise[0], ordinary.noise[1]))

    def test_paired_term_reaches_live_adapter_scores_with_one_shared_command(self):
        first = self.episode("original", 501, .125, 12)
        second = self.episode("different", 502, -.625, 40)
        batch, _ = grasp_generator.paired_batch(first, [first, second], seed=17, noise_draws=2)
        policy = nn.Sequential(nn.Linear(6, 6, bias=False)).requires_grad_(False)
        with torch.no_grad():
            policy[0].weight.copy_(torch.eye(6) * .2)
        runner = SimpleNamespace(policy=policy, profile=SimpleNamespace(units="radians"))
        policy.config = SimpleNamespace(num_steps=1)
        command = "Pick up the red cube."
        score = torch.full((1, 6), .1, requires_grad=True)
        fixed_a = torch.eye(6)[:1]

        def basis(value):
            return {"0": (fixed_a, value.T)}

        def inputs(states, images, noise):
            wrist = images[:, 0, 0, 0].float().reshape(2, 1, 1) / 255
            return states[:, None] + wrist + noise[:, :, :6]

        def predict(actual_runner, prompt, states, images, noise):
            self.assertIs(actual_runner, runner)
            self.assertEqual(prompt, command)
            self.assertTrue(torch.equal(noise[0], noise[1]))
            return policy(inputs(states, images, noise))

        def dense_loss(value):
            weight = policy[0].weight + value.T @ fixed_a
            guesses = [
                F.linear(inputs(batch.states, batch.images, draw), weight)
                for draw in batch.noise.unbind(dim=1)
            ]
            residual = torch.stack(guesses).mean(0) - batch.targets
            base = residual.square().mean()
            contrast = (residual[1, 18:44, :5] - residual[0, 18:44, :5]).square().mean()
            return base, contrast

        with patch.object(grasp_behavior, "predict", side_effect=predict):
            common = dict(actions_per_observation=50, focus=1., checkpoint_policy=False)
            old = grasp_behavior.behavior_loss(score, basis, runner, {"command": command}, batch, **common)
            active = grasp_behavior.behavior_loss(
                score, basis, runner, {"command": command}, batch, **common, paired_reach_weight=4.,
            )
            wrong_noise = batch.noise.clone()
            wrong_noise[1, 0, 0, 0] += 1.
            with self.assertRaisesRegex(ValueError, "identical noise"):
                grasp_behavior.behavior_loss(
                    score, basis, runner, {"command": command}, replace(batch, noise=wrong_noise),
                    **common, paired_reach_weight=4.,
                )
        expected_base, expected_contrast = dense_loss(score)
        expected = expected_base + 4 * expected_contrast
        torch.testing.assert_close(old, expected_base)
        torch.testing.assert_close(active, expected)
        observed_gradient, = torch.autograd.grad(active - old, score)
        expected_gradient, = torch.autograd.grad(4 * expected_contrast, score)
        torch.testing.assert_close(observed_gradient, expected_gradient)
        self.assertGreater(observed_gradient[:, :5].abs().sum().item(), 0)
        self.assertIsNone(policy[0].weight.grad)
        self.assertFalse(policy[0]._forward_hooks)

    def test_farthest_tie_uses_lexical_path_order(self):
        first = self.episode("primary", 501, .125, 10)
        late = self.episode("z-option", 502, .625, 20)
        early = self.episode("a-option", 503, -.375, 30)
        _, receipt = grasp_generator.paired_batch(first, [late, first, early], seed=17)
        self.assertEqual(receipt["paired_episode"], early.name)

    def test_invalid_paired_weight_is_rejected_before_io(self):
        args = (self.root / "accepted", self.root, self.root / "checkpoint.pt", self.root / "result.pt")
        baseline = dict(paired_reach_weight=.1, actions_per_observation=50,
                        view_count=1, grasp_views=True)
        cases = [
            {"paired_reach_weight": -.1}, {"paired_reach_weight": float("nan")},
            {"paired_reach_weight": float("inf")}, {"actions_per_observation": 10},
            {"view_count": 2}, {"grasp_views": False}, {"recovery_root": self.root / "correction"},
        ]
        for overrides in cases:
            with self.subTest(overrides=overrides):
                with self.assertRaises(ValueError):
                    grasp_generator.run(
                        *args, profile=self.root / "profile.json", scratch=self.root / "scratch",
                        **dict(baseline, **overrides),
                    )


if __name__ == "__main__":
    unittest.main()
