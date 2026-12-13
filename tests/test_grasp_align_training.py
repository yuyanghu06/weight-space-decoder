"""Check wrist refresh timing and its gradient through a tiny frozen action policy."""

from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn

from weight_space_decoder import grasp_behavior as behavior, grasp_generator as generator
from weight_space_decoder.grasp_objective import grasp_mse


class AlignedRefreshTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.manual_seed(17)
        policy = nn.Module()
        policy.input = nn.Linear(1, 6, bias=False)
        nn.init.zeros_(policy.input.weight)
        policy.config = SimpleNamespace(num_steps=1)
        self.runner = SimpleNamespace(policy=policy, profile=SimpleNamespace(units="radians"))
        self.task = dict(id="train", command="Pick up the red block.")
        self.enterContext(patch.object(
            behavior, "predict", side_effect=lambda runner, cmd, states, images, noise: runner.policy.input(noise[..., :1]),
        ))

    @staticmethod
    def basis(scores):
        return {"input": (torch.ones(1, 1), scores.T)}

    @staticmethod
    def batch(rows, stride):
        n = len(rows)
        noise = torch.zeros(n, 2, 50, 32)
        noise[:, :, :, 0] = torch.arange(50) / 50
        noise[:, 1, :, 0] += .2
        return behavior.ImitationBatch(
            torch.zeros(n, 6), torch.zeros(n, 2, 2, 3, dtype=torch.uint8),
            torch.zeros(n, stride, 6), noise, torch.tensor(rows), torch.zeros(n, dtype=torch.bool), 20,
        )

    def test_each_row_wraps_at_fifty_and_control_keeps_first_ten(self):
        batch = self.batch([0, 2, 4, 5, 7, 9, 10, 14], 10)
        scores = torch.rand(1, 6, requires_grad=True)
        for aligned in (False, True):
            options = {"aligned_refresh": True} if aligned else {}
            value = behavior.behavior_loss(scores, self.basis, self.runner, self.task, batch, **options)
            offsets = [0, 20, 40, 0, 20, 40, 0, 40] if aligned else [0] * len(batch.rows)
            positions = torch.stack([torch.arange(start, start + 10) for start in offsets])
            prediction = (positions[:, :, None] / 50 + .1) * scores
            expected = grasp_mse(prediction, batch.targets, batch.rows, 2., actions_per_observation=10)
            torch.testing.assert_close(value, expected)
            torch.testing.assert_close(torch.autograd.grad(value, scores), torch.autograd.grad(expected, scores))
        self.assertIsNone(self.runner.policy.input.weight.grad)

    def test_full_anchor_stays_intact_and_both_losses_reach_the_generator(self):
        batch, anchor = self.batch([2], 10), self.batch([0], 50)
        scores = torch.rand(1, 6, requires_grad=True)
        short = ((torch.arange(20, 30)[:, None] / 50 + .1) * scores).square().mean()
        full = ((torch.arange(50)[:, None] / 50 + .1) * scores).square().mean()
        expected, = torch.autograd.grad(3 * (short + .5 * full), scores)
        result = generator.backward(
            scores, self.basis, self.basis(scores.detach()), {"input": 1.}, 1, self.runner, self.task, batch,
            actions_per_observation=10, aligned_refresh=True, anchors=[anchor], anchor_weight=.5,
            behavior_weight=3., focus=1.,
        )
        self.assertAlmostEqual(result["refreshed_mse_rad2"], short.item())
        self.assertAlmostEqual(result["anchor_mse_rad2"], full.item())
        torch.testing.assert_close(scores.grad, expected)

    def test_cli_forwards_validation_options_and_records_the_selected_configuration(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        parent, output = root / "parent.pt", root / "child.pt"
        parent.touch()
        accepted = root / "accepted.jsonl"
        accepted.write_text(json.dumps(dict(id="train", adapter="teacher")))
        (root / "train").mkdir()
        (root / "train" / "0.npz").touch()
        saved = dict(size="billion", state={}, layer_training_variance={"input": 1.})
        inputs = saved, None, None, [self.task], torch.ones(1, 1), {"group": [0]}, {}
        model = nn.Sequential()
        model.conditioner = nn.Linear(1, 6)
        model.compact = nn.Linear(6, 6)
        model.decode_plan = lambda x: x.view(1, 6)
        for name, value in dict(
            frozen_inputs=inputs, network_from_checkpoint=model, GraspDecoder=self.basis, SO101Policy=self.runner,
            load_batch=self.batch([2], 10), load_adapter=self.basis(torch.zeros(1, 6)), FullAdapterSwap=None,
        ).items():
            self.enterContext(patch.object(generator, name, return_value=value))
        validate = self.enterContext(patch.object(generator, "Validation"))
        validate.return_value.evaluate.side_effect = [
            dict(successes=n, trials=18, mean_reward=-.4) for n in (1, 2, 1)
        ]
        argv = ["grasp_generator", accepted, root, parent, output, "--profile", accepted, "--scratch", root,
                "--normal-root", root, "--actions-per-observation", "10", "--aligned-refresh",
                "--plan-retention", ".75", "--retain-gripper", "--check-every", "1", "--patience", "1"]
        with patch.object(sys, "argv", list(map(str, argv))), redirect_stdout(StringIO()), \
                patch.object(generator, "backward", wraps=generator.backward) as backward:
            generator.main()
        self.assertTrue(backward.call_args.kwargs["aligned_refresh"])
        self.assertEqual(validate.call_args.kwargs, dict(
            actions_per_observation=10, plan_retention=.75, retain_gripper=True, aligned_refresh=True,
        ))
        self.assertTrue(json.loads(output.with_suffix(".json").read_text())["aligned_refresh"])
        self.assertTrue(torch.load(output, weights_only=True)["behavior_config"]["aligned_refresh"])

    def test_aligned_refresh_requires_ten_actions(self):
        with self.assertRaisesRegex(ValueError, "Aligned refresh"):
            generator.run(None, None, None, None, profile=None, scratch=None, aligned_refresh=True)
        with self.assertRaisesRegex(ValueError, "10 actions"):
            behavior.behavior_loss(torch.ones(1, 6), self.basis, self.runner, self.task, self.batch([0], 50),
                                   actions_per_observation=50, aligned_refresh=True)


if __name__ == "__main__":
    unittest.main()
