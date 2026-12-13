"""Offline checks for independently trained, aligned movement controllers."""

from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from weight_space_decoder import movement_specialists as ms
from weight_space_decoder.generated_movement import load_policy, predict, unpack


class SpecialistTests(unittest.TestCase):
    def setUp(self):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(5)
            self.x = torch.randn(3, 50, 18)
            self.y = torch.randn(3, 50, 150, 6)
            self.model = ms.Pickup(62).eval().requires_grad_(False)
            self.model.basis.normal_(std=.03)
        self.training = dict(x=self.x, y=self.y, ids=["one", "two", "three"])

    def test_specialization_updates_every_layer_and_keeps_tasks_separate(self):
        initial = {k: p.clone() for k, p in self.model.named_parameters()}
        params, _ = ms.specialize(self.model, self.x, self.y, steps=3)
        changed = self.y.clone()
        changed[1, :, :62] += 5
        alternate, _ = ms.specialize(self.model, self.x, changed, steps=3)
        self.assertEqual(params.keys(), initial.keys())
        for key, p in self.model.named_parameters():
            with self.subTest(key=key):
                self.assertTrue(torch.equal(p, initial[key]))
                for row in params[key]:
                    self.assertFalse(torch.equal(p, row))
                self.assertTrue(torch.equal(params[key][[0, 2]], alternate[key][[0, 2]]))
                self.assertFalse(torch.equal(params[key][1], alternate[key][1]))

    def test_ridge_uses_per_task_intercepts_and_all_remaining_frames(self):
        pickup = self.y[:, :, :62]
        center, scale = torch.arange(10).float(), torch.full((10,), 2.)
        transfer = ms.fit_transfer(pickup, self.y, center, scale, .1)
        prediction = ms.transfer_prediction(transfer, pickup)
        self.assertEqual(prediction.shape, (3, 50, 88, 6))
        torch.testing.assert_close(prediction.mean(1), self.y[:, :, 62:].mean(1))
        changed = self.y.clone()
        changed[2, :, -1, 5] += 2.
        after = ms.transfer_prediction(ms.fit_transfer(pickup, changed, center, scale, .1), pickup)
        torch.testing.assert_close(after - prediction, (changed - self.y)[:, :, 62:])
        # Constant motion yields a rank-deficient design. Ridge still returns a finite solution.
        constant = torch.zeros_like(pickup)
        transfer = ms.fit_transfer(constant, self.y, center, scale, .1)
        actual = ms.transfer_prediction(transfer, constant)
        torch.testing.assert_close(actual, self.y[:, :, 62:].mean(1, keepdim=True).expand_as(actual))

    def test_complete_models_roundtrip_and_match_report(self):
        shared = dict(state=self.model.state_dict(), seed=5, best_epoch=1, tune=[{}])
        with (TemporaryDirectory() as temp,
              patch.object(ms, "read_data", return_value=(self.training, {"ids": ["tune"]})),
              patch.object(ms, "pretrain", return_value=shared),
              patch.object(ms, "calibrate", return_value=dict(steps=2, penalty=.1)) as calibrate):
            root = Path(temp)
            ms.train(root, root)
            self.assertIs(calibrate.call_args.args[1], self.training)
            summary = json.loads((root / "summary.json").read_text())
            self.assertEqual([task["id"] for task in summary["tasks"]], self.training["ids"])
            policies = []
            for task in summary["tasks"]:
                file = root / (task["id"] + ".safetensors")
                self.assertEqual(sha256(file.read_bytes()).hexdigest(), task["sha256"])
                policies.append(load_policy(file))
            flat = torch.stack(policies)
            for name, values in unpack(flat).items():
                distinct = len(torch.unique(values, dim=0))
                if name in summary["invariant"]:
                    self.assertEqual(distinct, 1)
                else:
                    self.assertEqual(distinct, 3)
                    self.assertEqual(summary["unique_per_tensor"][name], 3)
            error = float((predict(flat, self.x) - self.y).abs().mean())
            self.assertAlmostEqual(error, summary["fit"]["mae_rad"], places=5)
            with self.assertRaises(FileExistsError):
                ms.train(root, root)
