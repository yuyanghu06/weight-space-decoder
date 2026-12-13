"""Offline checks for the seven-family movement training pipeline."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from weight_space_decoder.generated_movement import load_policy, predict
from weight_space_decoder.skill_collect import BEHAVIORS, DEMOS, TRIALS, digest, task_list, task_seed
from weight_space_decoder.skill_eval import evaluate_one, rollout
from weight_space_decoder.skill_train import fit_segment, load_movements, save_movements


class SkillTrainingTests(unittest.TestCase):
    def test_unique_seed_ranges(self):
        used = set()
        for behavior in BEHAVIORS:
            for i in range(len(task_list(behavior))):
                for test, count in ((False, 250), (True, TRIALS)):
                    start = task_seed(behavior, i, evaluation=test)
                    seeds = set(range(start, start + count))
                    self.assertFalse(used & seeds)
                    used.update(seeds)

    def test_learn_and_roundtrip(self):
        # The motion depends only on a wrist measurement and a joint angle.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(137)
            x = torch.randn(DEMOS, 18)
            y = (x[:, None, 6:7] * .03 + x[:, None, :1] * .01) * torch.randn(1, 150, 6)
            w, _ = fit_segment(x, y)
            other, _ = fit_segment(x, y + .1)
        pred = predict(w[None], x[None])[0]
        self.assertLess((pred - y).abs().mean(), (y.mean(0) - y).abs().mean() / 2)
        self.assertFalse(torch.equal(w, other))
        with TemporaryDirectory() as folder:
            single = Path(folder) / "single.safetensors"
            save_movements(single, w[None])
            self.assertTrue(torch.equal(load_policy(single), w))
            pair = Path(folder) / "pair.safetensors"
            save_movements(pair, torch.stack([w, other]))
            self.assertTrue(torch.equal(load_movements(pair), torch.stack([w, other])))

    def test_second_segment_observes_the_result_of_the_first(self):
        class Scene:
            horizon = 300
            seed = 12
            frames = 0
            state = np.zeros(6)

            def wrist_image(self):
                return self.frames

            def step(self, action):
                self.state = action
                self.frames += 1

            def metrics(self):
                return {"success": self.frames == 300}

        calls = []

        def observe(w, state, wrist):
            calls.append((w, float(state[0]), wrist))
            return np.full((150, 6), w)

        with patch("weight_space_decoder.skill_eval.plan", side_effect=observe):
            self.assertTrue(rollout(Scene(), [.1, .2])["success"])
        self.assertEqual(calls, [(.1, 0., 0), (.2, .1, 150)])

    def test_replaced_training_record_invalidates_evaluation(self):
        task = task_list("stack")[0]
        with TemporaryDirectory() as root:
            path = Path(root) / "stack" / task["id"]
            path.mkdir(parents=True)
            (path / "collection.json").write_text(json.dumps(dict(task=task, demos_sha256="new")))
            policy = path / "policy.safetensors"
            policy.write_bytes(b"unused")
            (path / "training.json").write_text(json.dumps(dict(
                id=task["id"], policy_sha256=digest(policy), demos_sha256="old")))
            with self.assertRaisesRegex(ValueError, "Training records"):
                evaluate_one(Path(root), "stack", 0)
