"""Verify reinforcement settings and the original v3 references before comparison."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from weight_space_decoder import multilayer_evaluate as evaluation
from weight_space_decoder.synthetic_train import PARENT


class EvaluationInputTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.tasks = self.root / "tasks.jsonl"
        self.result = self.root / "continued/result.json"
        self.adapters = self.result.parent / "comparison/original_v3"
        self.adapters.mkdir(parents=True)
        self.settings = [(i, {"id": f"test-{i}"}) for i in range(6)]
        examples = []
        for i, task in self.settings:
            path = self.adapters / f"{task['id']}.safetensors"
            path.write_bytes(bytes([i]))
            examples.append(dict(id=task["id"], description_id=task["id"], adapter_sha256=evaluation.digest(path)))
        self.reference = dict(parent_sha256=PARENT, scores={"test": {"original_v3": {"examples": examples}}})
        evaluation.write_json(self.result, self.reference)

    def test_original_v3_auto_discovery_and_explicit_reference(self):
        verify = evaluation.original_v3_hashes
        expected = verify(self.tasks, self.adapters, self.settings)
        self.assertEqual(len(expected), 6)
        elsewhere = self.root / "other/tasks.jsonl"
        self.assertEqual(verify(elsewhere, self.adapters, self.settings), expected)
        wrong = self.adapters.parent / "continued"
        self.adapters.rename(wrong)
        (wrong / "test-5.safetensors").write_bytes(b"other policy")
        with self.assertRaisesRegex(ValueError, "test-5"):
            verify(self.tasks, wrong, self.settings)
        external = self.result.rename(self.root / "reference.json")
        with self.assertRaisesRegex(ValueError, "test-5"):
            verify(self.tasks, wrong, self.settings, external)
        with self.assertRaises(FileNotFoundError):
            verify(self.tasks, wrong, self.settings, self.result)
        with self.assertWarnsRegex(UserWarning, "No original v3"):
            self.assertEqual(len(verify(self.tasks, wrong, self.settings)), 6)

    def test_v3_refuses_missing_duplicate_or_unrelated_descriptions(self):
        for change in ("missing", "duplicate", "description", "parent"):
            reference = evaluation.read_json(self.result)
            rows = reference["scores"]["test"]["original_v3"]["examples"]
            if change == "missing":
                rows.pop()
            elif change == "duplicate":
                rows.append(rows[0])
            elif change == "description":
                rows[0]["description_id"] = rows[1]["id"]
            else:
                reference["parent_sha256"] = "0" * 64
            path = self.root / "altered.json"
            evaluation.write_json(path, reference)
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "Original v3 reference"):
                evaluation.original_v3_hashes(self.tasks, self.adapters, self.settings, path)

    def test_reinforcement_settings_and_legacy_defaults(self):
        checkpoint = self.root / "rl.pt"
        provenance = dict(parent_sha256="a" * 64)
        torch.save({"rl_provenance": provenance, "rl_step": 12}, checkpoint)
        self.assertEqual(evaluation.reinforcement_inputs(checkpoint, {}), ("a" * 64, 12))
        with self.assertRaisesRegex(ValueError, "actions_per_observation"):
            evaluation.reinforcement_inputs(checkpoint, {"actions_per_observation": 10})
        options = dict(actions_per_observation=10, plan_retention=.75, retain_gripper=True, aligned_refresh=True)
        torch.save({"rl_provenance": provenance | options, "rl_step": 12}, checkpoint)
        plan = dict(options, control_actions_per_observation=50, v3_actions_per_observation=50)
        self.assertEqual(evaluation.reinforcement_inputs(checkpoint, plan), ("a" * 64, 12))
        for key, value in evaluation.ROLLOUT_DEFAULTS.items():
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                evaluation.reinforcement_inputs(checkpoint, plan | {key: value})
