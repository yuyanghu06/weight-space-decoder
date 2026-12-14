"""Check matched generator-description interventions without running a final study."""

import json
import unittest
from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch

from weight_space_decoder import vla_description_test as study
from weight_space_decoder import vla_language


class DescriptionTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(redirect_stdout(StringIO()))
        self.folder = Path(self.enterContext(TemporaryDirectory()))
        self.checkpoint = self.folder / "best.pt"
        self.checkpoint.write_bytes(b"frozen")
        self.history = {"best_sha256": sha256(b"frozen").hexdigest(), "converged": True}
        (self.folder / "history.json").write_text(json.dumps(self.history))
        self.system = "Use both cameras."
        self.commands = {g: vla_language.commands(g)[0] for g in study.FAMILIES}
        (self.folder / "config.json").write_text(
            json.dumps({"system": self.system, "instructions": self.commands})
        )
        self.writer = SimpleNamespace(channels=torch.ones(2, 2))
        self.load = self.enterContext(
            patch.object(study.vla_generator, "load", return_value=self.writer)
        )
        self.generate = self.enterContext(patch.object(study.vla_generator, "generate", self._generate))
        self.enterContext(patch.object(study.vla_runtime, "evaluate_trials", self._evaluate))
        self.generated = False
        self.files = {}

    def _generate(self, writer, descriptions):
        self.assertIs(writer, self.writer)
        self.assertFalse(self.generated)
        self.assertEqual(descriptions, [vla_language.prompts(g, "test")[-1] for g in study.FAMILIES])
        self.generated = True
        return [
            {"channels": writer.channels, "code": torch.tensor([i])} for i in range(len(descriptions))
        ]

    def _evaluate(self, trials, system):
        self.assertTrue(self.generated)
        self.assertEqual(self.system, system)
        self.assertEqual(len(list(self.folder.glob("description-test-*/policies/*.safetensors"))), 16)
        rows = []
        for index, (a, b) in enumerate(zip(trials[::2], trials[1::2], strict=True)):
            self.assertEqual(a.group, b.group)
            self.assertEqual(a.task, b.task)
            self.assertEqual(a.seed, b.seed)
            self.assertEqual(a.instruction, b.instruction)
            self.assertEqual(a.instruction, self.commands[a.group])
            for trial, success in ((a, index in (0, 2)), (b, index in (1, 2))):
                group = study.FAMILIES[int(trial.weights["code"].item())]
                self.assertEqual(group, a.group if trial is a else study.PARTNER[a.group])
                self.assertIs(self.files.setdefault(group, trial.weights), trial.weights)
                rows.append(
                    {
                        "seed": trial.seed,
                        "system": system,
                        "instruction": trial.instruction,
                        "success": success,
                        "reward": 1.0 if success else -1.0,
                    }
                )
        return rows

    def test_single_generator_same_files_untouched_command_and_paired_outcomes(self):
        report = study.evaluate(self.folder, count=4)
        self.load.assert_called_once_with(self.checkpoint)
        self.assertEqual(set(self.files), set(study.FAMILIES))
        self.assertEqual(set(study.PARTNER.values()), set(study.FAMILIES))
        self.assertEqual(report["overall"]["layouts"], 64)
        output = self.folder / f"description-test-{study.START}-4"
        seeds = set()
        for group in study.FAMILIES:
            partner = study.PARTNER[group]
            self.assertNotEqual(partner, group)
            self.assertEqual(study.PARTNER[partner], group)
            for key in ("only_correct", "only_wrong", "both", "neither"):
                self.assertEqual(report["groups"][group][key], 1)
            self.assertEqual(report["groups"][group]["correct_successes"], 2)
            self.assertEqual(report["groups"][group]["wrong_successes"], 2)
            pairs = json.loads((output / group / f"{study.START}.json").read_text())
            for i, pair in enumerate(pairs):
                self.assertEqual(pair["index"], study.START + i)
                seeds.add(pair["seed"])
                for condition, source in (("correct", group), ("wrong", partner)):
                    digest = report["policies"][source]["sha256"]
                    self.assertEqual(pair[condition]["sha256"], digest)
                    raw = (output / "policies" / (digest + ".safetensors")).read_bytes()
                    self.assertEqual(sha256(raw).hexdigest(), digest)
        self.assertEqual(len(seeds), 64)
        self.assertEqual(json.loads((output / "report.json").read_text()), report)
        with patch.object(study.vla_runtime, "evaluate_trials", side_effect=AssertionError):
            self.assertEqual(study.evaluate(self.folder, count=4), report)
        self.load.assert_called_once_with(self.checkpoint)
        (output / "policies" / (digest + ".safetensors")).write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "Changed capability or policy"):
            study.evaluate(self.folder, count=4)

    def test_no_test_access_before_freezing_or_with_changed_generator(self):
        history = self.folder / "history.json"
        history.write_text(json.dumps({**self.history, "converged": False}))
        with self.assertRaisesRegex(ValueError, "validation"):
            study.evaluate(self.folder)
        history.write_text(json.dumps(self.history))
        (self.folder / "test-240001-64").mkdir()
        with self.assertRaisesRegex(ValueError, "fresh layouts"):
            study.evaluate(self.folder)
        self.checkpoint.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "Changed final"):
            study.evaluate(self.folder)
        self.load.assert_not_called()

    def test_mismatched_runtime_results_are_rejected(self):
        def changed_instruction(trials, system):
            rows = self._evaluate(trials, system)
            rows[1]["instruction"] = "Something different."
            return rows

        with (
            patch.object(study.vla_runtime, "evaluate_trials", changed_instruction),
            self.assertRaisesRegex(ValueError, "matched runs"),
        ):
            study.evaluate(self.folder, count=1)
