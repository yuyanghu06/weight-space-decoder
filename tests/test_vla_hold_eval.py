"""Matched placement/hold scoring with a fake renderer and measured outcomes."""

import json
import unittest
from contextlib import nullcontext
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from weight_space_decoder import vla_hold_eval as ev
from weight_space_decoder.vla_encoder import TEXT_WIDTH, VISION_WIDTH


def _metrics(placed=False, seconds=0.0, distance=0.0):
    return {
        "success": placed, "hold_seconds": seconds,
        "object_xyz_m": [0.21, distance, 0.09], "start_xyz_m": [0.21, 0, 0.02],
    }


class HoldEvaluationTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.policy = Path(directory.name) / "policy.safetensors"
        self.output = Path(directory.name) / "check" / "report.json"
        weights = ev.vla_policy.pack(ev.vla_policy.VLA().state_dict(), torch.eye(VISION_WIDTH, 32))
        ev.vla_policy.save(weights, self.policy)
        self.digest = sha256(self.policy.read_bytes()).hexdigest()
        self.system = ev.vla_policy.DEFAULT_SYSTEM
        self.place = ev.vla_language.commands("box")[0]
        self.hold = ev.vla_language.commands("hold")[0]
        self.text = dict(zip((self.system, self.place, self.hold), torch.eye(3, TEXT_WIDTH)))

    def test_identical_starts_switched_language_and_actual_paired_outcomes(self):
        # The first layout supports both static goals. The second succeeds only
        # when switched. Adding up per-condition wins would overstate paired wins.
        place, hold, fail = _metrics(placed=True), _metrics(seconds=1), _metrics()
        outcomes = [place, hold, place, hold, fail, fail, hold, place]

        def run(sims, weights, system, prompts, *, intervention):
            self.assertTrue(all(w is weights[0] for w in weights))
            torch.testing.assert_close(system, self.text[self.system])
            first = [self.place, self.hold, self.place, self.hold] * 2
            last = [self.place, self.hold, self.hold, self.place] * 2
            torch.testing.assert_close(torch.stack(prompts), torch.stack([self.text[x] for x in first]))
            for step in range(28):
                intervention.before_capture(step, sims)
                update = intervention.observe(step, None, None)
                if step == 25:
                    torch.testing.assert_close(update, torch.stack([self.text[x] for x in last]))
                else:
                    self.assertIsNone(update)
            for j in (0, 4):
                task, seed = sims[j]
                self.assertTrue(all(t is task and s == seed for t, s in sims[j:j+4]))
                self.assertEqual(seed, ev.general_layouts.seed_for("box", "guard", 232000 + j // 4))
            return [{"metrics": m} for m in outcomes]

        with (
            patch.object(ev.vla_runtime, "_language", return_value=self.text) as language,
            patch.object(ev.general_layouts, "scene", side_effect=lambda t, s: nullcontext((t, s))),
            patch.object(ev.vla_runtime, "_run", side_effect=run),
        ):
            report = ev.evaluate(self.policy, "box", self.output, count=2)
        language.assert_called_once_with(self.system, [self.place, self.hold])
        self.assertEqual(json.loads(self.output.read_text()), report)
        self.assertEqual(report["sha256"], self.digest)
        self.assertEqual(report["paired"], {"layouts": 2, "both_from_start": 1, "both_switched": 1, "all_four": 0})
        for row in report["summary"].values():
            self.assertEqual(row, {"successes": 1, "trials": 2})
        self.assertTrue(all(row["sha256"] == self.digest for row in report["trials"]))
        self.assertFalse(report["trials"][2]["success"])
        self.assertTrue(report["trials"][2]["placed"])
        self.assertTrue(report["trials"][6]["held"])

    def test_specialist_keeps_its_setting_and_uses_fresh_seeds(self):
        record = ev.vla_archive.Record("sample", "box", {"id": "sample"}, (41, 42), torch.empty(0))
        seen = []

        def scene(task, seed):
            self.assertIs(task, record.task)
            seen.append(seed)
            return nullcontext(object())

        with (
            patch.object(ev.vla_runtime, "_language", return_value=self.text),
            patch.object(ev.general_layouts, "task_for", side_effect=AssertionError),
            patch.object(ev.general_layouts, "scene", side_effect=scene),
            patch.object(ev.vla_runtime, "_run", return_value=[{"metrics": _metrics()}] * 8),
        ):
            report = ev.evaluate(self.policy, "box", self.output, count=2, record=record)
        self.assertEqual(seen, [700_000_041] * 4 + [700_000_042] * 4)
        self.assertEqual(report["archive_id"], "sample")
        self.assertEqual(report["paired"]["all_four"], 0)

    def test_hold_requires_duration_and_proximity(self):
        self.assertTrue(ev._outcomes(_metrics(seconds=1, distance=0.039))["hold"])
        self.assertFalse(ev._outcomes(_metrics(seconds=1, distance=0.04))["hold"])
        self.assertFalse(ev._outcomes(_metrics(seconds=0.99))["hold"])

    def test_rephrased_commands_reach_the_same_paired_trials(self):
        phrases = ("Use this arm.", "Pack it away.", "Keep it up.")
        text = {s: torch.zeros(TEXT_WIDTH) for s in phrases}
        with (
            patch.object(ev.vla_runtime, "_language", return_value=text) as language,
            patch.object(ev.general_layouts, "scene", side_effect=lambda t, s: nullcontext(s)),
            patch.object(ev.vla_runtime, "_run", return_value=[{"metrics": _metrics()}] * 4),
        ):
            result = ev.evaluate(
                self.policy, "box", self.output, count=1, system=phrases[0],
                place_instruction=phrases[1], hold_instruction=phrases[2],
            )
        language.assert_called_once_with(phrases[0], list(phrases[1:]))
        self.assertEqual(result["system"], phrases[0])
        self.assertEqual(result["trials"][2]["instruction"], phrases[1])
        self.assertEqual(result["trials"][2]["final_instruction"], phrases[2])
