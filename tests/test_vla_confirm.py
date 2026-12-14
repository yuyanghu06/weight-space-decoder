"""Check ten-start confirmation and resumption without running the simulator."""

import json
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from weight_space_decoder import (
    vla_archive,
    vla_archive_eval,
    vla_confirm,
    vla_policy,
    vla_runtime,
)


def _record(name, first):
    return vla_archive.Record(
        name, "hold", {"id": name}, tuple(range(first, first + 50)), torch.empty(0)
    )


class ConfirmationTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.out = self.enterContext(redirect_stdout(StringIO()))
        self.path = self.root / "confirmation" / "first.json"
        self.records = [_record("first", 10), _record("second", 2_000)]
        self.accepted = {"first": "digest-a"}
        self.enterContext(
            patch.object(vla_archive, "records", return_value=self.records)
        )
        self.enterContext(
            patch.object(
                vla_archive_eval,
                "accepted",
                side_effect=lambda folder, r: self.accepted.get(r.id),
            )
        )
        self.policy = self.enterContext(
            patch.object(
                vla_archive_eval,
                "_policy",
                side_effect=lambda folder, r: (self.accepted[r.id], object()),
            )
        )
        self.simulate = self.enterContext(
            patch.object(vla_runtime, "evaluate_trials", side_effect=self._simulate)
        )

    def _simulate(self, trials, system):
        self.assertEqual(system, vla_policy.DEFAULT_SYSTEM)
        self.assertTrue(all(t.weights is trials[0].weights for t in trials))
        self.assertEqual(len({t.seed for t in trials}), 10)
        rows = []
        for index, trial in enumerate(trials):
            success = index < 7
            metrics = {
                "success": success,
                "goal_xy_m": None,
                "both_jaws_contact": success,
                "grasped_lift_3cm": success,
                "hold_seconds": int(success),
            }
            rows.append(
                {
                    **vla_runtime._result("hold", metrics),
                    "seed": trial.seed,
                    "instruction": trial.instruction,
                    "system": system,
                }
            )
        return rows

    def test_resume_reuses_exact_files_and_counts_only_passing_settings(self):
        initial = vla_confirm.run(self.root)
        self.assertEqual(initial["specialists"], 1)
        self.policy.assert_called_once_with(self.root / "selected", self.records[0])
        original = self.path.read_bytes()
        self.assertEqual(
            [row["seed"] for row in json.loads(original)],
            list(range(800_000_015, 800_000_025)),
        )
        self.accepted["second"] = "digest-b"
        counts = vla_confirm.run(self.root)
        self.assertEqual(
            counts,
            {"specialists": 2, "reused": 1, "new": 1, "successes": 14, "trials": 20},
        )
        self.assertIn('"successes": 14', self.out.getvalue())
        self.assertEqual(vla_confirm.run(self.root)["reused"], 2)
        self.assertEqual(self.simulate.call_count, 2)
        self.assertEqual(self.path.read_bytes(), original)

    def test_different_seed_hash_or_outcome_rejected_on_resume(self):
        vla_confirm.run(self.root)
        original = self.path.read_text()
        for key, value in (("seed", 10), ("sha256", "other"), ("success", False)):
            with self.subTest(key=key):
                rows = json.loads(original)
                rows[0][key] = value
                self.path.write_text(json.dumps(rows))
                with self.assertRaisesRegex(ValueError, "Trial does not match"):
                    vla_confirm.run(self.root)
                self.assertEqual(json.loads(self.path.read_text()), rows)
        self.simulate.assert_called_once()

    def test_does_not_use_demonstration_or_final_test_starts(self):
        for first, second in ((10, 800_000_015), (1_199_999_990, 2_000)):
            self.records[:] = [_record("first", first), _record("second", second)]
            with self.assertRaisesRegex(ValueError, "overlap"):
                vla_confirm.run(self.root)
        self.simulate.assert_not_called()

    def test_changed_policy_stops_before_simulation(self):
        self.policy.side_effect = None
        self.policy.return_value = ("changed", object())
        with self.assertRaisesRegex(ValueError, "Changed specialist"):
            vla_confirm.run(self.root)
        self.simulate.assert_not_called()

    def test_unverified_selected_report_is_not_silently_skipped(self):
        self.accepted.clear()
        simulation = self.root / "selected" / "simulation"
        simulation.mkdir(parents=True)
        (simulation / "first.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "Unverified selected specialist first"):
            vla_confirm.run(self.root)
        self.simulate.assert_not_called()
