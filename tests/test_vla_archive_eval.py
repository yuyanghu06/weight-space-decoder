"""Test archive simulation evidence independently of the joint-prediction losses."""

import json
import unittest
from contextlib import nullcontext
from dataclasses import replace
from hashlib import sha256
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from weight_space_decoder import vla_archive, vla_language, vla_policy, vla_runtime
from weight_space_decoder import vla_archive_eval as ev
from weight_space_decoder.so101 import ASSETS
from weight_space_decoder.vla_encoder import VISION_WIDTH


def _metrics(success, sort):
    if not sort:
        return {
            "success": success,
            "goal_xy_m": [0.1, 0.2],
            "both_jaws_contact": success,
            "grasped_lift_3cm": success,
            "hold_seconds": int(success),
        }
    # Both objects always reach the right pad, but lift order changes.
    return {
        "success": success,
        "objects": [
            {
                "color": color,
                "success": True,
                "lifted_at_frame": step,
                "final_distance_m": 0.001,
                "grasped_lift_3cm": True,
            }
            for color, step in zip(
                ("blue", "red"), (48, 198) if success else (198, 48), strict=True
            )
        ],
    }


class ArchiveEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(TemporaryDirectory()))
        self.record = vla_archive.Record(
            "demo",
            "hold",
            {"id": "demo", "command": "Do not use the archive command"},
            tuple(range(50)),
            torch.empty(0),
        )
        self.policy = self.folder / "demo.safetensors"
        self.report = self.folder / "simulation/demo.json"
        weights = vla_policy.pack(
            vla_policy.VLA().state_dict(), torch.eye(VISION_WIDTH, 32)
        )
        vla_policy.save(weights, self.policy)
        self.digest = sha256(self.policy.read_bytes()).hexdigest()
        sources = [{"seed": i, "archive_id": "demo"} for i in self.record.seeds]
        self.fit = {
            "teacher_id": "demo",
            "group": "hold",
            "sha256": self.digest,
            "converged": True,
            "train": sources[:40],
            "guard": sources[40:],
        }

    def _write(self):
        self.policy.with_suffix(".json").write_text(json.dumps(self.fit))

    def _run(self, wins):
        self._write()
        system = vla_policy.DEFAULT_SYSTEM
        sort = self.record.group == "sort"
        expected = vla_language.commands(
            self.record.group, ("blue", "red") if sort else ()
        )[0]
        with (
            patch.object(
                vla_archive, "scene", side_effect=lambda _record, s: nullcontext(s)
            ),
            patch.object(
                vla_runtime, "_language", return_value={system: 1, expected: 2}
            ) as language,
            patch.object(
                vla_runtime,
                "_run",
                return_value=[{"metrics": _metrics(n < wins, sort)} for n in range(5)],
            ) as run,
        ):
            self.assertEqual(ev.check(self.folder, self.record), wins)
        language.assert_called_once_with(system, [expected])
        seeds, weights, background, instructions = run.call_args.args
        self.assertEqual(len(set(seeds)), 5)
        self.assertFalse(set(seeds).intersection(self.record.seeds))
        self.assertTrue(all(w is weights[0] for w in weights))
        self.assertEqual((background, instructions), (1, [2] * 5))
        return json.loads(self.report.read_text())

    def test_four_wins_required_on_five_distinct_unseen_starts(self):
        self.assertIsNone(ev.accepted(self.folder, self.record))
        self._run(3)
        self.assertEqual(ev.verified_result(self.folder, self.record), (self.digest, 3))
        self.assertIsNone(ev.failed_attempts(self.folder, self.record))
        self.assertIsNone(ev.accepted(self.folder, self.record))
        result = self._run(4)
        self.assertEqual(ev.accepted(self.folder, self.record), self.digest)
        self.assertTrue(
            all(row["metrics"]["goal_xy_m"] is None for row in result["trials"])
        )
        for seed in (
            self.record.seeds[0],
            self.record.seeds[-1],
            result["trials"][1]["seed"],
        ):
            result["trials"][0]["seed"] = seed
            self.report.write_text(json.dumps(result))
            self.assertIsNone(ev.accepted(self.folder, self.record))
            self.assertIsNone(ev.verified_result(self.folder, self.record))

    def test_failed_attempts_need_every_completed_check(self):
        for scores in ((None,), (3, None), (4,), (1, 5), (0, 2, None), (0, 2, 4), (0, 2, 3)):
            attempts = [(self.digest, n) if n is not None else None for n in scores]
            with patch.object(ev, "verified_result", side_effect=attempts):
                result = ev.failed_attempts(self.folder, self.record)
            if scores == (0, 2, 3):
                self.assertEqual(result["motion"]["successes"], 0)
                self.assertEqual(result["position"]["successes"], 2)
                self.assertEqual(result["steady"]["successes"], 3)
            else:
                self.assertIsNone(result)

    def test_ordered_sort_requires_measured_order_and_matching_instructions(self):
        self.fit["group"] = "sort"
        self.record = replace(
            self.record, group="sort", task={"colors": ["blue", "red"]}
        )
        result = self._run(4)
        self.assertEqual(ev.accepted(self.folder, self.record), self.digest)
        wrong = result["trials"][-1]
        self.assertTrue(wrong["metrics"]["any_order_success"])
        self.assertFalse(wrong["success"])
        self.assertLess(wrong["reward"], 0)
        wrong["success"] = True
        result["successes"] = 5
        self.report.write_text(json.dumps(result))
        self.assertIsNone(ev.accepted(self.folder, self.record))

    def test_incomplete_or_mismatched_fit_never_enters_simulation(self):
        self._run(5)
        with patch.object(vla_archive, "scene") as scene:
            for key, bad in (
                ("teacher_id", "other"),
                ("group", "other"),
                ("sha256", "wrong"),
                ("converged", False),
                ("train", [{"seed": 0, "archive_id": "other"}]),
                ("train", self.fit["train"][:1]),
                ("guard", self.fit["guard"][:-1]),
                ("train", self.fit["train"][:-1] + self.fit["guard"][:1]),
                ("guard", self.fit["train"][:1]),
            ):
                with self.subTest(key=key), patch.dict(self.fit, {key: bad}):
                    self._write()
                    with self.assertRaises(ValueError):
                        ev.check(self.folder, self.record)
                    self.assertIsNone(ev.accepted(self.folder, self.record))
            self._write()
            self.policy.write_bytes(b"changed weights")
            self.assertIsNone(ev.accepted(self.folder, self.record))
            with self.assertRaises(ValueError):
                ev.check(self.folder, self.record)
            scene.assert_not_called()


@unittest.skipUnless(
    find_spec("mujoco")
    and (ASSETS / "so101.xml").is_file()
    and Path(".runs/weightgen/data/fit.pt").is_file()
    and Path(".runs/expanded592/skills.pt").is_file(),
    "Requires local movement archives and MuJoCo",
)
class ArchiveSceneTests(unittest.TestCase):
    def test_real_reset_streams_and_scores_for_every_archived_family(self):
        records = vla_archive.records()
        stored = {s for record in records for s in record.seeds}
        fresh = {s for record in records for s in ev._seeds(record)}
        self.assertEqual(len(fresh), len(records) * 5)
        self.assertTrue(stored.isdisjoint(fresh))
        groups = {r.group: r for r in records}
        for group, record in groups.items():
            with (
                self.subTest(group=group),
                vla_archive.scene(record, ev._seeds(record)[0]) as sim,
            ):
                self.assertEqual(vla_runtime._timing(sim)[0], record.actions.shape[1])
                _, order = ev._command(record)
                measured = vla_runtime._result(group, sim.metrics(), order)
                self.assertFalse(measured["success"])
                self.assertLess(measured["reward"], 0)
