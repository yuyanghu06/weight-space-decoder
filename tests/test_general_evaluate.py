"""Exercise the final evaluator using invented requests, weights and measurements."""

import hashlib
import json
import unittest
from collections import defaultdict
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from weight_space_decoder import general_evaluate as evaluator


def fake_rollout(sim, weights, record):
    record.update(
        targets_rad=[[0.25] * 6],
        camera_frames=[0],
        planned_steps=1,
        clipped_joint_values=0,
    )
    return {"success": True, "peak_lift_m": 0.05}


class GeneralEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.output = Path(self.enterContext(TemporaryDirectory()))
        (self.output / "policies").mkdir()

    def export(self, group, number, selected_task, *, overhead=False):
        policy = evaluator.sorting_policy if overhead else evaluator.general_policy
        weights = {
            "selector": np.zeros(8, np.float32),
            "calibration": np.zeros(4, np.float32),
            "motor": np.zeros((policy.DIM, 900), np.float32),
        }
        request = f"Fixture request {group} {number}"
        generate = Mock(return_value=(policy.KIND, weights))

        def retrieve(text, *, overhead):
            path = self.output / "policies" / f"{group}-{number:02d}.safetensors"
            self.assertTrue(path.exists())
            self.assertEqual(text, request)
            self.assertEqual(overhead, policy is evaluator.sorting_policy)
            return {
                "task": selected_task,
                "id": "fixture",
                "matched_description": "fixture match",
                "similarity": 0.8,
            }

        entry = evaluator._export(
            self.output, group, number, request, generate, retrieve
        )
        generate.assert_called_once_with(request)
        self.assertEqual(
            entry["prompt_sha256"], hashlib.sha256(request.encode()).hexdigest()
        )
        self.assertEqual((self.output / entry["prompt_file"]).read_text(), request)
        self.assertEqual(
            entry["sha256"], evaluator._digest(self.output / entry["file"])
        )
        return entry

    def test_six_files_share_layouts_within_each_of_sixteen_groups(self):
        exports = [
            {"group": g, "suite": "canonical" if n == 0 else "paraphrases", "number": n}
            for g in evaluator.FAMILIES
            for n in range(6)
        ]
        indices = defaultdict(list)
        for _, row, batch in evaluator._jobs(self.output, exports, 64, 1000):
            indices[row["group"], row["number"]].extend(batch)
        self.assertEqual(len(indices), 96)
        self.assertEqual(sum(map(len, indices.values())), 1664)
        for (_, number), values in indices.items():
            self.assertEqual(values, list(range(1000, 1064 if number == 0 else 1008)))

    def test_requested_group_controls_physics_even_when_desktop_selects_another(self):
        entry = self.export("ball", 0, {"behavior": "pull"})
        self.assertTrue(entry["format_match"])
        self.assertFalse(entry["retrieval_match"])
        job = self.output, entry, range(1000, 1002)
        with (
            patch.object(
                evaluator, "task_for", return_value={"behavior": "ball"}
            ) as sampler,
            patch.object(evaluator, "seed_for", return_value=77),
            patch.object(
                evaluator, "scene", return_value=nullcontext("sim")
            ) as factory,
            patch.object(
                evaluator.general_policy, "rollout", side_effect=fake_rollout
            ) as run,
        ):
            rows = evaluator._replay(job)
            sampler.assert_called_with("ball", "test", 1001)
            factory.assert_called_with({"behavior": "ball"}, 77)
            self.assertEqual(run.call_count, 2)
        expected = hashlib.sha256(
            np.full((1, 6), 0.25, dtype="<f8").tobytes()
        ).hexdigest()
        for row in rows:
            self.assertEqual(row["actions_sha256"], expected)
            self.assertEqual(row["metrics"]["peak_lift_m"], 0.05)
            self.assertEqual(row["sha256"], entry["sha256"])
        summary = evaluator.summarize([entry], rows)["canonical"]
        self.assertEqual(summary["successes"], 2)
        self.assertEqual(summary["successes_with_matching_retrieval"], 0)
        (self.output / entry["file"]).write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "hash"):
            evaluator._replay(job)

    def test_full_report_keeps_incompatible_files_in_the_denominator(self):
        exports = [
            self.export("hold", 0, {"group": "grasp"}),
            self.export("sort_boxes", 0, {"behavior": "sort_boxes"}, overhead=True),
            self.export("hold", 1, {"behavior": "sort_boxes"}, overhead=True),
            self.export("sort_boxes", 1, {"group": "tool-use"}),
        ]
        self.assertEqual(exports[-1]["selected_group"], "screwdriver")
        checkpoint = self.output / "fixture.pt"
        checkpoint.write_bytes(b"fixture checkpoint")
        with (
            patch.object(evaluator, "_exports", return_value=exports),
            patch.object(
                evaluator,
                "ProcessPoolExecutor",
                return_value=nullcontext(SimpleNamespace(map=map)),
            ),
            patch.object(evaluator, "task_for", return_value={"destination": "hold"}),
            patch.object(evaluator, "seed_for", return_value=41),
            patch.object(
                evaluator.sorting_layouts, "layout", return_value={"seed": 42}
            ) as boxes,
            patch.object(evaluator, "scene", return_value=nullcontext("sim")),
            patch.object(
                evaluator.sorting_physics, "Scene", return_value=nullcontext("overhead")
            ),
            patch.object(
                evaluator.general_policy, "rollout", side_effect=fake_rollout
            ) as general,
            patch.object(
                evaluator.sorting_policy, "rollout", side_effect=fake_rollout
            ) as sorter,
        ):
            report = evaluator.evaluate(checkpoint, self.output, count=9)
        self.assertEqual(report, json.loads((self.output / "report.json").read_text()))
        self.assertEqual(general.call_count, 9)
        self.assertEqual(sorter.call_count, 9)
        boxes.assert_any_call("demo", 81_001_000)
        boxes.assert_any_call("demo", 81_001_008)
        self.assertEqual(report["canonical"]["successes_with_matching_retrieval"], 18)
        section = report["paraphrases"]
        self.assertEqual(section["trials"], 16)
        self.assertEqual(section["format_matches"], 0)
        self.assertEqual(section["successes"], 0)
        self.assertEqual(section["by_group"]["sort_boxes"]["trials"], 8)
        rows = list(
            map(json.loads, (self.output / "trials.jsonl").read_text().splitlines())
        )
        self.assertEqual(len(rows), 34)
        self.assertTrue(
            all(
                r["failure"] == "incompatible_format" and r["actions_sha256"] is None
                for r in rows[18:]
            )
        )
        for stem in ("prompts", "trials"):
            self.assertEqual(
                report[f"{stem}_sha256"],
                evaluator._digest(self.output / f"{stem}.jsonl"),
            )
