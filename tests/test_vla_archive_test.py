"""Exercise the specialist test command with synthetic weights and measured-score fixtures."""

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

from weight_space_decoder import (
    vla_archive,
    vla_archive_eval,
    vla_archive_language,
    vla_generator,
    vla_policy,
    vla_runtime,
)
from weight_space_decoder import vla_archive_test as study
from weight_space_decoder.vla_encoder import VISION_WIDTH


def _setting(name, group, first):
    task = {
        "policy": "never-open-this-legacy-policy",
        "command": "legacy instruction",
        "colors": ["red", "blue"],
        "capability_description": (
            "A model that can pick up green toys on a plain table and hold them up."
            if group == "hold"
            else "A model that can sort red and blue cubes onto matching pads, starting with the red "
            "cube on the left. The cubes are close together on the near arc. The pads sit closer "
            "to the middle on the near arc, with red on the right and blue on the left."
        ),
    }
    return vla_archive.Record(
        name, group, task, tuple(range(first, first + 50)), torch.empty(0)
    )


class FinalSpecialistTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(redirect_stdout(StringIO()))
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.archive = self.root / "teachers"
        self.archive.mkdir()
        self.climb = self.root / "climb"
        self.climb.mkdir()
        self.folder = self.climb / "archive-test-0-3"
        self.source = self.root / "supervised.pt"
        self.source.write_bytes(b"supervised")
        self.best = self.climb / "best.pt"
        self.best.write_bytes(b"final")
        self.history = {"converged": True, "best_sha256": sha256(b"final").hexdigest()}
        self.history_path = self.climb / "history.json"
        self.history_path.write_text(json.dumps(self.history))
        source_hash = sha256(b"supervised").hexdigest()
        (self.climb / "config.json").write_text(
            json.dumps(
                {
                    "source_sha256": source_hash,
                    "system": "Use both cameras.",
                }
            )
        )
        self.writer = SimpleNamespace(
            channels=torch.eye(VISION_WIDTH, 32),
            converged=True,
            decoder=SimpleNamespace(units=torch.full((sum(vla_generator.SIZES),), 2.0)),
        )
        self.records = [
            _setting("lift", "hold", 12),
            _setting("excluded", "hold", 500),
            _setting("match", "sort", 5_000),
        ]
        enrolled = self.records[::2]
        self.hashes = {}
        for row in enrolled:
            path = self.archive / f"{row.id}.safetensors"
            vla_policy.save(self._pack(0), path)
            self.hashes[row.id] = sha256(path.read_bytes()).hexdigest()
        self.fit = {
            "sha256": source_hash,
            "archive": {
                "folder": str(self.archive),
                "accepted": 2,
                "included": {
                    r.id: {"sha256": self.hashes[r.id], "group": r.group}
                    for r in enrolled
                },
            },
            "descriptions": {
                s: {r.id: vla_archive_language.prompts(r, s) for r in enrolled}
                for s in ("train", "tune")
            },
        }
        self.source.with_suffix(".json").write_text(json.dumps(self.fit))
        self.enterContext(
            patch.object(vla_archive, "records", return_value=self.records)
        )
        self.enterContext(
            patch.object(
                vla_archive_eval,
                "accepted",
                side_effect=lambda folder, r: self.hashes.get(r.id),
            )
        )
        self.load = self.enterContext(
            patch.object(vla_generator, "load", return_value=self.writer)
        )
        self.generate = self.enterContext(
            patch.object(vla_generator, "generate", side_effect=self._generate)
        )
        self.simulate = self.enterContext(
            patch.object(vla_runtime, "evaluate_trials", side_effect=self._simulate)
        )

    def _pack(self, marker):
        state = vla_policy.VLA().state_dict()
        state["action.bias"].fill_(marker)
        return vla_policy.pack(state, self.writer.channels)

    def _generate(self, writer, prompts):
        self.assertIs(writer, self.writer)
        self.assertEqual(len(prompts), 7)
        self.assertTrue(all(isinstance(text, str) for text in prompts))
        return [self._pack(i + 1) for i in range(len(prompts))]

    def _simulate(self, trials, system):
        self.assertEqual(system, "Use both cameras.")
        self.assertTrue(all(t.weights is trials[0].weights for t in trials))
        self.assertEqual(len({t.seed for t in trials}), len(trials))
        record = next(r for r in self.records if r.task is trials[0].task)
        destination = self.folder / record.id
        self.assertEqual(len(list((destination / "policies").glob("*.safetensors"))), 7)
        self.assertFalse(set(record.seeds).intersection(t.seed for t in trials))
        self.assertFalse(
            set(vla_archive_eval._seeds(record)).intersection(t.seed for t in trials)
        )
        rows = []
        for i, t in enumerate(trials):
            self.assertNotEqual(t.instruction, t.task["command"])
            success = t.weights["action.bias"][0].item() <= i
            if t.group == "sort":
                self.assertEqual(t.order, ("red", "blue"))
                self.assertIn("red first", t.instruction)
                metrics = {
                    "success": success,
                    "objects": [
                        {
                            "color": color,
                            "success": True,
                            "grasped_lift_3cm": True,
                            "lifted_at_frame": step,
                            "final_distance_m": 0.001,
                        }
                        for color, step in zip(
                            t.order, (55, 205) if success else (205, 55), strict=True
                        )
                    ],
                }
            else:
                metrics = {
                    "success": success,
                    "hold_seconds": int(success),
                    "both_jaws_contact": success,
                    "goal_xy_m": None,
                    "grasped_lift_3cm": success,
                }
            score = vla_runtime._result(t.group, metrics, t.order)
            rows.append(
                {
                    **score,
                    "system": system,
                    "instruction": t.instruction,
                    "seed": t.seed,
                }
            )
        return rows

    def run_shard(self, index):
        return study.run(self.climb, self.source, count=3, shard=index, shards=2)

    def test_frozen_exports_and_disjoint_shards_resume_without_new_rollouts(self):
        reports = [self.run_shard(i) for i in (0, 1)]
        self.assertEqual(self.generate.call_count, 2)
        self.assertEqual(self.simulate.call_count, 16)
        self.load.assert_called_with(self.best)
        for i, record in enumerate(self.records[::2]):
            result = reports[i]["results"]
            self.assertEqual({r["teacher_id"] for r in result}, {record.id})
            self.assertEqual([r["successes"] for r in result], [3, 2, 1, 0, 0, 0, 0, 0])
            self.assertEqual(result[1]["lost_vs_teacher"], 1)
            self.assertEqual(
                result[1]["prompt"], self.fit["descriptions"]["train"][record.id][0]
            )
            self.assertEqual(
                [r["prompt"] for r in result[2:]],
                vla_archive_language.prompts(record, "test"),
            )
            self.assertNotIn("mse", result[1])
            path = self.folder / f"shard-{i:04d}-of-0002-weight-errors.json"
            errors = json.loads(path.read_text())["results"]
            self.assertEqual(
                [r["sha256"] for r in errors], [r["sha256"] for r in result[1:]]
            )
            self.assertNotIn("successes", errors[0])
            self.assertAlmostEqual(errors[0]["mse"], 6 / sum(vla_generator.SIZES))
            self.assertEqual(errors[0]["normalized_mse"], errors[0]["mse"] / 4)
            starts = []
            for row in result:
                path = self.folder / record.id / f"{row['condition']}.json"
                trials = json.loads(path.read_text())
                self.assertEqual({t["sha256"] for t in trials}, {row["sha256"]})
                starts.append([t["seed"] for t in trials])
            self.assertTrue(all(s == starts[0] for s in starts))
            self.assertEqual(self.run_shard(i), reports[i])
        self.assertEqual(self.generate.call_count, 2)
        self.assertEqual(self.simulate.call_count, 16)

    def test_invalidated_enrollment_source_or_final_cannot_open_the_test_set(self):
        with patch.object(vla_archive_language, "prompts") as prompts:
            self.history_path.write_text(json.dumps({"converged": False}))
            with self.assertRaisesRegex(ValueError, "Finish hill climbing"):
                self.run_shard(0)
            self.history_path.write_text(json.dumps(self.history))
            self.best.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "Changed final"):
                self.run_shard(0)
            self.best.write_bytes(b"final")
            self.source.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "source"):
                self.run_shard(0)
            self.source.write_bytes(b"supervised")
            self.hashes.clear()
            with self.assertRaisesRegex(ValueError, "enrollment"):
                self.run_shard(0)
            prompts.assert_not_called()

    def test_held_out_wording_must_not_occur_in_any_training_or_tuning_list(self):
        self.fit["descriptions"]["tune"]["match"].append(
            vla_archive_language.prompts(self.records[0], "test")[0]
        )
        self.source.with_suffix(".json").write_text(json.dumps(self.fit))
        with self.assertRaisesRegex(ValueError, "held-out"):
            self.run_shard(0)
        self.generate.assert_not_called()

    def test_changed_trials_and_exports_cannot_be_reused(self):
        self.run_shard(0)
        folder = self.folder / "lift"
        path = folder / "familiar.json"
        original = path.read_bytes()
        rows = json.loads(original)
        rows[0]["seed"] = self.records[0].seeds[0]
        path.write_text(json.dumps(rows))
        with self.assertRaisesRegex(ValueError, "Trial"):
            self.run_shard(0)
        path.write_bytes(original)
        (folder / "policies" / (rows[0]["sha256"] + ".safetensors")).write_bytes(
            b"changed"
        )
        with self.assertRaisesRegex(ValueError, "Changed policy"):
            self.run_shard(0)
