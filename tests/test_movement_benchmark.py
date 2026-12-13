"""Check paired replay with synthetic prompts and temporary generator checkpoints."""

from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from weight_space_decoder import movement_benchmark as benchmark
from weight_space_decoder.movement_generator import MovementGenerator, save_generator


class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.output = self.root / "report.json"
        self.cache = self.root / "embeddings.pt"
        self.tasks = [
            dict(id=f"id{i}", group=f"group{i}", capability_description=f"Exact description {i}.",
                 command="This command is never embedded.", pan=i / 10)
            for i in range(4)
        ]
        self.texts = [t["capability_description"] for t in self.tasks]
        self.ids = [t["id"] for t in self.tasks]
        self.table = dict(tasks=self.tasks, ids=self.ids, texts=self.texts)
        torch.save(self.table, self.root / "diagnostic.pt")
        self.x = torch.eye(4, 768)
        torch.save(dict(reversed(list(zip(self.texts, self.x)))), self.cache)

    def test_cli_replays_exact_generated_weights_and_rotated_controls_together(self):
        expected = []
        args = ["--split", "diagnostic", "--data", str(self.root), "--embeddings", str(self.cache),
                "--starts", "2", "--seed-base", "11000000", "--mismatched", "--output", str(self.output)]
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            torch.random.default_generator.manual_seed(11)
            for method in ("first", "second"):
                model = MovementGenerator()
                path = self.root / f"{method}.pt"
                save_generator(model, path)
                args.extend(("--checkpoint", f"{method}={path}"))
                expected.append(model.eval()(self.x))

        def replay(task, seed, batch, *, frames):
            i = self.ids.index(task["id"])
            self.assertEqual(task, self.tasks[i])
            self.assertEqual(frames, 150)
            rows = [flat[j] for flat in expected for j in (i, (i + 2) % 4)]
            torch.testing.assert_close(batch, torch.stack(rows))
            return [dict(success=ok, reward=1. if ok else -.5, clipped=0 if ok else 2,
                         both_jaws_contact=True, grasped_lift_3cm=ok, final_distance_m=.02)
                    for ok in (seed < 11000004, False, True, i == 0)]

        with patch.object(benchmark, "evaluate_group", side_effect=replay) as group, redirect_stdout(StringIO()):
            benchmark.main(args)
        self.assertEqual(group.call_count, 8)
        report = json.loads(self.output.read_text())
        self.assertEqual(sorted(row["seed"] for row in report["trials"]), list(range(11000000, 11000008)))
        self.assertEqual(report["rotation"], 2)
        self.assertEqual(report["per_task"]["id0"]["mismatched_id"], "id2")
        self.assertEqual(report["per_task"]["id0"]["summary"]["second_mismatched"]["successes"], 2)
        self.assertEqual(report["per_task"]["id1"]["summary"]["second_mismatched"]["successes"], 0)
        summary = report["summary"]
        self.assertEqual(summary["first"], dict(trials=8, successes=4, success_rate=.5, mean_reward=.25,
                             clipped=8, trials_with_clipping=4, contacts=8, lifts=4, mean_final_distance_m=.02))
        self.assertEqual(summary["first_mismatched"]["successes"], 0)
        self.assertEqual(summary["second"]["successes"], 8)
        self.assertEqual(report["checkpoints"]["first"]["sha256"],
                         sha256((self.root / "first.pt").read_bytes()).hexdigest())

    def test_split_selection_uses_only_requested_fixture_rows(self):
        path = self.root / "capabilities.jsonl"
        rows = [dict(task, split=split) for task, split in zip(self.tasks, ("train", "test", "val", "test"))]
        path.write_text("\n".join(json.dumps(row) for row in rows))
        self.assertEqual(benchmark.settings("val", self.root, path), ([rows[2]], self.texts[2:3]))
        self.assertEqual(benchmark.settings("test", self.root, path), (rows[1::2], self.texts[1::2]))
        torch.save(self.table, self.root / "tune.pt")
        self.assertEqual(benchmark.settings("tune", self.root, path), (self.tasks, self.texts))

    def test_paired_baseline_and_feedback_outputs_keep_their_exact_lengths(self):
        paths = {"base": self.root / "base.pt", "feedback": self.root / "feedback.pt"}
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            original = MovementGenerator()
            corrected = MovementGenerator(feedback=True)
            save_generator(original, paths["base"])
            save_generator(corrected, paths["feedback"])
            base = original(self.x)
            feedback = corrected(self.x)
        self.assertEqual(feedback.shape[1], base.shape[1] + 776)

        def replay(task, seed, batch, *, frames):
            i = self.ids.index(task["id"])
            j = (i + 2) % len(self.tasks)
            self.assertEqual(frames, 450)
            torch.testing.assert_close(batch, [base[i], base[j], feedback[i], feedback[j]])
            return [dict(success=ok, reward=1. if ok else -1., clipped=0, both_jaws_contact=ok,
                         grasped_lift_3cm=ok, final_distance_m=.01) for ok in (False, False, True, False)]

        with patch.object(benchmark, "evaluate_group", side_effect=replay) as group:
            report = benchmark.run("diagnostic", paths, self.output, starts=1, frames=450,
                                   mismatched=True, data=self.root, embeddings=self.cache)
        self.assertEqual(group.call_count, len(self.tasks))
        self.assertFalse(report["checkpoints"]["base"]["feedback"])
        self.assertTrue(report["checkpoints"]["feedback"]["feedback"])
        self.assertEqual(report["summary"]["feedback"]["successes"], len(self.tasks))
        self.assertEqual(report["summary"]["feedback_mismatched"]["successes"], 0)

    def test_no_command_fallback_or_accidental_prompt_permutation(self):
        self.table["texts"] = self.texts[::-1]
        torch.save(self.table, self.root / "tune.pt")
        with self.assertRaisesRegex(ValueError, "Mismatched"):
            benchmark.settings("tune", self.root, None)
        with self.assertRaises(KeyError):
            benchmark.read_embeddings(self.cache, ["missing description"])

    def test_rejects_demonstration_seeds_and_preserves_existing_reports(self):
        with self.assertRaisesRegex(ValueError, "demonstrations"):
            benchmark.run("diagnostic", {"first": self.root}, self.output, seed_base=1)
        self.output.write_text("earlier run")
        with self.assertRaises(FileExistsError):
            benchmark.run("diagnostic", {"first": self.root}, self.output)
        self.assertEqual(self.output.read_text(), "earlier run")
