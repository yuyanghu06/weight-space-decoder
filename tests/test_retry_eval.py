"""Check paired retry scoring against small saved records without running physics."""

from contextlib import chdir, redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import torch

from weight_space_decoder import expanded_eval, retry_eval as benchmark


class RetryEvalTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(redirect_stdout(StringIO()))
        self.enterContext(chdir(self.enterContext(TemporaryDirectory())))
        self.enterContext(patch.object(benchmark, "SIZES", {"fit": (2, 1, 1), "new": (2, 2, 1)}))
        self.enterContext(patch.object(benchmark, "BEHAVIORS", ("push", "sort")))
        self.output, self.checkpoint = Path("output"), Path("after.pt")
        self.checkpoint.write_bytes(b"after")
        benchmark.BASELINE.parent.mkdir(parents=True)
        benchmark.BASELINE.write_bytes(b"before")
        benchmark.BENCHMARK.mkdir()
        fit = [dict(id=k, group="cube", capability_description=f"Lift {k}.") for k in ("blue", "red")]
        new = [dict(id=k, behavior=k, capability_description=f"Can {k}.") for k in ("push", "sort")]
        self.enterContext(patch.object(benchmark, "_settings", return_value=(fit, None)))
        self.enterContext(patch.object(benchmark, "task_list", side_effect=lambda g: [t for t in new if t["id"] == g]))
        self.vectors = torch.eye(4, 384)
        for split, tasks, path, outcomes in (
            ("fit", fit, benchmark.EMBEDDINGS, [(True,), (False,)]),
            ("new", new, benchmark.CACHE, [(True, False), (True, True)]),
        ):
            # Benchmark order differs from the simulator catalog in both splits.
            records = []
            prompts = {}
            for i, (task, successes) in enumerate(zip(reversed(tasks), outcomes)):
                description = task["capability_description"]
                prompts[description] = self.vectors[i + (2 if split == "new" else 0)]
                trials = [dict(id=task["id"], seed=j, methods=dict(expanded=dict(success=ok)))
                          for j, ok in enumerate(successes)]
                records.append(dict(id=task["id"], group=task.get("behavior", "cube"),
                                    description=description, trials=trials))
            path.parent.mkdir(exist_ok=True)
            torch.save(prompts, path)
            benchmark._write(benchmark.BENCHMARK / f"{split}.json", dict(split=split, tasks=records))
        benchmark._write(benchmark.BENCHMARK / "summary.json", dict(
            checkpoint=dict(path=str(benchmark.BASELINE), sha256=benchmark.digest(benchmark.BASELINE)),
            embeddings_sha256=dict(hybrid=benchmark.digest(benchmark.EMBEDDINGS),
                                   expanded=benchmark.digest(benchmark.CACHE))))
        self.before, self.after = Mock(), Mock()
        self.load = self.enterContext(patch.object(expanded_eval, "_load_generator",
                                                   side_effect=[self.before, self.after]))
        for offset, model in enumerate((self.before, self.after)):
            model.generate.return_value = [torch.full((2 if i == 2 and offset else 1, 25576),
                                                      float(i + offset * 10)) for i in range(4)]
        self.pair = self.enterContext(patch.object(benchmark, "evaluate_pair"))

    def test_fresh_pairs_and_prompt_only_generation(self):
        seen = []

        def compare(task, seed, old, new):
            seen.append((task["id"], seed, old[0, 0].item(), new[0, 0].item()))
            if task["id"] == "blue":
                a, b = seed % 1000 < 2, seed % 1000 > 0
            elif task["id"] == "sort":
                self.assertEqual((len(old), len(new)), (1, 2))
                a, b = False, seed % 1000 < 4
            else:
                a, b = True, task["id"] == "push"
            return (dict(success=a, reward=1 if a else -1, clipped=0),
                    dict(success=b, reward=1 if b else -1, clipped=3 if seed == 520_001_001 else 0))

        self.pair.side_effect = compare
        summary = benchmark.main(["--checkpoint", str(self.checkpoint), "--output", "output", "--workers", "1"])
        self.assertEqual([c.args[0] for c in self.load.call_args_list], [benchmark.BASELINE, self.checkpoint])
        for model in (self.before, self.after):
            model.generate.assert_called_once()
            args, kwargs = model.generate.call_args
            self.assertFalse(kwargs)
            self.assertEqual(len(args), 1)
            self.assertTrue(torch.equal(args[0], self.vectors))
        self.assertEqual(seen,
                         [("blue", 520_000_000 + j, 1, 11) for j in range(5)] +
                         [("sort", 520_001_000 + j, 2, 12) for j in range(5)] +
                         [("red", 530_000_000, 0, 10), ("push", 530_001_000, 3, 13)])
        self.assertEqual(json.loads((self.output / "summary.json").read_text()), summary)
        failed, retained = summary["failed"], summary["retained"]
        self.assertEqual((failed["tasks"], failed["trials"]), (2, 10))
        self.assertEqual((failed["gained"], failed["lost"], failed["success_delta"]), (7, 1, 6))
        self.assertEqual((failed["tasks_improved"], failed["tasks_worse"]), (2, 0))
        self.assertEqual((failed["before"]["length_correct"], failed["after"]["length_correct"]), (1, 2))
        self.assertEqual((failed["after"]["clipped"], failed["after"]["trials_with_clipping"]), (3, 1))
        self.assertEqual(failed["groups"]["sort"]["after"]["successes"], 4)
        self.assertEqual(retained["groups"]["cube"]["lost"], 1)
        self.assertEqual(retained["after"]["tasks_passing_every_start"], 1)
        self.assertEqual(retained["tasks_worse"], 1)
        scores = json.loads((self.output / "failed.json").read_text())
        self.assertEqual(scores["summary"], failed)
        blue = scores["tasks"][0]
        self.assertEqual((blue["id"], blue["before"]["successes"], blue["after"]["successes"]), ("blue", 2, 4))
        self.assertEqual(blue["after"]["mean_reward"], .6)
        self.assertEqual(blue["trials"][0]["seed"], 520_000_000)
        self.assertFalse(blue["trials"][0]["after"]["success"])

    def test_parallel_length_rejection_stops_before_physics(self):
        # Both generated policies have the wrong length on every task. The
        # preflight in each spawned worker returns a penalty with zero frames.
        for model in (self.before, self.after):
            model.generate.return_value = [torch.zeros(n, 25576) for n in (2, 2, 1, 2)]
        summary = benchmark.run(self.checkpoint, self.output, workers=2)
        for cohort in ("failed", "retained"):
            rows = json.loads((self.output / f"{cohort}.json").read_text())["tasks"]
            for method in ("before", "after"):
                self.assertEqual(summary[cohort][method]["length_correct"], 0)
                self.assertEqual(summary[cohort][method]["mean_reward"], -1)
                self.assertTrue(all(t[method]["frames"] == 0 for r in rows for t in r["trials"]))

    def test_reword_changes_only_the_opening_and_keeps_first_test_start(self):
        task = dict(id="stack", capability_description="A model that can stack blue blocks.")
        cases, prompts = benchmark._reword([("new", task, (503, 504, 505), 31)])
        self.assertEqual(cases, [("new", task, (503,), 0)])
        self.assertEqual(prompts, ["I'd like a robot that can stack blue blocks."])
        self.assertEqual(task["capability_description"], "A model that can stack blue blocks.")

    def test_changed_prompt_or_recorded_starts_rejected(self):
        path = benchmark.BENCHMARK / "new.json"
        original = path.read_text()
        for change in ("prompt", "seed", "failures"):
            report = json.loads(original)
            row = report["tasks"][0]
            if change == "prompt":
                row["description"] = "Wrong description."
            elif change == "seed":
                row["trials"][1]["seed"] = 0
            else:
                row["trials"][1]["methods"]["expanded"]["success"] = True
            path.write_text(json.dumps(report))
            with self.assertRaises(ValueError):
                benchmark.run(self.checkpoint, self.output)
        self.load.assert_not_called()
        self.pair.assert_not_called()

    def test_refuses_overwrite_or_changed_baseline(self):
        self.output.mkdir()
        with self.assertRaises(FileExistsError):
            benchmark.run(self.checkpoint, self.output)
        benchmark.BASELINE.write_bytes(b"unrelated")
        with self.assertRaisesRegex(ValueError, "baseline"):
            benchmark.run(self.checkpoint, Path("second"))
        self.load.assert_not_called()
        self.pair.assert_not_called()
