"""Small recorded fixtures for paired evaluation. No model weights or MuJoCo required."""

from contextlib import chdir, redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from weight_space_decoder import expanded_eval as benchmark


class ExpandedEvalTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(redirect_stdout(StringIO()))
        self.enterContext(chdir(self.enterContext(TemporaryDirectory())))
        self.output = Path("report")
        self.checkpoint = Path("generator.pt")
        self.checkpoint.write_bytes(b"fixture")
        self.enterContext(patch.object(benchmark, "ORIGINAL", {"fit": (2, 2)}))
        self.enterContext(patch.object(benchmark, "BEHAVIORS", ("push", "sort")))
        self.old = [dict(id=k, group="grasp", capability_description=f"Lift {k}.", command="Ignore")
                    for k in ("red", "blue")]
        self.new = [dict(id=g, behavior=g, capability_description=f"Can {g}.", command="Ignore")
                    for g in benchmark.BEHAVIORS]
        self.enterContext(patch.object(benchmark, "task_list", side_effect=lambda g:
                                       [r for r in self.new if r["behavior"] == g]))
        data = benchmark.ROOT / "data"
        data.mkdir(parents=True)
        torch.save(dict(ids=[row["id"] for row in self.old], tasks=self.old,
                        texts=[r["capability_description"] for r in self.old]), data / "fit.pt")
        # Report order deliberately differs from the task and cache order.
        self.vectors = torch.eye(4, 384)
        benchmark.HYBRID.mkdir(parents=True)
        cache_path = benchmark.HYBRID / "text.pt"
        torch.save({"Lift red.": self.vectors[1], "Lift blue.": self.vectors[0]}, cache_path)
        benchmark.CACHE.parent.mkdir(parents=True)
        torch.save({"Can sort.": self.vectors[3], "Can push.": self.vectors[2]}, benchmark.CACHE)
        trials = []
        for name, seed, success in [("red", 171, True), ("blue", 41, False),
                                    ("red", 39, True), ("blue", 29, False)]:
            result = dict(success=success, reward=.5 if success else -.5, frames=150, clipped=0)
            trials.append(dict(id=name, seed=seed, methods=dict(hybrid=result)))
        meta = {row["id"]: dict(description=row["capability_description"], group=row["group"])
                for row in reversed(self.old)}
        self.report = dict(split="fit", starts=2, frames=150, trials=trials, per_task=meta,
                           embeddings_sha256=benchmark.digest(cache_path),
                           checkpoints=dict(hybrid=dict(sha256="fixture")))
        self.original_path = benchmark.HYBRID / "fit.json"
        self.original_path.write_text(json.dumps(self.report))
        self.load = self.enterContext(patch.object(benchmark, "_load_generator"))
        self.generate = self.load.return_value.generate
        self.generate.return_value = self.policies([1, 1, 2, 2])

    @staticmethod
    def policies(lengths):
        return [torch.full((n, 25_576), float(i)) for i, n in enumerate(lengths)]

    def test_cli_scores_exact_original_starts_and_two_new_starts_per_skill(self):
        calls = []

        def evaluate(task, seed, weights):
            calls.append((task["id"], seed, len(weights), int(weights[0, 0])))
            ok = seed in (41, 39, 350_001_000)
            return dict(success=ok, reward=.9 if ok else -.7, clipped=3 if seed == 41 else 0)

        with patch.object(benchmark, "evaluate", side_effect=evaluate):
            result = benchmark.main(["--checkpoint", str(self.checkpoint), "--output", str(self.output),
                                     "--workers", "1"])
        self.generate.assert_called_once()
        args, kwargs = self.generate.call_args
        self.assertEqual((len(args), kwargs), (1, {}))
        torch.testing.assert_close(args[0], self.vectors)
        self.assertEqual(calls, [
            ("blue", 41, 1, 0), ("blue", 29, 1, 0), ("red", 171, 1, 1), ("red", 39, 1, 1),
            ("push", 350_000_000, 2, 2), ("push", 350_000_001, 2, 2),
            ("sort", 350_001_000, 2, 3), ("sort", 350_001_001, 2, 3),
        ])
        self.assertEqual(json.loads((self.output / "summary.json").read_text()), result)
        fit = result["splits"]["fit"]
        self.assertEqual((fit["successes"], fit["clipped"], fit["trials_with_clipping"]), (2, 3, 1))
        paired = fit["comparison"]
        self.assertEqual((paired["gained"], paired["lost"], paired["success_delta"]), (1, 1, 0))
        self.assertEqual(result["splits"]["new"]["length_accuracy"], .5)
        self.assertEqual(result["groups"]["new"]["sort"]["successes"], 1)
        self.assertEqual(result["all_fitted"]["tasks"], 4)
        rows = json.loads((self.output / "fit.json").read_text())["tasks"]
        self.assertEqual(rows[0]["description"], "Lift blue.")
        pair = rows[0]["trials"][0]["methods"]
        self.assertFalse(pair["hybrid"]["success"])
        self.assertTrue(pair["expanded"]["success"])

    def test_worker_processes_pass_incorrect_lengths_to_real_preflight_unchanged(self):
        # Every generated length is wrong. evaluate() rejects these before physics.
        self.generate.return_value = self.policies([2, 2, 2, 1])
        result = benchmark.run(self.checkpoint, self.output, workers=2)
        self.assertEqual(result["all_fitted"]["length_correct"], 0)
        self.assertEqual(result["all_fitted"]["mean_reward"], -1.)
        self.assertEqual(result["splits"]["fit"]["comparison"]["lost"], 2)
        self.assertEqual(result["all_fitted"]["trials"], 8)

    def test_rejects_drifted_prompts_and_repeated_starts_before_generation(self):
        self.report["per_task"]["blue"]["description"] = "New text!"
        self.original_path.write_text(json.dumps(self.report))
        with self.assertRaisesRegex(ValueError, "prompt"):
            benchmark.run(self.checkpoint, self.output)
        self.report["per_task"]["blue"]["description"] = "Lift blue."
        self.report["trials"][-1]["seed"] = 41
        self.original_path.write_text(json.dumps(self.report))
        with self.assertRaisesRegex(ValueError, "trial"):
            benchmark.run(self.checkpoint, self.output)
        self.load.assert_not_called()

    def test_incomplete_weights_never_score_or_replace_a_report(self):
        self.generate.return_value[-1] = torch.zeros(1, 24_800)
        with self.assertRaisesRegex(ValueError, "segments"):
            benchmark.run(self.checkpoint, self.output)
        self.assertFalse(self.output.exists())
        self.output.mkdir()
        with self.assertRaises(FileExistsError):
            benchmark.run(self.checkpoint, self.output)


if __name__ == "__main__":
    unittest.main()
