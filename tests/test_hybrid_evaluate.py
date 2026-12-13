"""Exercise only temporary fixture splits, without loading a real generator or simulator."""

from contextlib import chdir, redirect_stdout
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from weight_space_decoder import hybrid_evaluate as evaluator


class HybridEvaluationTests(unittest.TestCase):
    def setUp(self):
        root = self.enterContext(TemporaryDirectory())
        self.enterContext(chdir(root))
        self.checkpoint = Path("hybrid.pt")
        self.checkpoint.write_bytes(b"fixture checkpoint")
        self.output = Path("report/summary.json")
        self.tasks = [dict(id=f"task{i}", group=f"group{i}", capability_description=f"Lift item {i}.",
                           command=f"Different command {i}", pan=i / 10.) for i in range(4)]
        self.texts = [t["capability_description"] for t in self.tasks]
        self.data = evaluator.ROOT / "data"
        self.data.mkdir(parents=True)
        table = dict(ids=[t["id"] for t in self.tasks], tasks=self.tasks, texts=self.texts)
        for split in ("fit", "tune", "diagnostic"):
            torch.save(table, self.data / f"{split}.pt")
        self.vectors = torch.eye(4, 384)
        evaluator.EMBEDDINGS.parent.mkdir(parents=True)
        torch.save(dict(zip(self.texts[::-1], self.vectors.flip(0))), evaluator.EMBEDDINGS)
        self.load = self.enterContext(patch.object(evaluator, "load_generator"))
        self.model = self.load.return_value.eval.return_value
        self.model.side_effect = lambda x: torch.arange(len(x), dtype=torch.float32)[:, None].expand(-1, 25_576)
        self.simulator = self.enterContext(patch.object(evaluator, "evaluate_group"))

    @staticmethod
    def outcome(success):
        return dict(success=success, reward=.8 if success else -.4, clipped=0,
                    both_jaws_contact=True, grasped_lift_3cm=success, final_distance_m=.01)

    def test_cli_matches_diagnostic_starts_and_rotates_only_generated_policies(self):
        weights = torch.arange(4, dtype=torch.float32)[:, None].expand(-1, 25_576)

        def replay(task, seed, batch, *, frames):
            i = self.tasks.index(task)
            self.assertEqual(frames, 450)
            torch.testing.assert_close(batch, weights[[i, (i + 2) % 4]])
            return [self.outcome(seed < 152_000_004), self.outcome(False)]

        self.simulator.side_effect = replay
        with redirect_stdout(StringIO()):
            evaluator.main(["--checkpoint", str(self.checkpoint), "--split", "diagnostic",
                            "--starts", "2", "--frames", "450", "--mismatched", "--output", str(self.output)])
        self.load.assert_called_once_with(self.checkpoint)
        self.model.assert_called_once()
        torch.testing.assert_close(self.model.call_args.args[0], self.vectors)
        self.assertEqual(self.simulator.call_count, 8)
        report = json.loads(self.output.read_text())
        self.assertEqual(report["checkpoints"]["hybrid"]["sha256"], sha256(self.checkpoint.read_bytes()).hexdigest())
        self.assertEqual(report["embeddings_sha256"], sha256(evaluator.EMBEDDINGS.read_bytes()).hexdigest())
        self.assertEqual(report["rotation"], 2)
        self.assertEqual(report["starts"], 2)
        self.assertEqual([r["seed"] for r in report["trials"]],
                         [152_000_000 + i + 4 * j for i in range(4) for j in range(2)])
        summary = report["summary"]
        self.assertEqual(summary["hybrid"]["trials"], 8)
        self.assertEqual(summary["hybrid"]["successes"], 4)
        self.assertEqual(summary["hybrid"]["lifts"], 4)
        self.assertAlmostEqual(summary["hybrid"]["mean_reward"], .2)
        self.assertEqual(summary["hybrid_mismatched"]["successes"], 0)
        first = report["per_task"]["task0"]
        self.assertEqual(first["description"], self.texts[0])
        self.assertEqual(first["mismatched_id"], "task2")
        self.assertEqual(first["mismatched_description"], self.texts[2])
        self.assertEqual(first["summary"]["hybrid"]["successes"], 1)

    def test_test_split_filters_manifest_and_keeps_native_task_order_without_control(self):
        rows = [dict(t, split=s) for t, s in zip(self.tasks, ("train", "test", "val", "test"))]
        evaluator.CAPABILITIES.parent.mkdir(parents=True)
        evaluator.CAPABILITIES.write_text("\n".join(map(json.dumps, rows)))
        self.simulator.return_value = [self.outcome(True)]
        report = evaluator.run("test", self.checkpoint, self.output, starts=2)
        torch.testing.assert_close(self.model.call_args.args[0], self.vectors[1::2])
        self.assertEqual(list(report["summary"]), ["hybrid"])
        self.assertEqual(report["rotation"], 0)
        self.assertEqual([r["seed"] for r in report["trials"]],
                         [154_000_000, 154_000_002, 154_000_001, 154_000_003])
        for attempt, call in enumerate(self.simulator.call_args_list):
            self.assertEqual(call.args[0], rows[1 if attempt < 2 else 3])
            self.assertEqual(call.args[2].shape, (1, 25_576))
            self.assertEqual(call.kwargs["frames"], 450)

    def test_fit_and_tune_use_their_own_seeds_and_check_task_alignment(self):
        self.simulator.return_value = [self.outcome(True)]
        for split, base in (("fit", 150_000_000), ("tune", 151_000_000)):
            result = evaluator.run(split, self.checkpoint, Path(f"{split}.json"), starts=1)
            self.assertEqual([r["seed"] for r in result["trials"]], list(range(base, base + 4)))
            path = self.data / f"{split}.pt"
            table = torch.load(path, weights_only=True)
            table["texts"].reverse()
            torch.save(table, path)
            with self.assertRaisesRegex(ValueError, "Mismatched"):
                evaluator.run(split, self.checkpoint, self.output)

    def test_invalid_embeddings_or_weights_never_start_the_simulator(self):
        self.model.side_effect = None
        self.model.return_value = torch.ones(4, 24_800)
        with self.assertRaisesRegex(ValueError, "policy"):
            evaluator.run("tune", self.checkpoint, self.output)
        torch.save({t: torch.zeros(768) for t in self.texts}, evaluator.EMBEDDINGS)
        with self.assertRaisesRegex(ValueError, "384"):
            evaluator.run("tune", self.checkpoint, self.output)
        self.simulator.assert_not_called()
        self.assertFalse(self.output.exists())

    def test_rejects_self_comparisons_and_preserves_existing_reports(self):
        path = self.data / "tune.pt"
        table = torch.load(path, weights_only=True)
        table["tasks"][2]["capability_description"] = table["texts"][2] = self.texts[0]
        torch.save(table, path)
        with self.assertRaisesRegex(ValueError, "mismatched prompt"):
            evaluator.run("tune", self.checkpoint, self.output, mismatched=True)
        self.output.parent.mkdir()
        self.output.write_text("Earlier result")
        with self.assertRaises(FileExistsError):
            evaluator.run("fit", self.checkpoint, self.output)
        self.assertEqual(self.output.read_text(), "Earlier result")
        self.simulator.assert_not_called()
