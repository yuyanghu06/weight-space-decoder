"""Offline prompt and scoring fixtures. All model calls and physics use stand-ins."""

from contextlib import chdir, redirect_stdout
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import torch

from weight_space_decoder import expanded_eval, paraphrase_eval as benchmark, retry_eval


class ParaphraseEvalTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(redirect_stdout(StringIO()))
        self.enterContext(chdir(self.enterContext(TemporaryDirectory())))
        self.output, self.checkpoint = Path("scores"), Path("new.pt")
        self.checkpoint.write_bytes(b"after")
        benchmark.BASELINE.parent.mkdir(parents=True)
        benchmark.BASELINE.write_bytes(b"camera")
        benchmark.LANGUAGE.mkdir()
        old = dict(id="a", group="grasp", capability_description="Lift a.")
        new = dict(id="b", behavior="sort", capability_description="Sort b.")
        kept = dict(id="c", behavior="push", capability_description="Push c.")
        cohorts = dict(failed=[("fit", old, (1,), 2), ("new", new, (2,), 0)],
                       retained=[("new", kept, (3,), 1)])
        self.vectors = torch.eye(7, 384)
        self.enterContext(patch.object(retry_eval, "_inputs", side_effect=lambda: (
            cohorts, self.vectors[4:], dict(checkpoints=dict(before=dict(path="original")), embeddings_sha256={})
        )))
        self.bundle = dict(ids=["a", "b"], kinds=["opening", "rewrite"],
                           texts=[["Lift a, please.", "A can’t stay down!"], ["Sort b, please.", "Organize b."]],
                           vectors=self.vectors[:4].reshape(2, 2, 384))
        self.before, self.after = Mock(), Mock()
        self.load_before = self.enterContext(patch.object(expanded_eval, "_load_generator", return_value=self.before))
        self.load_after = self.enterContext(patch.object(benchmark, "_load_generator", return_value=self.after))
        self.before.generate.side_effect = lambda vectors: [
            torch.full((1, 25576), float(index)) for index in vectors.argmax(1)]
        self.after.generate_texts.side_effect = lambda prompts, include_descriptions: [
            (torch.full((1, 25576), float(i + 10)), prompt) for i, prompt in enumerate(prompts)]
        self.seen = []

        def score(task, seed, before, after):
            self.seen.append((task["id"], seed, before[0, 0].item(), after[0, 0].item()))
            win = task["id"] == "a"
            return (dict(success=not win, reward=-1 if win else 1, clipped=0),
                    dict(success=win, reward=1 if win else -1, clipped=2 if win else 0))

        self.enterContext(patch.object(retry_eval, "evaluate_pair", side_effect=score))

    def _tune_files(self):
        torch.save(self.bundle, benchmark.LANGUAGE / "tune.pt")
        for task_id, filename, start in (("a", "original.pt", 10), ("b", "demos.pt", 80)):
            torch.save(dict(ids=[task_id], seeds=torch.arange(start, start + 10).reshape(1, 10)),
                       benchmark.RETRY / filename)

    def _check_models(self, indices, prompts):
        self.load_before.assert_called_once_with(benchmark.BASELINE)
        self.load_after.assert_called_once_with(self.checkpoint)
        self.before.generate.assert_called_once()
        args, kwargs = self.before.generate.call_args
        self.assertEqual(len(args), 1)
        self.assertFalse(kwargs)
        self.assertTrue(torch.equal(args[0], self.vectors[indices]))
        self.after.generate_texts.assert_called_once_with(prompts, include_descriptions=True)

    def test_tune_uses_saved_validation_seeds_without_opening_blind_file(self):
        self._tune_files()
        result = benchmark.main(["--checkpoint", str(self.checkpoint), "--output", str(self.output),
                                 "--split", "tune", "--workers", "1"])
        self._check_models([0, 2, 1, 3], ["Lift a, please.", "Sort b, please.", "A can’t stay down!", "Organize b."])
        self.assertEqual(self.seen, [("a", 18, 0, 10), ("b", 88, 2, 11), ("a", 18, 1, 12), ("b", 88, 3, 13)])
        self.assertEqual({p.name for p in self.output.iterdir()}, {"summary.json", "opening.json", "rewrite.json"})
        self.assertEqual(json.loads((self.output / "summary.json").read_text()), result)
        self.assertEqual(result["checkpoints"]["before"]["sha256"], sha256(b"camera").hexdigest())
        self.assertEqual(result["checkpoints"]["after"]["sha256"], sha256(b"after").hexdigest())
        self.assertEqual(result["opening"]["groups"]["grasp"]["gained"], 1)
        self.assertEqual(result["opening"]["groups"]["sort"]["lost"], 1)
        self.assertEqual(result["opening"]["after"]["clipped"], 2)
        detail = json.loads((self.output / "rewrite.json").read_text())
        self.assertEqual(detail["summary"], result["rewrite"])
        row = detail["tasks"][0]
        self.assertEqual(row["description"], "Lift a.")
        self.assertEqual(row["input_prompt"], "A can’t stay down!")
        self.assertEqual(row["input_sha256"], sha256(row["input_prompt"].encode()).hexdigest())
        self.assertEqual(row["before_embedding_sha256"], sha256(self.vectors[1].numpy()).hexdigest())

    def test_blind_fixture_and_canonical_controls_share_fresh_starts(self):
        torch.save(self.bundle, benchmark.LANGUAGE / "test.pt")
        result = benchmark.run(self.checkpoint, self.output, "test", workers=1)
        self._check_models([0, 2, 1, 3, 6, 4, 5],
                           ["Lift a, please.", "Sort b, please.", "A can’t stay down!", "Organize b.",
                            "Lift a.", "Sort b.", "Push c."])
        self.assertEqual([(task, seed) for task, seed, _, _ in self.seen],
                         [("a", 550_000_000), ("b", 550_001_000)] * 3 + [("c", 560_000_000)])
        self.assertEqual(result["canonical"]["trials"], 2)
        self.assertEqual(result["canonical"]["after"]["successes"], 1)
        self.assertEqual(result["retained"]["trials"], 1)
        self.assertEqual(result["retained"]["lost"], 1)
        row = json.loads((self.output / "retained.json").read_text())["tasks"][0]
        self.assertEqual(row["input_prompt"], "Push c.")
        self.assertEqual(row["generated_description"], "Push c.")
        self.assertTrue(row["exact_description"])

    def test_rejects_mismatched_ids_vectors_or_seed_order_before_generation(self):
        self._tune_files()
        for override in (dict(ids=["b", "a"]), dict(vectors=torch.zeros(2, 384)), dict(kinds=["rewrite"] * 2)):
            torch.save({**self.bundle, **override}, benchmark.LANGUAGE / "tune.pt")
            with self.assertRaises(ValueError):
                benchmark.run(self.checkpoint, self.output, "tune", workers=1)
        self._tune_files()
        torch.save(dict(ids=["a"], seeds=torch.arange(10).reshape(1, 10)), benchmark.RETRY / "demos.pt")
        with self.assertRaisesRegex(ValueError, "tuning starts"):
            benchmark.run(self.checkpoint, self.output, "tune", workers=1)
        self.assertFalse(self.output.exists())
        self.load_before.assert_not_called()
        self.load_after.assert_not_called()

    def test_new_generator_receives_batches_of_32_plain_strings(self):
        prompts = [f"Task {i}" for i in range(33)]
        policies = benchmark._generate_texts(self.checkpoint, prompts)
        self.assertEqual(len(policies), 33)
        self.assertEqual([c.args[0] for c in self.after.generate_texts.call_args_list],
                         [prompts[:32], prompts[32:]])
        self.assertFalse(self.seen)
