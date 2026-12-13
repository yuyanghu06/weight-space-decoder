"""Small offline fixtures, without real checkpoints or physics."""

from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from weight_space_decoder import expanded_eval, retry_validation as validation
from weight_space_decoder.generated_movement import flat_size


class RetryValidationTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(redirect_stdout(StringIO()))
        root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(validation, "ROOT", root))
        self.enterContext(patch.object(validation, "SOURCES", (("original.pt", 1), ("demos.pt", 2))))
        self.checkpoint = root / "generator.pt"
        self.checkpoint.write_bytes(b"fixture")
        self.output = root / "results" / "report.json"
        self.original = dict(tasks=[dict(id="red", group="place")], seeds=torch.arange(10)[None])
        self.new = dict(tasks=[dict(id="a", behavior="sort"), dict(id="b", behavior="sort")],
                        ids=["a", "b"], seeds=torch.arange(10, 30).view(2, 10))
        torch.save(self.original, root / "original.pt")
        torch.save(self.new, root / "demos.pt")
        self.vectors = torch.eye(6, 384)
        self.prompts = dict(ids=["red", "a", "b"], vectors=self.vectors[:3],
                            validation_vectors=self.vectors[3:])
        torch.save(self.prompts, root / "prompts.pt")
        self.load = self.enterContext(patch.object(expanded_eval, "_load_generator"))
        self.generate = self.load.return_value.generate
        self.generate.return_value = [torch.full((n, flat_size(True)), float(i))
                                      for i, n in enumerate((1, 2, 2, 1, 1, 2))]

    def test_same_start_for_wordings_and_reuse_on_second_start(self):
        calls = []

        def evaluate(task, seed, weights):
            i = int(weights[0, 0])
            calls.append((task["id"], seed, i))
            return dict(success=i != 4, reward=-1. if i == 4 else .75, clipped=2 if i == 3 else 0)

        with patch.object(expanded_eval, "evaluate", side_effect=evaluate):
            validation.main(["--checkpoint", str(self.checkpoint), "--output", str(self.output),
                             "--workers", "1"])
        self.load.assert_called_once_with(self.checkpoint)
        self.generate.assert_called_once()
        torch.testing.assert_close(self.generate.call_args.args[0], self.vectors)
        self.assertEqual(calls, [("red", 8, 0), ("red", 9, 0), ("red", 8, 3),
                                 ("a", 18, 1), ("a", 19, 1), ("a", 18, 4),
                                 ("b", 28, 2), ("b", 29, 2), ("b", 28, 5)])
        report = json.loads(self.output.read_text())
        self.assertEqual(len(report["rollouts"]), 9)
        self.assertEqual(report["summary"]["successes"], 8)
        self.assertEqual(report["canonical"]["successes"], 6)
        self.assertEqual(report["alternate"]["successes"], 2)
        self.assertEqual(report["groups"]["place"]["clipped"], 2)
        self.assertEqual(report["groups"]["place"]["trials_with_clipping"], 1)
        sort = report["groups"]["sort"]
        self.assertEqual(sort["length_correct"], 3)
        self.assertEqual(sort["length_accuracy"], .75)
        self.assertEqual(sort["alternate"]["successes"], 1)
        self.assertEqual(sort["canonical"]["trials"], 4)

    def test_wrong_lengths_pass_unchanged_to_the_real_scorer(self):
        # All wrong lengths fail before any simulator starts.
        self.generate.return_value = [torch.zeros(n, flat_size(True)) for n in (2, 1, 1) * 2]
        report = validation.run(self.checkpoint, self.output, workers=1)
        self.assertEqual(report["summary"]["length_correct"], 0)
        self.assertEqual(report["summary"]["mean_reward"], -1.)
        self.assertTrue(all(r["length_mismatch"] for r in report["rollouts"]))

    def test_bad_prompt_order_or_vectors_fail_before_loading_weights(self):
        self.prompts["ids"].reverse()
        torch.save(self.prompts, validation.ROOT / "prompts.pt")
        with self.assertRaisesRegex(ValueError, "prompt IDs"):
            validation.run(self.checkpoint, self.output)
        self.prompts["ids"].reverse()
        self.prompts["validation_vectors"][0, 0] = float("nan")
        torch.save(self.prompts, validation.ROOT / "prompts.pt")
        with self.assertRaisesRegex(ValueError, "finite"):
            validation.run(self.checkpoint, self.output)
        self.load.assert_not_called()

    def test_rejects_training_start_reused_for_validation(self):
        self.new["seeds"][0, 9] = self.new["seeds"][0, 1]
        torch.save(self.new, validation.ROOT / "demos.pt")
        with self.assertRaisesRegex(ValueError, "validation starts"):
            validation.run(self.checkpoint, self.output)
        self.load.assert_not_called()


if __name__ == "__main__":
    unittest.main()
