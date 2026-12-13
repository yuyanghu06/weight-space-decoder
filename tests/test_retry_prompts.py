"""Check retry prompt alignment using local fixtures and no model downloads."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from weight_space_decoder import retry_prompts as prompts


class RetryPromptTests(unittest.TestCase):
    def test_prefix_is_case_insensitive_and_the_task_is_unchanged(self):
        rest = "turn the red dial 30 degrees clockwise. Leave it at the gold mark."
        self.assertEqual(prompts.validation_text("a model that can " + rest),
                         "Please make a model that can " + rest)
        with self.assertRaises(ValueError):
            prompts.validation_text("Turn the dial.")

    def test_fit_then_new_failures_only_in_report_order(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            fit, new, output = root / "fit.pt", root / "new.pt", root / "prompts.pt"
            catalogs = {}
            expected = []
            for split, file, count in (("fit", fit, 8), ("new", new, 255)):
                rows, tasks, vectors = [], [], {}
                for i in range(count + 1):
                    name = f"{split}-{i}"
                    text = f"A model that can move {i} {split} objects."
                    tasks.append(dict(id=name, command="Unused", group="push", behavior="push",
                                      capability_description=text))
                    vectors[text] = torch.full((384,), float(i))
                    # The first task passed. New tasks can fail on the second start alone.
                    results = [i == 0] if split == "fit" else [True, i == 0]
                    trials = [dict(id=name, methods=dict(expanded=dict(success=s))) for s in results]
                    rows.append(dict(id=name, group="push", description=text, trials=trials))
                catalogs[split] = tasks
                rows.reverse()
                expected.extend(rows[:-1])
                (root / f"{split}.json").write_text(json.dumps(dict(split=split, tasks=rows)))
                torch.save(vectors, file)
            hashes = dict(hybrid=prompts.digest(fit), expanded=prompts.digest(new))
            (root / "summary.json").write_text(json.dumps(dict(embeddings_sha256=hashes)))
            alternate = torch.eye(263, 384)
            with (
                patch.multiple(prompts, BENCHMARK=root, EMBEDDINGS=fit, CACHE=new, OUTPUT=output),
                patch.object(prompts.retry_original, "_settings", return_value=(catalogs["fit"], None)),
                patch.object(prompts.retry_demos, "BEHAVIORS", ("push",)),
                patch.object(prompts.retry_demos, "task_list", return_value=catalogs["new"]),
                patch.object(prompts, "embed_prompts", return_value=alternate) as encode,
            ):
                self.assertEqual(prompts.prepare(), 263)
            data = torch.load(output, weights_only=True)

        self.assertEqual(data["ids"], [row["id"] for row in expected])
        self.assertEqual(data["texts"], [row["description"] for row in expected])
        validation = [prompts.validation_text(text) for text in data["texts"]]
        encode.assert_called_once_with(validation)
        self.assertEqual(data["validation_texts"], validation)
        first = torch.tensor([float(row["id"].split("-")[1]) for row in expected])
        torch.testing.assert_close(data["vectors"], first[:, None].expand(-1, 384))
        torch.testing.assert_close(data["validation_vectors"], alternate)
