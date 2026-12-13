"""Exercise prompt preparation with tiny caches and a deterministic offline encoder."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from weight_space_decoder import language_data as data


class LanguageDataTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.retry = self.root / "retry592"
        self.retry.mkdir()
        self.enterContext(patch.object(data, "SOURCES", (("original.pt", 1), ("demos.pt", 1))))
        self.ids = ["red", "blue"]
        self.bodies = ["lift a red block.", "push the blue disk."]
        self.texts = [data.PREFIX + body for body in self.bodies]
        self.rewrites = {name: [f"New {name} wording {i}" for i in range(12)] for name in self.ids}
        self.enterContext(patch.object(data, "_variants", side_effect=lambda task: self.rewrites[task["id"]]))
        for i, (filename, _) in enumerate(data.SOURCES):
            task = dict(id=self.ids[i], capability_description=self.texts[i])
            torch.save(dict(ids=[task["id"]], tasks=[task]), self.retry / filename)
        self.previous = ["Please make a model that can " + body for body in self.bodies]
        self.cache = dict(ids=self.ids, texts=self.texts, validation_texts=self.previous,
                          vectors=torch.eye(2, data.WIDTH))
        torch.save(self.cache, self.retry / "prompts.pt")
        for filename, text in (("hybrid/text.pt", "Old red request"), ("expanded592/prompts.pt", "Old blue request")):
            path = self.root / filename
            path.parent.mkdir()
            torch.save({text: torch.zeros(data.WIDTH), self.texts[1]: torch.zeros(data.WIDTH)}, path)

        def embed(texts):
            return torch.arange(len(texts), dtype=torch.float32)[:, None].repeat(1, data.WIDTH)

        self.encode = self.enterContext(patch.object(data, "embed_prompts", side_effect=embed))

    def test_separate_splits_and_exact_canonical_cache(self):
        self.assertEqual(data.prepare(self.root), {"train": 32, "tune": 4, "test": 4})
        output = self.root / "language263"
        all_texts = []
        for index, (split, columns) in enumerate((("train", 16), ("tune", 2), ("test", 2))):
            result = torch.load(output / f"{split}.pt", weights_only=True)
            self.assertEqual(set(result), {"ids", "texts", "vectors", "kinds"})
            self.assertEqual(result["ids"], self.ids)
            self.assertEqual(result["vectors"].shape, (2, columns, data.WIDTH))
            self.assertEqual(result["vectors"].dtype, torch.float32)
            self.assertEqual(result["vectors"].untyped_storage().nbytes(), result["vectors"].nbytes)
            for i, row in enumerate(result["texts"]):
                all_texts.extend(row)
                if split == "train":
                    self.assertEqual(result["kinds"], ["canonical"] + ["rewrite"] * 10 + ["opening"] * 5)
                    self.assertEqual(row[0], self.texts[i])
                    self.assertEqual(row[1:11], self.rewrites[self.ids[i]][:10])
                    self.assertTrue(all(s.endswith(self.bodies[i]) for s in row[11:]))
                    self.assertTrue(torch.equal(result["vectors"][:, 0], self.cache["vectors"]))
                else:
                    self.assertEqual(result["kinds"], ["opening", "rewrite"])
                    self.assertTrue(row[0].endswith(self.bodies[i]))
                    self.assertEqual(row[1], self.rewrites[self.ids[i]][9 + index])
            start = 1 if split == "train" else 0
            encoded = self.encode.call_args_list[index].args[0]
            self.assertEqual(encoded, [s for row in result["texts"] for s in row[start:]])
            self.assertEqual(result["vectors"][:, start:, 0].flatten().tolist(), list(range(len(encoded))))
        self.assertEqual(len(set(all_texts)), 40)
        with self.assertRaises(FileExistsError):
            data.prepare(self.root)

    def test_rejects_punctuation_and_case_only_changes_across_splits_and_tasks(self):
        self.rewrites["blue"][11] = "NEW red WORDING-1!!"
        with self.assertRaisesRegex(ValueError, "duplicate"):
            data.prepare(self.root)
        self.encode.assert_not_called()

    def test_rejects_previous_caches_and_previous_eval_opening(self):
        for earlier in ("OLD red request.", "Old blue-request", self.previous[1],
                        "I’d like a robot that can lift a red block!", "I want my robot to push the blue disk."):
            with self.subTest(earlier=earlier):
                self.rewrites["red"][10] = earlier
                with self.assertRaisesRegex(ValueError, "Earlier prompt"):
                    data.prepare(self.root)
        self.encode.assert_not_called()

    def test_rejects_mismatched_retry_order(self):
        self.cache["ids"].reverse()
        torch.save(self.cache, self.retry / "prompts.pt")
        with self.assertRaisesRegex(ValueError, "in order"):
            data.prepare(self.root)
        self.encode.assert_not_called()


if __name__ == "__main__":
    unittest.main()
