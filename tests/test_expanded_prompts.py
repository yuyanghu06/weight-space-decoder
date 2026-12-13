"""Check the expanded text cache without downloading or running an encoder."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from weight_space_decoder import expanded_prompts as prompts


class ExpandedPromptTests(unittest.TestCase):
    def test_rewording_keeps_secondary_sentences_and_constraints(self):
        skill = "sort red and blue cubes. Start with red on the left."
        original = f"A model that can {skill}"
        self.assertEqual(prompts.variations(original), [
            original,
            "sort red and blue cubes. Start with red on the left",
            f"Build a robot that can {skill}",
            f"I need a model to {skill}",
        ])

    def test_reject_command_or_empty_description(self):
        for text in ("Pull the red cube.", "A model that can "):
            with self.subTest(text=text), self.assertRaises(ValueError):
                prompts.variations(text)

    def test_all_skills_in_order_with_no_command_or_identifier_input(self):
        tasks = [task for behavior in prompts.BEHAVIORS for task in prompts.task_list(behavior)]
        originals = [task["capability_description"] for task in tasks]
        expected = [text for original in originals for text in prompts.variations(original)]
        self.assertEqual(len(originals), 448)
        self.assertEqual(len(set(expected)), 1792)
        self.assertTrue(set(expected).isdisjoint(t["command"] for t in tasks))
        self.assertTrue(set(expected).isdisjoint(t["id"] for t in tasks))
        vectors = torch.arange(len(expected), dtype=torch.float32)[:, None].expand(-1, 384)
        with TemporaryDirectory() as directory:
            output = Path(directory) / "expanded592/prompts.pt"
            with patch.object(prompts, "embed_prompts", return_value=vectors) as encode:
                self.assertEqual(prompts.prepare(output), len(expected))
            encode.assert_called_once_with(expected)
            cache = torch.load(output, weights_only=True)
        self.assertEqual(list(cache)[::4], originals)
        self.assertEqual(list(cache), expected)
        torch.testing.assert_close(torch.stack(list(cache.values())), vectors)
