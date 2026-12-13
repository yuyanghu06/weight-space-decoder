"""Check the wording split independently of text embeddings and model outputs."""

import re
import unittest

from weight_space_decoder.general_layouts import GROUPS
from weight_space_decoder.general_prompts import prompts


class GeneralPromptTests(unittest.TestCase):
    def test_every_group_has_distinct_requests_and_separate_held_out_wording(self):
        seen = set()
        for group in (*GROUPS, "sort_boxes"):
            previous_endings = set()
            for split, minimum in (("train", 24), ("tune", 3), ("test", 5)):
                with self.subTest(group=group, split=split):
                    texts = prompts(group, split)
                    self.assertIsInstance(texts, list)
                    self.assertGreaterEqual(len(texts), minimum)
                    endings = set()
                    for text in texts:
                        self.assertEqual(text, " ".join(text.split()))
                        # Reject scene identifiers, placeholders and hidden characters.
                        self.assertRegex(text, r"^[A-Za-z][A-Za-z23 ,.?'!-]*$")
                        words = tuple(re.findall(r"[a-z0-9]+", text.lower()))
                        self.assertNotIn(words, seen)
                        seen.add(words)
                        if len(words) >= 6:
                            endings.add(words[-6:])
                    # A different introduction to the same instruction is still familiar.
                    self.assertFalse(endings & previous_endings)
                    previous_endings.update(endings)

    def test_fixed_comparison_requests_come_first_and_survive_shuffling(self):
        for group, prompt in (
            ("ball", "push the ball to the target"),
            ("sort", "sort two cubes onto matching pads"),
            ("sort_three", "sort three cubes onto matching pads"),
            ("sort_boxes", "sort multiple items into boxes by color"),
        ):
            with self.subTest(group=group):
                words = prompts(group, "train")
                self.assertEqual(words.pop(0), prompt)
                self.assertEqual(prompts(group, "train")[0], prompt)
        boxes = prompts("sort_boxes", "train")
        self.assertIn("sort multipleitems into boxes by color", boxes)
        self.assertIn("sort blocks into boxes by color", boxes)

    def test_pad_requests_distinguish_the_number_of_pieces(self):
        for split in ("train", "tune", "test"):
            for text in prompts("sort", split):
                self.assertRegex(text, r"\b(two|2|both|pair)\b")
                self.assertNotRegex(text, r"\b(three|3)\b")
            for text in prompts("sort_three", split):
                self.assertRegex(text, r"\b(three|3)\b")
                self.assertNotRegex(text, r"\b(two|2)\b")
