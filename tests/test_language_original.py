"""Check the original retry prompts without loading a model or training data."""

import unittest

from weight_space_decoder.language_original import variants
from weight_space_decoder.movement_phrasing import variations as earlier_wordings


PLACEMENTS = (
    ("yellow banana", "checkered", "on", "purple plate", "left"),
    ("yellow banana", "checkered", "on", "white plate", "left"),
    ("orange cube", "plain", "in", "blue bowl", "right"),
    ("purple cube", "plain", "in", "red bowl", "right"),
    ("orange cube", "checkered", "in", "green bowl", "right"),
    ("green cube", "checkered", "in", "red bowl", "left"),
)
HOLDS = (("red stick", "plain"), ("orange stick", "checkered"))


class OriginalLanguageTests(unittest.TestCase):
    def check_prompts(self, item, surface, goal):
        text = f"A model that can pick up {item}s on a {surface} table and {goal}."
        prompts = variants({"capability_description": text})
        self.assertEqual(len(set(prompts)), 12)
        self.assertTrue(set(prompts).isdisjoint([text, *earlier_wordings(text)]))
        self.assertEqual(prompts, variants(dict(capability_description=text, id="unrelated",
                                               command="Start at 1.25 radians.", pan=2.5)))
        for prompt in prompts:
            self.assertIn(item, prompt)
            self.assertIn(f"{surface} table", prompt)
            self.assertNotRegex(prompt, r"\d|angle|joint|radian|synth-|a orange")
        self.assertTrue(prompts[10].startswith("Once "))
        self.assertTrue(prompts[11].startswith("Imagine "))
        self.assertFalse(any(p.startswith(("Once ", "Imagine ")) for p in prompts[:10]))
        return prompts

    def test_all_eight_capabilities_are_distinct_at_each_index_and_across_splits(self):
        groups = []
        for item, table, prep, destination, side in PLACEMENTS:
            prompts = self.check_prompts(item, table, f"put them {prep} a {destination} on the {side}")
            for prompt in prompts:
                self.assertIn(destination, prompt)
                self.assertIn(side, prompt)
                self.assertNotIn("right" if side == "left" else "left", prompt)
                self.assertRegex(prompt, rf"\b{prep}(?:to)? (?:the |it)")
            groups.append(prompts)
        for item, table in HOLDS:
            prompts = self.check_prompts(item, table, "hold them above their starting spot")
            for prompt in prompts:
                self.assertNotRegex(prompt, r"left|right|plate|bowl")
                self.assertRegex(prompt, r"above|over|where it started|straight up|without moving it sideways")
                self.assertRegex(prompt, r"hold|keep|suspended")
            groups.append(prompts)
        for batch in zip(*groups, strict=True):
            self.assertEqual(len(set(batch)), 8)
        self.assertEqual(len({p for group in groups for p in group}), 96)

    def test_reject_command_or_extra_hints(self):
        for text in ("Lift the red stick.",
                     "A model that can pick up red sticks on a plain table and hold them "
                     "above their starting spot. Start at 0.14 radians."):
            with self.assertRaises(ValueError):
                variants({"capability_description": text})
