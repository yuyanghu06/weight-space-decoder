"""Check sorting paraphrases against the physical task layout and retry data."""

from pathlib import Path
import re
import unittest

from weight_space_decoder.language_sort import variants
from weight_space_decoder.skill_sort import tasks


DEMO_FILE = Path(".runs/retry592/demos.pt")


class SortingLanguageTests(unittest.TestCase):
    def test_unique_per_task_per_wording_and_across_splits(self):
        rows = tasks()
        descriptions = {t["capability_description"] for t in rows}
        groups = [variants(t) for t in rows]
        self.assertEqual(len(groups), 64)
        self.assertTrue(all(len(set(group)) == len(group) == 12 for group in groups))
        self.assertTrue(all(len(set(column)) == 64 for column in zip(*groups, strict=True)))
        prompts = {text for group in groups for text in group}
        self.assertEqual(len(prompts), 768)
        self.assertFalse(prompts.intersection(descriptions))

    def test_every_wording_retains_colors_positions_depth_and_spacing(self):
        for task in tasks():
            a, b = task["colors"]
            s, o = ("left", "right") if task["start_pan"] < 0 else ("right", "left")
            g, h = ("left", "right") if task["goal_pan"] < 0 else ("right", "left")
            cubes = "near" if task["start_radius"] == .203 else "far"
            pads = "near" if task["goal_radius"] == .193 else "far"
            gap = "close together|small gap" if abs(task["start_pan"]) == .175 else "well apart|wide gap"
            span = "closer to the center|toward the middle" if abs(task["goal_pan"]) == .81 else "far apart|widely separated"
            # In some descriptions the pads are introduced before the pickups.
            sides = [
                [s, g, o, h], [s, o, g, h], [g, h, s, o], [s, g, o, h],
                [s, g, o, h], [s, o, h, g], [s, g, o, h], [o, s, g, h],
                [g, h, s, o], [s, g, o, h], [s, g, o, h], [o, h, s, g],
            ]
            for i, text in enumerate(variants(task)):
                with self.subTest(task=task["id"], wording=i):
                    self.assertEqual(re.findall(r"\b(left|right)\b", text), sides[i])
                    self.assertEqual(re.findall(r"\b(near|far) arc", text),
                                     [pads, cubes] if i in (2, 8) else [cubes, pads])
                    self.assertRegex(text, gap)
                    self.assertRegex(text, span)
                    self.assertIn("plain table", text)
                    self.assertNotRegex(text, r"\d|_|joint|pan\b|radius")
                    for color in (a, b):
                        self.assertGreaterEqual(len(re.findall(rf"\b{color}\b", text)), 2)

    def test_held_out_wording_conveys_order_without_commands_or_identifiers(self):
        for task in tasks():
            a, b = task["colors"]
            texts = variants({"capability_description": task["capability_description"]})
            self.assertEqual(texts, variants(task))
            self.assertTrue(texts[10].startswith("Can I get a model"))
            self.assertTrue(all("only after" not in text for text in texts[:11]))
            second_move, prerequisite = texts[11].split("only after")
            self.assertIn(f"{b} cube", second_move)
            self.assertIn(f"{b} pad", second_move)
            self.assertIn(f"{a} cube", prerequisite)
            self.assertIn(f"{a} pad", prerequisite)

    @unittest.skipUnless(DEMO_FILE.is_file(), "Requires the retry demonstrations")
    def test_saved_sorting_tasks_match_current_layouts(self):
        import torch

        data = torch.load(DEMO_FILE, weights_only=True, map_location="cpu")
        saved = [t for t in data["tasks"] if t["behavior"] == "sort"]
        self.assertEqual(saved, tasks())
        self.assertEqual(len({text for t in saved for text in variants(t)}), 768)
