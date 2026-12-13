"""Check task meaning and separation across all motion paraphrases without a model."""

import unittest

from weight_space_decoder import skill_pull, skill_push, skill_rotate
from weight_space_decoder.language_motion import variants


class MotionLanguageTests(unittest.TestCase):
    def test_distinct_phrasings_depend_only_on_public_descriptions(self):
        tasks = skill_push.tasks() + skill_pull.tasks() + skill_rotate.tasks()
        known = {task[key] for task in tasks for key in ("command", "capability_description")}
        seen = set()
        for task in tasks:
            texts = variants(task)
            public = {key: task[key] for key in ("behavior", "capability_description")}
            self.assertEqual(texts, variants(public))
            self.assertEqual(len(texts), 12)
            self.assertEqual(len(set(texts)), 12)
            self.assertFalse(seen.intersection(texts) or known.intersection(texts))
            self.assertNotIn(task["id"], " ".join(texts))
            seen.update(texts)
        self.assertEqual(len(seen), 192 * 12)

    def test_push_preserves_layout_and_direction_without_a_lift(self):
        for task in skill_push.tasks():
            start = "left" if task["start_xy"][1] > 0 else "right"
            side = "left" if task["angle"] > 0 else "right"
            ways = {
                29: [f"forward and slightly {side}", f"forward with a slight shift to the {side}"],
                58: [f"diagonally forward to the {side}", f"on a forward diagonal to the {side}"],
                90: [f"straight to the {side}", f"directly to the {side}"],
                114: [f"to the {side} and slightly toward the arm", f"to the {side} and a little toward the arm"],
            }
            for text in variants(task):
                self.assertIn(f"{task['color']} {task['object']}", text)
                self.assertIn(f"just {start} of center", text)
                self.assertIn("plain table" if task["table"] == "plain" else "checkered table", text)
                self.assertIn(f"{task['target_color']} square", text)
                self.assertTrue(any(way in text for way in ways[abs(task["angle"])]), text)
                self.assertRegex(text, r"without|keeping|keeps|stay on|never leave|must keep")

    def test_pull_preserves_lane_distance_and_release(self):
        lanes = {-.21: "far left", -.07: "inner left", .07: "inner right", .21: "far right"}
        for task in skill_pull.tasks():
            _, _, color = skill_pull.SHAPES[task["object"]]
            distance = round((task["start_radius"] - task["goal_radius"]) * 100)
            for text in variants(task):
                self.assertIn(f"{color} {task['object']}", text)
                self.assertIn(lanes[task["pan"]], text)
                self.assertIn(f"{distance} cm", text)
                self.assertRegex(text, r"toward .*base")
                self.assertRegex(text, r"release|let go|letting go")
                self.assertIn("table", text)
                self.assertIn("orange mark", text)

    def test_rotate_preserves_grip_location_turn_and_alignment(self):
        areas = {-.27: "left", -.09: "center-left", .09: "center-right", .27: "right"}
        for task in skill_rotate.tasks():
            reach = "near" if task["radius"] == .184 else "far"
            direction = "clockwise" if task["degrees"] < 0 else "counterclockwise"
            for text in variants(task):
                self.assertIn(f"{task['color']} dial", text)
                self.assertIn(f"{reach} {areas[task['pan']]}", text)
                self.assertRegex(text, rf"\b{abs(task['degrees'])}(?: degrees|-degree)\b")
                self.assertRegex(text, rf"\b{direction}\b")
                self.assertRegex(text, "hold|grasp|grip")
                self.assertIn("white pointer", text)
                self.assertIn("gold mark", text)
