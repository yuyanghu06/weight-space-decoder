"""Verify prompt details against the visible settings of the stacking and tool scenes."""

import unittest

from weight_space_decoder import skill_stack, skill_tool
from weight_space_decoder.language_manipulation import variants


class ManipulationLanguageTests(unittest.TestCase):
    def test_unique_across_tasks_and_splits(self):
        tasks = skill_stack.tasks() + skill_tool.tasks()
        originals = {t["capability_description"] for t in tasks}
        descriptions = set()
        for task in tasks:
            prompts = variants(task)
            self.assertEqual(len(prompts), 12)
            self.assertEqual(prompts, variants(dict(task, id="other", command="Turn 99 degrees.",
                                                    pan=3.1, start_radius=.01)))
            self.assertTrue(all(p.count(".") == 1 and "?" not in p for p in prompts[:10]))
            self.assertTrue(prompts[10].endswith("?"))
            self.assertEqual(prompts[11].count("."), 2)
            for prompt in prompts:
                self.assertNotRegex(prompt, r"\d|joint|radian|degrees|tool-|stack-")
                self.assertIn("plain table" if task["table"] == "plain" else "checkered table", prompt)
                self.assertNotIn(prompt, originals)
                self.assertNotIn(prompt, descriptions)
                descriptions.add(prompt)
        self.assertEqual(len(descriptions), len(tasks) * 12)

    def test_stack_keeps_top_piece_and_support_locations(self):
        for task in skill_stack.tasks():
            item = "rectangular block" if task["object"] == "block" else "cube"
            depth = "front" if task["start_radius"] < .21 else "back"
            origin = "left" if task["start_pan"] < 0 else "right"
            side = "left" if task["pan"] < 0 else "right"
            if abs(task["pan"]) > .7:
                side = "far " + side
            height = "tall" if task["base_height"] > .03 else "short"
            for text in variants(task):
                self.assertIn(f"{task['color']} {item}", text)
                self.assertIn(f"the {depth} {origin}", text)
                self.assertIn(f"{height} {task['base_color']} base block", text)
                self.assertIn(f"on the {side}", text)
                self.assertRegex(text, "stack|top|resting on")

    def test_plunger_keeps_stand_and_panel_distinct_and_requires_hold(self):
        for task in skill_tool.tasks():
            length = "long" if task["stem"] > .02 else "short"
            start = "near" if task["start_radius"] < .19 else "far"
            start += " left" if task["start_pan"] < 0 else " right"
            end = "near" if task["radius"] < .19 else "far"
            end += " left" if task["pan"] < 0 else " right"
            panel = "low" if task["height"] < .02 else "raised"
            for text in variants(task):
                self.assertIn(f"{length} {task['color']} plunger", text)
                self.assertRegex(text, f"{start} stand|stand on the {start}")
                self.assertIn(f"recessed {task['button_color']} button", text)
                self.assertRegex(text, f"{panel} panel (on|at) the {end}")
                self.assertIn("tip", text)
                self.assertRegex(text, "hold|keep|kept|maintain")

    def test_invalid_description_and_behavior_are_rejected(self):
        task = skill_stack.tasks()[0]
        with self.assertRaises(ValueError):
            variants(dict(task, capability_description="Stack these."))
        with self.assertRaises(ValueError):
            variants(dict(task, behavior="push"))
