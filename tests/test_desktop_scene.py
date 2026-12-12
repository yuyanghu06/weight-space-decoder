import unittest

from weight_space_decoder.desktop_scene import scene_for
from weight_space_decoder.synthetic_expansion import clean_description, expand
from weight_space_decoder.synthetic_tasks import tasks


class DesktopSceneTests(unittest.TestCase):
    def test_places_requested_objects_in_requested_environment(self):
        scene = scene_for("Put the blue ball in a white bowl on the left.")
        self.assertEqual(scene["object"], "ball")
        self.assertEqual(scene["color"], "blue")
        self.assertEqual(scene["destination"], "bowl")
        self.assertEqual(scene["destination_color"], "white")
        self.assertLess(scene["pan"], 0)
        self.assertTrue(scene["scored"])
        self.assertEqual(
            scene["command"],
            "Pick up the blue ball and move it into the white bowl on the arm's left.",
        )
        tray = scene_for("Put purple cubes in the right red tray on a plain table.")
        self.assertEqual(tray["destination"], "tray")
        self.assertEqual(tray["destination_color"], "red")
        self.assertEqual(tray["table"], "plain")
        self.assertGreater(tray["pan"], 0)

    def test_pickup_and_hold_do_not_create_a_container(self):
        for prompt, color, item in (
            ("A model that can pick up red blocks on a table.", "red", "block"),
            ("Hold the green toy.", "green", "toy"),
        ):
            with self.subTest(prompt=prompt):
                scene = scene_for(prompt)
                self.assertEqual((scene["color"], scene["object"]), (color, item))
                self.assertEqual(scene["destination"], "hold")
                self.assertEqual(scene["pan"], 0)
                self.assertTrue(scene["scored"])

    def test_beside_shows_the_reference_without_scoring_inside_it(self):
        scene = scene_for("Place the yellow block beside the green cup.")
        self.assertEqual(scene["object"], "block")
        self.assertEqual(scene["color"], "yellow")
        self.assertEqual(scene["destination"], "cup")
        self.assertEqual(scene["destination_color"], "green")
        self.assertFalse(scene["scored"])
        self.assertIn("beside the green cup", scene["command"])

    def test_rejects_unrelated_and_unsupported_requests(self):
        for prompt in (
            "Write a letter.",
            "Describe a yellow block on a white plate.",
            "Put the red book in the white bowl.",
            "Place the red cube in a drawer.",
            "Put the red cube in the white bowl and start a fire.",
        ):
            with self.subTest(prompt=prompt):
                self.assertIsNone(scene_for(prompt))

    def test_all_expanded_commands_and_descriptions_parse(self):
        original = tasks()
        clean = [dict(row, capability_description=clean_description(row)) for row in original]
        new = expand(original, clean)
        for task in original + new:
            for text, says_table in (
                (task["command"], task in new),
                (clean_description(task), True),
                (task["capability_description"], True),
            ):
                with self.subTest(id=task["id"], text=text):
                    scene = scene_for(text)
                    self.assertIsNotNone(scene)
                    self.assertTrue(scene["scored"])
                    for key in ("object", "color", "destination", "destination_color"):
                        self.assertEqual(scene[key], task[key])
                    if says_table:
                        self.assertEqual(scene["table"], task["table"])
                    self.assertEqual(scene["pan"] < 0, task["pan"] < 0)
                    self.assertEqual(scene["pan"] > 0, task["pan"] > 0)
