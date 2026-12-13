"""Test offline scene lookup without downloading a model or reading demonstrations."""

import json
import unittest
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from weight_space_decoder import desktop_research_scenes as scenes
from weight_space_decoder import probe_three, skill_ball
from weight_space_decoder.skill_collect import task_list
from weight_space_decoder.skill_scene import BEHAVIORS


class ResearchSceneTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.addCleanup(scenes._index.cache_clear)
        root = Path(folder.name)
        for name in ("desktop-scenes", "weightgen/text", "language263"):
            (root / name).mkdir(parents=True)
        self.path = root / "desktop-scenes" / scenes.INDEX.name
        self.release = self.path.with_name("scenes.pt")
        self.release.write_bytes(b"unchanged")
        self.prior = self.path.with_name("research.pt")
        self.prior.write_bytes(b"old development index")
        self.rows = [
            {
                "id": str(i),
                "description": f"Full scene {i}",
                "phrases": [f"Trained {i}", f"Layout {i}"],
                "task": {
                    "id": str(i),
                    "scene_id": str(i),
                    "capability_description": f"Layout {i}",
                    "command": f"Command {i}",
                    "pan": -0.72,
                    "start_pan": 0.12,
                    "inner": 0.045,
                    "floor": 0.003,
                },
            }
            for i in range(145)
        ]
        self.path.with_name("catalog.json").write_text(json.dumps(self.rows))
        torch.save(
            {"ids": [str(i) for i in range(144)], "texts": [[f"Variant {i}"] for i in range(144)]},
            root / "weightgen/text/augmented.pt",
        )
        self.sort = task_list("sort")[0]
        torch.save(
            {"ids": ["0", self.sort["id"]], "texts": [["Lift it"], ["Two pads"]]},
            root / "language263/train.pt",
        )

    def test_build_preserves_original_geometry_and_every_skill_command(self):
        def vectors(texts):
            return torch.ones(len(texts), 2)

        with patch.object(scenes, "embed_prompts", side_effect=vectors) as encode:
            index = scenes.build_index(self.path)
        self.assertEqual(self.release.read_bytes(), b"unchanged")
        self.assertEqual(self.prior.read_bytes(), b"old development index")
        self.assertEqual(encode.call_count, 1)
        self.assertEqual(encode.call_args.args[0], [text for _, text, _ in index["entries"]])
        catalog = index["catalog"]
        self.assertEqual(
            Counter(row["task"].get("behavior", "original") for row in catalog.values()),
            {"original": 144, **dict.fromkeys(BEHAVIORS, 64), "ball": 64, "sort_three": 6, "sort_boxes": 1},
        )
        self.assertNotIn("144", catalog)
        self.assertEqual(
            catalog["0"]["task"], dict(self.rows[0]["task"], capability_description="Trained 0", scored=True)
        )
        terms = {text: name for name, text, _ in index["entries"]}
        for text in ("Full scene 0", "Trained 0", "Layout 0", "Command 0", "Variant 0", "Lift it"):
            self.assertEqual(terms[text], "0")
        self.assertEqual(terms["Two pads"], self.sort["id"])
        groups = [task_list(behavior) for behavior in BEHAVIORS]
        for tasks in (*groups, skill_ball.tasks(), probe_three.tasks()):
            for task in tasks:
                self.assertEqual(catalog[task["id"]]["task"], dict(task, scored=True))
                self.assertEqual(terms[task["capability_description"]], task["id"])
                self.assertEqual(terms[task["command"]], task["id"])

    def test_short_requests_keep_round_pucks_balls_and_sorting_layouts_separate(self):
        with patch.object(scenes, "embed_prompts", side_effect=lambda texts: torch.ones(len(texts), 2)):
            index = scenes.build_index(self.path)
        tasks = {text: index["catalog"][name]["task"] for name, text, _ in index["entries"]}
        self.assertEqual(len(tasks), len(index["entries"]))
        self.assertEqual(tasks["push a puck"]["object"], "round puck")
        self.assertEqual(tasks["push a ball"]["object"], "ball")
        self.assertEqual(tasks["ball pushing"]["behavior"], "ball")
        self.assertEqual(tasks["push the ball to the right"]["side"], "right")
        self.assertEqual(tasks["sort cubes onto matching pads"]["behavior"], "sort")
        self.assertEqual(tasks["sort three cubes on pads"]["behavior"], "sort_three")
        boxes = tasks["sort multiple items into boxes by color"]
        self.assertEqual(boxes, tasks["sort items into boxes by color"])
        self.assertEqual(boxes["id"], "sort-boxes")
        self.assertEqual(boxes["behavior"], "sort_boxes")
        self.assertTrue(boxes["scored"])
        self.assertEqual(
            index["demos"]["sort the red and blue cubes into matching boxes"],
            {"kind": "cube", "hues": [0, 240], "count": 2},
        )
        self.assertEqual(tasks[boxes["command"]], boxes)
        self.assertEqual(tasks[boxes["capability_description"]], boxes)

    def test_first_lookup_builds_and_next_lookup_uses_only_the_index_and_request(self):
        def encode(texts):
            # The large off-axis vectors would win with an unnormalized dot product.
            return torch.tensor(
                [[1.0, 0.0] if text in ("My own words!", "Two pads") else [10.0, 10.0] for text in texts]
            )

        with (
            patch.object(scenes, "INDEX", self.path),
            patch.object(scenes, "embed_prompts", side_effect=encode) as model,
        ):
            first = scenes.select_scene("My own words!")
            self.assertTrue(self.path.is_file())
            scenes._index.cache_clear()
            model.reset_mock()
            with patch.object(scenes, "_scenes", side_effect=AssertionError("Read training data")):
                saved = scenes.select_scene("My own words!")
            model.assert_called_once_with(["My own words!"])
        self.assertEqual(first, saved)
        self.assertEqual(saved["task"], dict(self.sort, scored=True))
        self.assertEqual(saved["id"], self.sort["id"])
        self.assertEqual(saved["description"], self.sort["capability_description"])
        self.assertEqual(saved["matched_description"], "Two pads")
        self.assertEqual(saved["similarity"], 1.0)

    def test_general_index_adds_only_training_requests_and_preserves_published_entries(self):
        from weight_space_decoder.general_layouts import _ORIGINAL, GROUPS
        from weight_space_decoder.general_prompts import prompts

        # The older single-item tasks use names such as "grasp" instead of "hold".
        for i, row in enumerate(self.rows):
            row["task"]["group"] = list(_ORIGINAL.values())[i % len(_ORIGINAL)]
        self.path.with_name("catalog.json").write_text(json.dumps(self.rows))
        output = self.path.with_name("general.pt")
        with patch.object(scenes, "embed_prompts", side_effect=lambda texts: torch.ones(len(texts), 2)):
            prior = scenes.build_index(self.path)
            before = self.path.read_bytes()
            with patch("weight_space_decoder.general_prompts.prompts", wraps=prompts) as source:
                index = scenes.add_general_prompts(self.path, output)
            self.assertEqual(
                [call.args for call in source.call_args_list],
                [(group, "train") for group in (*GROUPS, "sort_boxes")],
            )

        self.assertEqual(self.path.read_bytes(), before)
        count = len(prior["entries"])
        self.assertEqual(index["catalog"], prior["catalog"])
        self.assertEqual(index["entries"][:count], prior["entries"])
        self.assertTrue(torch.equal(index["vectors"][:count], prior["vectors"]))
        self.assertEqual(len(index["entries"]), len(index["vectors"]))
        terms = {text.casefold(): name for name, text, _ in index["entries"]}
        for group in (*GROUPS, "sort_boxes"):
            with self.subTest(group=group):
                for text in prompts(group, "train"):
                    task = index["catalog"][terms[text.casefold()]]["task"]
                    self.assertEqual(task.get("behavior") or task["group"], _ORIGINAL.get(group, group))
        self.assertEqual(index["demos"]["sort blocks into boxes by color"], {"kind": "block"})
        with patch("weight_space_decoder.general_prompts.prompts", side_effect=AssertionError):
            self.assertEqual(scenes._index(output)["entries"], index["entries"])


if __name__ == "__main__":
    unittest.main()
