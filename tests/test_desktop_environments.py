import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from weight_space_decoder.desktop_environments import (
    build, find_scene, index_scenes, movement_scene, nearest_scene, simulation,
)
from weight_space_decoder.so101 import ASSETS, _scene
from weight_space_decoder.synthetic_scene import SyntheticScene


@unittest.skipUnless(
    importlib.util.find_spec("mujoco") and (ASSETS / "so101.xml").is_file(),
    "These checks need MuJoCo and the pinned arm",
)
class SavedSceneTests(unittest.TestCase):
    def test_a_prepared_scene_uses_the_same_physics_and_can_vary_the_start(self):
        task = {
            "object": "cube", "color": "purple", "destination": "bowl",
            "destination_color": "white", "table": "checker",
            "pan": -.72, "start_pan": .02,
        }
        prompt = "Pick up purple cubes and put them in a white bowl"
        rows = [
            {"id": "sim-hold", "source": "v3", "task": None, "phrases": ["Hold a red cube"]},
            {"id": "purple", "source": "expanded", "task": dict(task, command=prompt), "phrases": [prompt]},
        ]
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            with patch("weight_space_decoder.desktop_catalog.build_catalog", return_value=rows):
                build(root)
            self.assertEqual((root / "sim-hold.xml").read_text(), _scene("red"))
            def encode(records, config):
                self.assertEqual(config.representation, "pooled")
                return torch.tensor([
                    [1., 0.] if r["capability_description"] == prompt else [0., 1.]
                    for r in records
                ])

            with patch("weight_space_decoder.study.embed", side_effect=encode):
                index_scenes(rows, root)
            saved = movement_scene(find_scene(torch.tensor([[8., .1]]), root))["task"]
            self.assertEqual(saved["scene_id"], "purple")
            starts = []
            for seed in (88, 89):
                with SyntheticScene(task, seed) as direct, simulation(saved, seed, root) as cached:
                    starts.append(cached.start_xyz.copy())
                    direct.step(direct.initial_rad)
                    cached.step(cached.initial_rad)
                    np.testing.assert_array_equal(direct.data.xpos, cached.data.xpos)
                    self.assertEqual(cached.metrics(), direct.metrics())
            self.assertFalse(np.array_equal(*starts))

class SelectionTests(unittest.TestCase):
    def test_cosine_ignores_scale_and_keeps_the_matched_command(self):
        index = {
            "entries": [("large", "hold it", "lift"), ("near", "carry it", "carry")],
            "vectors": torch.tensor([[40., 40.], [1., 0.]]),
            "catalog": {"near": {"id": "near", "task": {"command": "original"}}},
        }
        row = movement_scene(nearest_scene(torch.tensor([3., .1]), index))
        self.assertEqual(row["id"], "near")
        self.assertEqual(row["matched_description"], "carry it")
        self.assertEqual(row["task"]["command"], "carry")
        self.assertEqual(index["catalog"]["near"]["task"]["command"], "original")
        self.assertAlmostEqual(row["similarity"], 3 / np.sqrt(9.01), places=6)
