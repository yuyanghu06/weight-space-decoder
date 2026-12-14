"""Desktop VLA opt-in never calls a legacy generator or supplies a scene to the writer."""

import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from weight_space_decoder import desktop, vla_generator, vla_policy
from weight_space_decoder.vla_encoder import VISION_WIDTH


class DesktopVLATests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(TemporaryDirectory())) / "123"
        self.folder.mkdir()
        self.prompt = "An arm that can pick up and hold a toy."
        (self.folder / "prompt.txt").write_text(self.prompt)
        self.enterContext(patch.dict(os.environ, WSD_GENERATOR="vla",
                                     WSD_VLA_SYSTEM="Follow the operator.",
                                     WSD_VLA_INSTRUCTION="Pick up the toy."))

    def test_no_older_model_if_the_checkpoint_is_missing(self):
        with patch.object(Path, "is_file", return_value=False), \
                patch.object(desktop, "_generate_release") as old:
            with self.assertRaisesRegex(FileNotFoundError, "VLA"):
                desktop.generate(self.folder)
            old.assert_not_called()

    def test_policy_is_complete_before_scene_selection(self):
        saved = self.folder / "adapter.safetensors"
        model = vla_policy.VLA()
        packed = vla_policy.pack(model.state_dict(), torch.randn(VISION_WIDTH, 32))

        def choose(text):
            self.assertEqual(text, self.prompt)
            self.assertTrue(torch.equal(vla_policy.load(saved)["action.weight"], model.action.weight))
            return {"id": "one", "skill": "direct", "task": {"group": "grasp", "scored": True},
                        "similarity": 1., "description": "hold", "matched_description": "hold"}

        with patch.object(Path, "is_file", return_value=True), \
                patch.object(vla_generator, "load", return_value="writer"), \
                patch.object(vla_generator, "generate", return_value=[packed]) as generate, \
                patch("weight_space_decoder.desktop_research_scenes.select_scene", side_effect=choose):
            metadata = desktop.generate(self.folder)
        generate.assert_called_once_with("writer", [self.prompt])
        self.assertEqual(metadata["model_kind"], desktop.VLA)
        self.assertEqual(metadata["instruction"], "Pick up the toy.")
        self.assertEqual(metadata["system"], "Follow the operator.")
        (self.folder / "generate.json").write_text(json.dumps(metadata))
        with patch.object(desktop, "_vla_record", return_value={}) as replay, \
                patch.object(desktop, "measured_trace", return_value={}):
            desktop.simulate(self.folder)
        replay.assert_called_once_with(metadata, saved)
