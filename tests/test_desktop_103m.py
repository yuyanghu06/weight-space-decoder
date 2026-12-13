"""Offline tests for the optional 103M desktop generator and its saved movements."""

from importlib.util import find_spec
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from weight_space_decoder import desktop, generated_movement, skill_sort
from weight_space_decoder.skill_train import load_movements
from weight_space_decoder.so101 import ASSETS


def _scene(task):
    return dict(id=task["id"], task=dict(task, scored=True), skill="direct",
                description="A pair of cubes and their pads.", similarity=1.,
                matched_description=task["capability_description"])


class Desktop103MTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, WSD_GENERATOR="103m"))
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.prompt = "Sort the red cube first and the blue one next."
        self.load = self.enterContext(patch("weight_space_decoder.paraphrase_generator.load_generator"))
        self.select = self.enterContext(patch("weight_space_decoder.desktop_research_scenes.select_scene"))
        self.old = self.enterContext(patch("weight_space_decoder.movement_generator.load_generator"))
        self.embed = self.enterContext(patch("weight_space_decoder.movement_text.embed_prompts"))

    def _run(self, name):
        directory = self.root / name
        directory.mkdir()
        (directory / "prompt.txt").write_text(self.prompt)
        return directory

    def test_saves_generated_rows_before_selecting_a_scene_from_the_original_request(self):
        weights = torch.ones(2, generated_movement.flat_size(feedback=True))
        weights[1] *= 2
        rewritten = "A rewritten description."
        tasks = skill_sort.tasks()
        for count, index in ((1, 0), (2, 0), (2, 1)):
            with self.subTest(count=count, scene=tasks[index]["id"]):
                self.load.reset_mock()
                self.select.reset_mock()
                directory = self._run(f"{count}{index}")
                adapter = directory / "adapter.safetensors"
                generate = self.load.return_value.generate_texts
                generate.return_value = [(weights[:count], rewritten)]

                def select(prompt):
                    self.assertTrue(torch.equal(load_movements(adapter), weights[:count]))
                    return _scene(tasks[index])

                self.select.side_effect = select
                result = desktop.generate(directory)
                self.load.assert_called_once_with(Path(".runs/language263/words.pt"))
                generate.assert_called_once_with([self.prompt], include_descriptions=True)
                self.select.assert_called_once_with(self.prompt)
                self.assertTrue(torch.equal(load_movements(adapter), weights[:count]))
                self.assertEqual(result["id"], directory.name)
                self.assertEqual(result["model_kind"], "generated-movement-103m")
                self.assertEqual(result["description"], self.prompt)
                self.assertEqual(result["rewritten_description"], rewritten)
                self.assertEqual(result["checkpoint"], ".runs/retry592/camera/after.pt")
                self.assertEqual(result["language_checkpoint"], ".runs/language263/words.pt")
                self.assertEqual(result["bytes"], adapter.stat().st_size)
                self.assertEqual(result["skill"], "direct")
                self.assertEqual(result["scene_id"], tasks[index]["id"])
                self.assertEqual(result["planned_steps"], 150 * count)
                self.assertEqual(result["simulation_steps"], 450)
        self.old.assert_not_called()
        self.embed.assert_not_called()

    def test_checkpoint_errors_do_not_fall_back_to_the_previous_generator(self):
        directory = self._run("17")
        for error in (FileNotFoundError("words.pt"), ValueError("Incompatible checkpoint")):
            with self.subTest(error=error):
                self.load.side_effect = error
                with self.assertRaises(type(error)) as raised:
                    desktop.generate(directory)
                self.assertIs(raised.exception, error)
                self.old.assert_not_called()
                self.embed.assert_not_called()
                self.select.assert_not_called()
                self.assertFalse((directory / "adapter.safetensors").exists())

    @unittest.skipUnless(find_spec("mujoco") and (ASSETS / "so101.xml").is_file(),
                         "Needs MuJoCo and the pinned SO-101 meshes")
    def test_sorting_runs_both_saved_movements_in_the_same_scene(self):
        directory = self._run("17")
        task = skill_sort.tasks()[0]
        # Encode known successful commands in the two mean paths. All camera
        # coefficients are zero so this checks physics without a display.
        with skill_sort.Scene(task, 9_000_017) as scene:
            paths = torch.from_numpy(scene.expert_targets()).reshape(2, 150, 6)
        weights = torch.zeros(2, generated_movement.flat_size(feedback=True))
        tensors = generated_movement.unpack(weights)
        for name, tensor in tensors.items():
            if name.endswith("scale"):
                tensor.fill_(1.)
        split = generated_movement.PICKUP_FRAMES
        tensors["pickup.y_mean"].copy_(paths[:, :split])
        tensors["transfer.mean"].copy_(paths[:, split:].flatten(1))
        self.load.return_value.generate_texts.return_value = [(weights, task["capability_description"])]
        self.select.return_value = _scene(task)
        (directory / "generate.json").write_text(json.dumps(desktop.generate(directory)))

        observed = []

        def wrist_image(sim):
            observed.append(sim.frames)
            return np.zeros((256, 256, 3), dtype=np.uint8)

        # A saved run must remain playable without the generator selected.
        del os.environ["WSD_GENERATOR"]
        with patch.object(skill_sort.Scene, "wrist_image", wrist_image):
            trace = desktop.simulate(directory)
        record = json.loads((directory / "targets.json").read_text())
        self.assertEqual(observed, [0, 88, 150, 238])
        self.assertEqual(record["wrist_frames"], observed)
        expected = np.pad(paths.reshape(300, 6).numpy(), ((0, 150), (0, 0)), mode="edge")
        np.testing.assert_allclose(record["targets_rad"], expected, atol=1e-6)
        self.assertEqual(record["metrics"]["frames"], 450)
        self.assertTrue(record["metrics"]["success"])
        self.assertEqual(len(trace["frames"]), 451)
        bodies = {part["body"] for part in trace["scene"]["parts"]}
        self.assertTrue({"cube_0", "cube_1", "pad_0", "pad_1"} <= bodies)
        for frame, moved in ((150, 1), (450, 2)):
            poses = trace["frames"][frame]
            for i in range(moved):
                cube = np.array(poses[f"cube_{i}"][:2])
                self.assertLess(np.linalg.norm(cube - poses[f"pad_{i}"][:2]), .032)
