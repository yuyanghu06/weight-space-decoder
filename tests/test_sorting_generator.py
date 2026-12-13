"""Check that the text alone writes a complete, reusable policy and the search changes it."""

import json
import unittest
from copy import deepcopy
from hashlib import sha256
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from weight_space_decoder import desktop, sorting_climb, sorting_policy
from weight_space_decoder import sorting_generator as gen
from weight_space_decoder.hybrid_decoder import LayerWeightDecoder
from weight_space_decoder.so101 import ASSETS


class WriterTests(unittest.TestCase):
    def setUp(self):
        with torch.random.fork_rng():
            torch.manual_seed(8)
            self.model = SimpleNamespace(decoder=LayerWeightDecoder(32, 64), encode=lambda x: x)
            self.text = torch.randn(1, 32)
            self.writer = {name: torch.randn(32, size) for name, size in gen.LAYERS}

    def test_repeatable_exports_and_layer_feedback(self):
        # Alter the first output projection while keeping the prompt, diffusion plan
        # and all later projections identical. Changed outputs require feedback.
        first = gen.generate(self.model, self.text, self.writer)
        second = gen.generate(self.model, self.text, self.writer)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "policy.safetensors"
            sorting_policy.save(path, first)
            digest = sha256(path.read_bytes()).digest()
            sorting_policy.save(path, second)
            self.assertEqual(sha256(path.read_bytes()).digest(), digest)
            self.assertEqual(sorting_policy.load(path)["motor"].shape, (17, 900))
        changed = dict(self.writer, selector=self.writer["selector"] + 5)
        after = gen.generate(self.model, self.text, changed)
        self.assertFalse(np.array_equal(first["calibration"], after["calibration"]))
        self.assertFalse(np.array_equal(first["motor"], after["motor"]))

    def test_updates_change_outputs_without_mutating_incumbent(self):
        original = {key: t.clone() for key, t in self.writer.items()}
        control = gen.generate(self.model, self.text, self.writer)
        for i, key in enumerate(("calibration", "selector", "transfer", "pickup")):
            proposal = sorting_climb.propose(self.writer, i)
            self.assertFalse(torch.equal(original[key], proposal[key]))
            self.assertTrue(torch.equal(proposal[key], sorting_climb.propose(self.writer, i)[key]))
            weights = gen.generate(self.model, self.text, proposal)
            name = key if key in control else "motor"
            self.assertFalse(np.array_equal(weights[name], control[name]))
            for name, layer in original.items():
                self.assertTrue(torch.equal(layer, self.writer[name]))


@unittest.skipUnless(
    gen.BEST.exists() and gen.BASE.exists() and find_spec("mujoco") and (ASSETS / "so101.xml").exists(),
    "Needs the local sorting run and MuJoCo",
)
class DesktopSortingTests(unittest.TestCase):
    def test_swapping_rim_colors_changes_the_actions_without_regeneration(self):
        from weight_space_decoder.expanded_generator import load_generator
        from weight_space_decoder.sorting_layouts import layout
        from weight_space_decoder.sorting_physics import Scene

        weights = gen.generate(load_generator(gen.BASE), gen.embed_prompts([gen.PROMPT]), gen.load())
        task = layout("demo", 88, demo={"count": 2})
        swap = deepcopy(task)
        a, b = swap["boxes"]
        a["rgb"], b["rgb"] = b["rgb"], a["rgb"]
        first, second = {}, {}
        with Scene(task) as sim:
            self.assertTrue(sorting_policy.rollout(sim, weights, first)["success"])
        with Scene(swap) as sim:
            for command in first["targets_rad"]:
                sim.step(command)
            self.assertEqual(sim.metrics()["wrong"], 2)
        with Scene(swap) as sim:
            self.assertTrue(sorting_policy.rollout(sim, weights, second)["success"])
        self.assertNotEqual(first["targets_rad"], second["targets_rad"])

    def test_same_file_moves_differently_and_obeys_requested_count(self):
        from weight_space_decoder import desktop_research_scenes as scenes
        from weight_space_decoder.expanded_generator import load_generator

        if not scenes.INDEX.exists():
            self.skipTest("Needs the development index")
        model = SimpleNamespace(movement=load_generator(gen.BASE))
        writer = gen.load()
        h = self.enterContext(TemporaryDirectory())
        self.enterContext(patch.dict("os.environ", WSD_GENERATOR="103m"))
        self.enterContext(
            patch("weight_space_decoder.paraphrase_generator.load_generator", return_value=model)
        )
        self.enterContext(patch.object(gen, "load", return_value=writer))
        files, moves = [], []
        for run in ("51", "52"):
            directory = Path(h) / run
            directory.mkdir()
            (directory / "prompt.txt").write_text("sort three cubes into boxes by color")
            metadata = desktop.generate(directory)
            self.assertEqual(metadata["model_kind"], sorting_policy.KIND)
            self.assertEqual(len(metadata["task"]["items"]), 3)
            for item in metadata["task"]["items"]:
                self.assertEqual(item["shape"], "box")
                self.assertEqual(len(set(item["half"])), 1)
            files.append((directory / "adapter.safetensors").read_bytes())
            (directory / "generate.json").write_text(json.dumps(metadata))
            trace = desktop.simulate(directory)
            record = json.loads((directory / "targets.json").read_text())
            moves.append(record["targets_rad"][:150])
            self.assertTrue(trace["success"])
            self.assertEqual(record["metrics"]["placed"], 3)
            self.assertEqual(record["camera_frames"], [0, 150, 300, 450])
            self.assertEqual(len(trace["frames"]), 481)
        self.assertEqual(*files)
        self.assertNotEqual(*moves)
