"""Verify archived commands, seed order and original physics for VLA demonstrations."""

import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from weight_space_decoder import vla_archive
from weight_space_decoder.so101 import ASSETS


class SegmentTests(unittest.TestCase):
    def test_sorting_segments_stay_with_the_same_start(self):
        # No controller weights, geometry features or joint measurements in this table.
        y = torch.arange(3 * 50, dtype=torch.float32).view(3, 50, 1, 1).expand(-1, -1, 150, 6)
        table = {
            "ids": ["pads", "slide"],
            "tasks": [{"id": "pads", "behavior": "sort"}, {"id": "slide", "behavior": "push"}],
            "seeds": torch.arange(100, 300, 2).view(2, 50),
            "y": y,
        }
        with patch.object(torch, "load", return_value=table):
            pads, slide = vla_archive._read(Path("skills.pt"), 2, 3)
        self.assertEqual(pads.actions.shape, (50, 300, 6))
        self.assertEqual(pads.seeds, tuple(range(100, 200, 2)))
        self.assertEqual(slide.seeds, tuple(range(200, 300, 2)))
        torch.testing.assert_close(pads.actions[:, :150], y[0])
        torch.testing.assert_close(pads.actions[:, 150:], y[1])
        torch.testing.assert_close(slide.actions, y[2])


ROOT = Path(".runs")
SOURCES = (ROOT / "weightgen/data/fit.pt", ROOT / "expanded592/skills.pt")


@unittest.skipUnless(all(p.is_file() for p in SOURCES), "Requires local training tables")
class ArchiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = vla_archive.records()

    def test_training_settings_and_sources_preserve_order(self):
        tables = [torch.load(p, weights_only=True, map_location="cpu", mmap=True) for p in SOURCES]
        self.assertEqual([r.id for r in self.rows], tables[0]["ids"] + tables[1]["ids"])
        self.assertEqual(len({r.id for r in self.rows}), 592)
        self.assertEqual(len({s for r in self.rows for s in r.seeds}), 29_600)
        self.assertEqual(sum(r.actions.shape[1] for r in self.rows), 656 * 150)
        for r in self.rows:
            self.assertEqual(r.actions.shape, (50, 300 if r.group == "sort" else 150, 6))
            self.assertEqual(r.actions.device.type, "cpu")
            self.assertEqual(r.actions.dtype, torch.float32)

    @unittest.skipUnless(
        find_spec("mujoco") and (ASSETS / "so101.xml").is_file()
        and (ROOT / "synthetic/expanded/episodes").is_dir() and (ROOT / "skills").is_dir(),
        "Requires MuJoCo, SO-101 meshes and local source demonstrations",
    )
    def test_original_simulation_and_npz_for_each_group(self):
        samples = {}
        for r in self.rows:
            samples.setdefault(r.group, r)
        self.assertEqual(set(samples), {
            "hold", "box", "target", "bowl", "food", "screwdriver", "stack", "sort",
            "push", "pull", "rotate", "drawer", "tool",
        })
        for group, r in samples.items():
            with self.subTest(group=group):
                if "behavior" in r.task:
                    with np.load(ROOT / "skills" / group / r.id / "demos.npz") as raw:
                        np.testing.assert_array_equal(r.seeds, raw["seeds"])
                        np.testing.assert_array_equal(r.actions.numpy(), raw["targets_rad"])
                        initial = raw["qpos"][0, 0, :6]
                else:
                    with np.load(ROOT / "synthetic/expanded/episodes" / r.id / "000.npz") as raw:
                        self.assertEqual(r.seeds[0], int(raw["seed"]))
                        np.testing.assert_array_equal(r.actions[0].numpy(), raw["targets_rad"])
                        initial = raw["states_rad"][0]
                with vla_archive.scene(r, r.seeds[0]) as sim:
                    np.testing.assert_array_equal(sim.state.astype(np.float32), initial)
                    for action in r.actions[0].numpy():
                        sim.step(action)
                    self.assertTrue(sim.metrics()["success"])
