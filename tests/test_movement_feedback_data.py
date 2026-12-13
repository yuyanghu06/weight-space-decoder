"""Verify that late correction labels are separate from observed wrist inputs."""

from hashlib import sha256
from importlib.util import find_spec
import unittest
from unittest.mock import patch

import numpy as np
import torch

from weight_space_decoder.movement_feedback_data import ROOT, observe, perturb, turn_offsets
from weight_space_decoder.so101 import ASSETS, HOME
from weight_space_decoder.synthetic_scene import SyntheticScene


class MovementFeedbackDataTests(unittest.TestCase):
    def test_balanced_offsets_and_unchanged_pickup(self):
        offsets = turn_offsets(144)
        self.assertEqual(offsets.shape, (144, 6))
        np.testing.assert_array_equal(offsets[:, 0], 0.)
        np.testing.assert_allclose(offsets.mean(axis=1), 0., atol=1e-12)
        self.assertAlmostEqual(offsets[:, 1:].std(), .14, delta=.01)
        path = np.zeros((150, 6), dtype=np.float32)
        changed = perturb(path, .12)
        np.testing.assert_array_equal(changed[:62], 0.)
        np.testing.assert_array_equal(changed[:, 1:], 0.)
        self.assertTrue((np.diff(changed[61:88, 0]) > 0.).all())
        np.testing.assert_allclose(changed[87:, 0], .12)
        np.testing.assert_array_equal(path, 0.)

    @unittest.skipUnless(find_spec("mujoco") and (ASSETS / "so101.xml").is_file(), "Requires pinned MuJoCo arm")
    def test_features_are_measured_before_using_expert_reference(self):
        path = np.tile(HOME, (150, 1)).astype(np.float32)
        path[100, 0] = .05
        for destination, pan in [("hold", 0.), ("box", -.72)]:
            task = dict(color="blue", object="cube", table="plain", start_pan=.03,
                        destination=destination, destination_color="gray", pan=pan)
            with self.subTest(destination=destination), SyntheticScene(task, 101) as sim:
                with patch("weight_space_decoder.movement_feedback_data.plan", return_value=path) as plan:
                    x, y = observe(sim, 103, torch.empty(0), .12)
                    plan.assert_called_once()
                self.assertEqual(x.dtype, np.float32)
                self.assertEqual(x.shape, (775,))
                self.assertAlmostEqual(x[6], .17)
                sim.reset_episode(103)
                expected = list(sim.expert_targets())[100][0]
                self.assertAlmostEqual(y + x[6], expected)
                sim.reset_episode(103)
                for action in perturb(path, .12)[:88]:
                    sim.step(action)
                np.testing.assert_array_equal(x[:6], sim.state.astype(np.float32))
                image = sim.wrist_image()
                grid = image.reshape(16, 16, 16, 16, 3).mean((1, 3)) / 255.
                np.testing.assert_array_equal(x[7:], grid.ravel().astype(np.float32))

    @unittest.skipUnless((ROOT / "feedback-data/fit.pt").is_file(), "Requires collected fit observations")
    def test_saved_rows_match_fit_order_and_generator(self):
        data = torch.load(ROOT / "feedback-data/fit.pt", weights_only=True)
        fit = torch.load(ROOT / "data/fit.pt", weights_only=True)
        self.assertEqual(data["ids"], fit["ids"])
        self.assertEqual(data["generator_sha256"], sha256((ROOT / "supervised/action.pt").read_bytes()).hexdigest())
        self.assertEqual(data["x"].shape, (144, 6, 775))
        for name in ("x", "y"):
            self.assertTrue(data[name].isfinite().all())
            self.assertEqual(data[name].dtype, torch.float32)
        self.assertEqual(data["y"].shape, (144, 6))
        self.assertEqual(data["seeds"].shape, (144, 6))
        self.assertEqual(data["seeds"].unique().numel(), 864)
        self.assertFalse(torch.isin(data["seeds"], fit["seeds"]).any())
        grid = data["x"][:, :, 7:]
        self.assertTrue((grid >= 0).all() and (grid <= 1).all())
