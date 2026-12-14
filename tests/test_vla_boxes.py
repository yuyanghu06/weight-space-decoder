"""Check that box demonstrations use visible-arm cameras and unmodified sorting physics."""

import unittest
from importlib.util import find_spec

import numpy as np

from weight_space_decoder import sorting_layouts, sorting_physics, vla_boxes
from weight_space_decoder.so101 import ASSETS, HOME, LIMITS


class BoxLayoutTests(unittest.TestCase):
    def test_episode_text_does_not_replace_layout_fields(self):
        for index in (0, 1):
            original = sorting_layouts.layout("train", index)
            task = vla_boxes.task_for("train", index)
            self.assertEqual({k: task[k] for k in original}, original)
            self.assertEqual(task["behavior"], "sort_boxes")
            self.assertIn("boxes", task["command"])
            self.assertIn("boxes", task["capability_description"])


@unittest.skipUnless(
    find_spec("mujoco") and (ASSETS / "so101.xml").is_file(),
    "Needs MuJoCo and the pinned SO-101 meshes",
)
class BoxPhysicsTests(unittest.TestCase):
    def test_full_arm_matches_beta_physics_for_two_and_three_objects(self):
        for index, count in ((0, 3), (1, 2)):
            task = vla_boxes.task_for("train", index)
            with (
                self.subTest(index=index),
                vla_boxes.simulation(task, task["seed"]) as sim,
                sorting_physics.Scene(task) as beta,
            ):
                self.assertGreater(sim.model.nmesh, beta.model.nmesh)
                self.assertEqual(sim.model.camera("front").id, beta.model.camera("front").id)
                self.assertEqual(
                    sim.model.camera("wrist_cam").bodyid[0], sim.model.body("camera_mount").id
                )
                self.assertNotIn("overhead", [sim.model.camera(i).name for i in range(sim.model.ncam)])
                start = sim.data.qpos.copy()
                actions = sim.expert_targets()
                np.testing.assert_array_equal(sim.data.qpos, start)
                self.assertEqual(actions.shape, (150 * count, 6))
                low, high = np.asarray(LIMITS).T
                self.assertTrue(np.all((low <= actions) & (actions <= high)))
                for action in np.pad(actions, ((0, 30), (0, 0)), mode="edge"):
                    sim.step(action)
                    beta.step(action)
                result = sim.metrics()
                self.assertTrue(result["success"], result)
                self.assertEqual(result["placed"], count)
                self.assertEqual(result, beta.metrics())
                np.testing.assert_array_equal(sim.data.qpos, beta.data.qpos)
                sim.reset_episode(task["seed"])
                self.assertFalse(sim.metrics()["success"])
                np.testing.assert_array_equal(sim.data.qpos, start)

    def test_images_and_state_are_sampled_before_each_recorded_command(self):
        from weight_space_decoder.vla_data import Cameras, record

        task = vla_boxes.task_for("train", 1)
        with vla_boxes.simulation(task, task["seed"]) as sim, Cameras(sim) as cameras:
            actions = sim.expert_targets()
            episode = record(
                sim, cameras, actions, 1, task["command"], task["capability_description"], settle=30
            )
            self.assertTrue(episode["success"])
            np.testing.assert_array_equal(episode["actions"], actions)
            np.testing.assert_array_equal(episode["steps"], np.r_[0, 1:300:10])
            np.testing.assert_array_equal(episode["initial"], np.asarray(HOME, np.float32))
            self.assertEqual(episode["state"].shape, (31, 6))
            for key in ("front", "wrist"):
                self.assertEqual(episode[key].shape, (31, 128, 128, 3))
                self.assertEqual(episode[key].dtype, np.uint8)
                self.assertFalse(np.array_equal(episode[key][0], episode[key][5]))
            self.assertFalse(np.array_equal(episode["front"], episode["wrist"]))
            sim.reset_episode(task["seed"])
            by_step = {step: i for i, step in enumerate(episode["steps"])}
            for step, action in enumerate(actions):
                if step in by_step:
                    i = by_step[step]
                    np.testing.assert_array_equal(episode["state"][i], sim.state.astype(np.float32))
                    front, wrist = cameras.read(sim)
                    np.testing.assert_array_equal(episode["front"][i], front)
                    np.testing.assert_array_equal(episode["wrist"][i], wrist)
                sim.step(action)
