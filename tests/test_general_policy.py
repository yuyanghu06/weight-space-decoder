"""Check generated movement playback independently of generator training."""

import json
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from safetensors.numpy import save_file

from weight_space_decoder import general_policy as policy
from weight_space_decoder.general_layouts import GROUPS, scene, seed_for, task_for
from weight_space_decoder.general_motor import DIM
from weight_space_decoder.so101 import ASSETS, HOME, LIMITS
from weight_space_decoder.synthetic_scene import COLORS


def weights():
    return {
        "selector": np.array(
            [1.0, -3.0, -3.0, -3.0, 0.0, 0.0, 0.0, -0.1], dtype=np.float32
        ),
        "calibration": np.zeros(4, dtype=np.float32),
        "motor": np.zeros((DIM, 900), dtype=np.float32),
    }


def item(x, y, rgb):
    return [x, y, 0.014, 0.014, 0.014, 0.014, 0.0, *rgb]


def pad(x, y, rgb):
    return [x, y, 0.001, 0.046, 0.046, 0.001, 0.0, *rgb]


class Arm:
    """A fixture with no task, solver or goal labels exposed to the controller."""

    def __init__(self):
        self.state = np.asarray(HOME)
        self.frames = 0
        self.readings = []

    def step(self, action):
        self.state = action.copy()
        self.frames += 1

    def metrics(self):
        self.readings.append(self.frames)
        return {"success": False, "frames": self.frames}


class GeneralPolicyTests(unittest.TestCase):
    def test_saved_file_round_trip_with_and_without_priority(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "policy.safetensors"
            w = weights()
            for extra in ({}, {"priority": np.eye(3, dtype=np.float32)}):
                policy.save(path, w | extra)
                restored = policy.load(path)
                self.assertEqual(restored.keys(), (w | extra).keys())
                for key, value in (w | extra).items():
                    np.testing.assert_array_equal(restored[key], value)
            save_file(w, path, metadata={"kind": "other"})
            with self.assertRaises(ValueError):
                policy.load(path)
            for changes in (
                {"extra": w["selector"]},
                {"selector": w["selector"][:-1]},
                {"priority": np.ones((2, 3), np.float32)},
                {"motor": w["motor"].astype(np.float64)},
                {"calibration": np.full(4, np.nan, np.float32)},
            ):
                invalid = w | changes
                with self.assertRaises(ValueError):
                    policy.save(path, invalid)
                save_file(invalid, path, metadata={"kind": policy.KIND})
                with self.assertRaises(ValueError):
                    policy.load(path)

    def test_single_piece_ignores_color_and_applies_offsets_without_changing_observations(
        self,
    ):
        w = weights()
        w["selector"][:] = 0.0
        w["calibration"][:] = [0.001, -0.001, 0.002, -0.002]
        items = np.array([item(0.21, 0.0, COLORS["red"])])
        targets = np.array([pad(0.2, 0.13, COLORS["blue"])])
        x, y = policy._select(items, targets, w)
        np.testing.assert_allclose(x[:2], [0.211, -0.001])
        np.testing.assert_allclose(y[:2], [0.202, 0.128])
        self.assertIsNone(policy._select(items, targets[:0], w)[1])
        np.testing.assert_array_equal(items[0, :2], [0.21, 0.0])
        np.testing.assert_array_equal(targets[0, :2], [0.2, 0.13])

    def test_reobserve_after_each_move_and_skip_already_placed_pieces(self):
        red, blue, green = [COLORS[c] for c in ("red", "blue", "green")]
        w = weights()
        w["priority"] = np.array([green, red, blue], dtype=np.float32)
        w["motor"][0] = 10.0
        pads = np.array(
            [pad(0.10, 0.18, red), pad(0.03, -0.20, green), pad(0.15, -0.16, blue)]
        )
        first = np.array(
            [item(0.23, 0.06, red), item(0.24, 0.0, green), item(0.25, -0.06, blue)]
        )
        # Later observations change both the order and the remaining position.
        second = np.array([item(0.03, -0.20, green), item(0.22, 0.05, red), first[2]])
        third = np.array([second[0], item(0.10, 0.18, red), item(0.21, -0.04, blue)])
        sim = Arm()
        record = {}
        with (
            patch.object(
                policy,
                "observe",
                side_effect=[(obs, pads) for obs in (first, second, third)],
            ),
            patch.object(policy, "features", wraps=policy.features) as spy,
        ):
            policy.rollout(sim, w, record)
        for call, chosen, dest in zip(
            spy.call_args_list,
            (first[1], second[1], third[2]),
            (pads[1], pads[0], pads[2]),
            strict=True,
        ):
            np.testing.assert_array_equal(call.args[0], chosen)
            np.testing.assert_array_equal(call.args[1], dest)
        self.assertEqual(sim.readings, [450])
        self.assertEqual(record["camera_frames"], [0, 150, 300])
        self.assertEqual(record["planned_steps"], 450)
        self.assertEqual(record["clipped_joint_values"], 450 * 6)
        self.assertEqual(
            record["targets_rad"], [np.asarray(LIMITS)[:, 1].tolist()] * 450
        )
        self.assertTrue(record["ordered"])

    def test_two_pads_use_color_and_hold_the_last_command(self):
        w = weights()
        red, blue = COLORS["red"], COLORS["blue"]
        items = np.array([item(0.24, 0.06, red), item(0.24, -0.06, blue)])
        targets = np.array([pad(0.1, 0.18, blue), pad(0.08, -0.19, red)])
        second = np.array([item(0.1, 0.18, blue), items[0]])
        sim, record = Arm(), {}
        with (
            patch.object(
                policy, "observe", side_effect=[(items, targets), (second, targets)]
            ),
            patch.object(policy, "features", wraps=policy.features) as spy,
        ):
            policy.rollout(sim, w, record)
        for call in spy.call_args_list:
            np.testing.assert_array_equal(call.args[0][7:], call.args[1][7:])
        self.assertEqual(record["camera_frames"], [0, 150])
        self.assertEqual(record["planned_steps"], 300)
        self.assertEqual(
            record["targets_rad"][300:], [record["targets_rad"][299]] * 150
        )
        self.assertFalse(record["ordered"])

    def test_generic_sort_succeeds_regardless_of_order(self):
        row = {"success": True, "grasped_lift_3cm": True, "final_distance_m": 0.004}
        raw = {"objects": [row] * 3, "lifted_in_order": False, "success": False}
        generic = policy.score(raw)
        self.assertTrue(generic["success"])
        self.assertFalse(generic["ordered_success"])
        self.assertFalse(policy.score(raw, ordered=True)["success"])
        self.assertFalse(raw["success"])
        partial = policy.score(dict(raw, objects=[row, row, dict(row, success=False)]))
        self.assertEqual(partial["placed"], 2)
        self.assertFalse(partial["success"])
        self.assertLess(policy.reward(partial), 0)
        self.assertGreater(policy.reward(generic), 0)


@unittest.skipUnless(
    find_spec("mujoco") and (ASSETS / "so101.xml").is_file(),
    "Needs MuJoCo and the pinned SO-101 assets",
)
class GeneralPhysicsTests(unittest.TestCase):
    def test_demonstrations_and_physical_reward_for_all_groups(self):
        for group in GROUPS:
            task = task_for(group, "train", 0)
            seed = seed_for(group, "train", 0)
            with self.subTest(group=group), scene(task, seed) as sim:
                self.assertLess(policy.reward(policy.measure(sim)), 0)
                examples = policy.demonstrations(sim)
                count = {"sort": 2, "sort_three": 3}.get(group, 1)
                self.assertEqual(len(examples), count)
                self.assertEqual(sim.frames, 150 * (count - 1))
                for x, y in examples:
                    self.assertEqual(x.shape, (DIM,))
                    self.assertEqual(y.shape, (900,))
                    self.assertTrue(np.isfinite(x).all() and np.isfinite(y).all())
                for action in examples[-1][1].reshape(150, 6):
                    sim.step(action)
                result = policy.measure(sim, ordered=True)
                self.assertTrue(result["success"], result)
                self.assertGreater(policy.reward(result), 0.0)
                if group == "hold":
                    self.assertIsNone(result["goal_xy_m"])
                json.dumps(result, allow_nan=False)

    def test_single_solver_fixture_saved_and_replayed_in_original_and_ball_scenes(self):
        for group in ("hold", "ball"):
            task, seed = task_for(group, "train", 0), seed_for(group, "train", 0)
            with (
                self.subTest(group=group),
                scene(task, seed) as sim,
                TemporaryDirectory() as folder,
            ):
                # Seed the bias row with one known command sequence. No model fitting.
                w = weights()
                w["motor"][0] = policy.demonstrations(sim)[0][1]
                path = Path(folder) / "fixture.safetensors"
                policy.save(path, w)
                record = {}
                result = policy.rollout(sim, policy.load(path), record)
                self.assertTrue(result["success"], result)
                self.assertEqual(record["camera_frames"], [0])
                self.assertEqual(record["planned_steps"], 150)
                self.assertEqual(len(record["targets_rad"]), 450)
                self.assertEqual(
                    record["targets_rad"][150:], [record["targets_rad"][149]] * 300
                )
                if group == "hold":
                    self.assertEqual(len(record["object_xyz"]), 450)
                json.dumps(record, allow_nan=False)
                sim.reset_episode(seed)
                for state, target in zip(
                    record["states_rad"], record["targets_rad"], strict=True
                ):
                    np.testing.assert_array_equal(state, sim.state)
                    sim.step(target)
                self.assertEqual(policy.measure(sim, ordered=record["ordered"]), result)
