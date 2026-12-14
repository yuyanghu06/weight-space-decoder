"""Check live VLA input isolation, measured rewards and held-fixed policy tests."""

import json
import unittest
from hashlib import sha256
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

from weight_space_decoder import vla_evaluate as ev
from weight_space_decoder import vla_policy as policy
from weight_space_decoder import vla_runtime as rt
from weight_space_decoder.so101 import ASSETS, LIMITS
from weight_space_decoder.vla_encoder import VISION_WIDTH


class _Scene:
    horizon = 12

    def __init__(self, task, seed):
        self.task = task
        self.color = seed % 100 + 1
        self.actions = []

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def step(self, action):
        self.actions.append(action)

    def metrics(self):
        return {
            "success": False,
            "frames": len(self.actions),
            "both_jaws_contact": False,
            "grasped_lift_3cm": False,
            "hold_seconds": 0,
            "goal_xy_m": None,
        }


class _Camera:
    def __init__(self, sim):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def read(self, sim):
        frame = np.array([len(sim.actions) + sim.color], dtype=np.uint8)
        return frame, 255 - frame


class _Encoder:
    def text(self, sentences):
        return torch.arange(1, len(sentences) + 1, dtype=torch.float32)[:, None]

    def images(self, front, wrist):
        return torch.from_numpy(np.hstack([front, wrist])).float() / 255


class _Policy:
    def __init__(self, weights, system, instructions):
        self.system = system
        self.instructions = instructions

    def step(self, vision, instructions=None):
        if instructions is not None:
            self.instructions = instructions
        return torch.cat(
            (vision, self.system / 10, self.instructions / 10, vision * 0), dim=1
        )


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(rt, "_encoder", return_value=_Encoder()))
        self.enterContext(patch.object(rt, "Cameras", _Camera))
        self.enterContext(patch.object(rt.vla_policy, "Policy", _Policy))

    def test_both_views_refreshed_before_every_action_then_only_physics_settles(self):
        sim = _Scene({}, 42)
        metrics = rt.rollout(sim, {}, "task", "system")
        self.assertEqual(metrics["frames"], 450)
        actions = np.asarray(sim.actions)
        np.testing.assert_allclose(actions[:12, 0], (43 + np.arange(12)) / 255)
        np.testing.assert_allclose(actions[:12, 1], 1 - (43 + np.arange(12)) / 255)
        np.testing.assert_allclose(actions[:, 2], 0.1)
        np.testing.assert_allclose(actions[:, 3], 0.2)
        np.testing.assert_array_equal(actions[12:], np.tile(actions[11], (438, 1)))

    def test_reject_invalid_actions_and_clip_finite_targets(self):
        for invalid in (torch.full((1, 6), torch.nan), torch.zeros(1, 5)):
            sim = _Scene({}, 1)
            with (
                patch.object(_Policy, "step", return_value=invalid),
                self.assertRaises(ValueError),
            ):
                rt.rollout(sim, {}, "task")
            self.assertEqual(sim.actions, [])
        sim = _Scene({}, 1)
        with patch.object(_Policy, "step", return_value=torch.full((1, 6), 10.0)):
            rt.rollout(sim, {}, "task")
        np.testing.assert_array_equal(sim.actions[0], np.asarray(LIMITS)[:, 1])

    def test_same_weights_on_all_starts_and_single_input_changes_after_motion(self):
        weights = policy.pack(policy.VLA().state_dict(), torch.eye(VISION_WIDTH, 32))
        with (
            TemporaryDirectory() as tmp,
            patch.object(rt.general_layouts, "scene", _Scene),
            patch.object(
                ev, "_shift", side_effect=lambda sim: setattr(sim, "color", 200)
            ),
        ):
            model = Path(tmp) / "weights.safetensors"
            output = Path(tmp) / "results.json"
            policy.save(weights, model)
            digest = sha256(model.read_bytes()).hexdigest()
            report = ev.evaluate(
                model, "hold", output, count=2, paired=True, system="Use both views"
            )
            self.assertEqual(report, json.loads(output.read_text()))
            self.assertEqual(
                report["summary"]["normal"],
                {"successes": 0, "trials": 2, "mean_reward": -1},
            )
            self.assertEqual({r["sha256"] for r in report["trials"]}, {digest})
            self.assertEqual(len({r["seed"] for r in report["trials"]}), 2)
            for row in report["trials"]:
                self.assertEqual(row["system"], "Use both views")
                self.assertEqual(row["active_steps"], 12)
                self.assertEqual(row["settle_steps"], 438)
                self.assertLess(row["reward"], 0)
                if row["condition"] != "normal":
                    self.assertEqual(row["before_max_delta_rad"], 0)
                    self.assertGreater(row["first_max_delta_rad"], 0)
                    self.assertGreater(row["after_mean_delta_rad"], 0)

    def test_generic_and_ordered_success_depend_on_actual_placement_and_lift_order(
        self,
    ):
        objects = [
            {
                "color": color,
                "success": True,
                "grasped_lift_3cm": True,
                "lifted_at_frame": step,
                "final_distance_m": 0.002,
            }
            for color, step in (("red", 185), ("blue", 36))
        ]
        metrics = {"objects": objects, "success": False, "lifted_in_order": False}
        self.assertTrue(rt._result("sort", metrics)["success"])
        self.assertTrue(rt._result("sort", metrics, ("blue", "red"))["success"])
        wrong = rt._result("sort", metrics, ("red", "blue"))
        self.assertFalse(wrong["success"])
        self.assertLess(wrong["reward"], 0)
        trial = rt.Trial("sort", {"colors": ["red", "blue"]}, 11, {}, "Sort")
        donor = rt.Trial("sort", {"colors": ["red", "blue"]}, 12, {}, "Sort")
        with (
            patch.object(rt.general_layouts, "scene", _Scene),
            patch.object(_Scene, "metrics", return_value=metrics),
            patch.object(ev, "_shift"),
        ):
            rows = {r["condition"]: r for r in ev.interventions(trial, donor, "System")}
        self.assertTrue(rows["normal"]["success"])
        self.assertFalse(rows["specified_order"]["success"])
        self.assertTrue(rows["reverse_order"]["success"])
        changed = rows["change_instruction"]
        self.assertEqual(changed["instruction"], rows["specified_order"]["instruction"])
        self.assertEqual(
            changed["new_instruction"], rows["reverse_order"]["instruction"]
        )
        self.assertEqual(changed["before_max_delta_rad"], 0)
        self.assertGreater(changed["first_max_delta_rad"], 0)
        self.assertTrue(changed["success"])
        objects[0]["success"] = False
        self.assertFalse(rt._result("sort", metrics, ("blue", "red"))["success"])
        self.assertFalse(rt._result("sort", metrics)["success"])

    def test_manifest_replays_exact_task_with_box_timing_and_ignores_beta_policy(self):
        source = {
            "group": "sort_boxes",
            "index": 52000,
            "seed": 147,
            "factor": "closer",
            "level": "strong",
            "task": {"items": [{}, {}]},
            "sha256": "old",
            "policy": "do-not-open",
        }
        with TemporaryDirectory() as tmp:
            manifest = Path(tmp) / "manifest.jsonl"
            manifest.write_text(json.dumps(source) + "\n")
            (entry,) = ev._manifest_rows(manifest, "sort_boxes", 52000, 1)
        self.assertNotIn("policy", entry)
        self.assertNotIn("sha256", entry)
        trial = rt.Trial("sort_boxes", entry["task"], entry["seed"], {}, "sort")
        with patch.object(rt.vla_boxes, "simulation", side_effect=_Scene) as scene:
            sim = trial.scene()
            scene.assert_called_once_with(
                dict(source["task"], behavior="sort_boxes"), 147
            )
            self.assertEqual(rt._timing(sim), (12, 30))


@unittest.skipUnless(
    find_spec("mujoco") and (ASSETS / "so101.xml").is_file(),
    "Requires MuJoCo and the pinned arm assets",
)
class PhysicsTests(unittest.TestCase):
    def test_all_groups_use_the_recorded_timing_and_shift_props_without_touching_arm(
        self,
    ):
        for group in (*rt.general_layouts.GROUPS, "sort_boxes"):
            trial = rt.Trial.sample(group, "guard", 246800, {}, "move")
            with self.subTest(group=group), trial.scene() as sim:
                steps, settle = rt._timing(sim)
                if group == "sort_boxes":
                    self.assertEqual(steps, len(sim.items) * 150)
                    self.assertEqual(settle, 30)
                else:
                    self.assertEqual(
                        steps, {"sort": 300, "sort_three": 450}.get(group, 150)
                    )
                    self.assertEqual(steps + settle, 450)
                old = sim.state.copy()
                xyz = sim.data.xpos.copy()
                ev._shift(sim)
                np.testing.assert_array_equal(old, sim.state)
                self.assertAlmostEqual(np.max(np.abs(sim.data.xpos - xyz)), ev._SHIFT_M)
                result = rt._result(group, sim.metrics())
                self.assertFalse(result["success"])
                self.assertLess(result["reward"], 0)
                json.dumps(result, allow_nan=False)
