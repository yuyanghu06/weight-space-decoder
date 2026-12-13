import importlib.util
import json
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

from weight_space_decoder import desktop, generated_movement
from weight_space_decoder.desktop import (
    generate,
    measured_trace,
    simulate,
)
from weight_space_decoder.desktop_scene import scene_for
from weight_space_decoder.so101 import ASSETS, GOAL, START, SO101Sim, demonstration
from weight_space_decoder.synthetic_rollout import play
from weight_space_decoder.synthetic_scene import SyntheticScene


class DesktopTests(unittest.TestCase):
    @staticmethod
    def _weights():
        # A predictable generated policy. The first pan needs clipping, and
        # the second wrist view adds 0.1 radians to the remaining transfer.
        flat = torch.zeros(generated_movement.flat_size(feedback=True))
        weights = generated_movement.unpack(flat[None])
        for name, value in weights.items():
            if name.endswith("scale"):
                value.fill_(1.)
        weights["pickup.y_mean"][0, 0, 0] = 10.
        weights["transfer.mean"].fill_(.2)
        weights["feedback.weight"][0, -1] = .1
        return flat

    def test_only_the_prompt_conditions_the_saved_policy_even_if_the_scene_changes(self):
        prompt = "A model that can hold green toys."
        text = torch.zeros(1, 768)
        text[0, 0] = 1.
        weights = self._weights()
        task = dict(scene_for("Hold the green toy."), scene_id="toy-left")
        cases = [
            ("direct", task, 0.92, True),
            ("direct", dict(task, scored=False), 1.0, False),
            ("direct", task, 0.919, False),
            ("hold", None, 0.97, True),
            ("place", None, 1.0, True),
        ]
        for skill, setting, score, scored in cases:
            match = {
                "id": f"sim-{skill}" if setting is None else setting["scene_id"],
                "skill": skill,
                "task": setting,
                "similarity": score,
                "description": "A tabletop.",
                "matched_description": "A model description.",
            }
            with (
                self.subTest(skill=skill, similarity=score),
                TemporaryDirectory() as tmp,
                patch("weight_space_decoder.movement_text.embed_prompts", return_value=text) as encode,
                patch("weight_space_decoder.movement_generator.load_generator") as load,
                patch("weight_space_decoder.desktop_environments.find_scene") as select,
                patch("weight_space_decoder.movement.export_movement") as old_export,
            ):
                directory = Path(tmp)
                (directory / "prompt.txt").write_text(prompt)
                adapter = directory / "adapter.safetensors"

                def retrieve(vector):
                    # The file must already be complete before the scene is known.
                    self.assertTrue(torch.equal(generated_movement.load_policy(adapter), weights))
                    return match

                select.side_effect = retrieve
                model = load.return_value
                model.return_value = weights[None]
                result = generate(directory)
                encode.assert_called_once_with([prompt])
                checkpoint = Path(".runs/weightgen/generator.pt")
                load.assert_called_once_with(checkpoint)
                model.assert_called_once_with(text)
                select.assert_called_once_with(text)
                old_export.assert_not_called()
                self.assertTrue(torch.equal(generated_movement.load_policy(adapter), weights))
                self.assertEqual(result["checkpoint"], str(checkpoint))
                self.assertEqual(result["description"], prompt)
                self.assertEqual(result["scene_id"], match["id"])
                self.assertEqual(result["scene_description"], match["description"])
                self.assertEqual(result["matched_description"], match["matched_description"])
                self.assertEqual(result["similarity"], score)
                self.assertEqual(result["scored"], scored)
                self.assertEqual(result["model_kind"], "generated-movement-v2")
                self.assertNotIn("direction", result)
                self.assertNotIn("late", result)
                self.assertEqual(result["skill"], "direct")
                self.assertEqual(result["bytes"], adapter.stat().st_size)
                self.assertEqual(result["planned_steps"], 150)
                self.assertEqual(result["simulation_steps"], 450)
                self.assertEqual(result["task"]["destination"], "tray" if skill == "place" else "hold")

    def test_missing_or_incompatible_generator_does_not_fall_back_to_old_weights(self):
        with (
            TemporaryDirectory() as tmp,
            patch("weight_space_decoder.movement_text.embed_prompts", return_value=torch.ones(1, 768)),
            patch("weight_space_decoder.desktop_environments.find_scene") as select,
            patch("weight_space_decoder.movement_generator.load_generator") as load,
            patch("weight_space_decoder.movement.export_movement") as old_export,
        ):
            directory = Path(tmp)
            (directory / "prompt.txt").write_text("Hold the red cube.")
            load.side_effect = FileNotFoundError
            with self.assertRaises(FileNotFoundError):
                generate(directory)
            load.side_effect = None
            load.return_value.feedback = None
            with self.assertRaisesRegex(ValueError, "feedback"):
                generate(directory)
            select.assert_not_called()
            old_export.assert_not_called()
            self.assertFalse((directory / "adapter.safetensors").exists())

    def test_generated_policy_uses_both_wrist_views_for_holds_and_transfers(self):
        for prompt in ("Hold the green toy.", "Put the red cube in the right tray."):
            with (
                self.subTest(prompt=prompt),
                TemporaryDirectory() as tmp,
                patch("weight_space_decoder.desktop_environments.simulation") as scene,
                patch("weight_space_decoder.movement.load_movement") as old_load,
                patch.object(desktop, "measured_trace") as replay,
            ):
                directory = Path(tmp)
                metadata = dict(id="321", skill="direct", model_kind="generated-movement-v2",
                                task=scene_for(prompt), scored=True)
                (directory / "generate.json").write_text(json.dumps(metadata))
                generated_movement.save_policy(self._weights(), directory / "adapter.safetensors")
                sim = scene.return_value.__enter__.return_value
                sim.state = np.zeros(6)
                sim.object_xyz = np.zeros(3)
                sim.metrics.return_value = {"success": True}
                observed = []

                def wrist_image():
                    observed.append(sim.step.call_count)
                    # Only the second image activates the policy's feedback weight.
                    return np.full((256, 256, 3), 255 if sim.step.call_count == 88 else 0, dtype=np.uint8)

                sim.wrist_image.side_effect = wrist_image
                self.assertIs(simulate(directory), replay.return_value)
                old_load.assert_not_called()
                record = json.loads((directory / "targets.json").read_text())
                self.assertEqual(record["model_kind"], metadata["model_kind"])
                self.assertEqual(observed, [0, 88])
                self.assertEqual(record["wrist_frames"], observed)
                self.assertEqual(record["clipped_joint_values"], 1)
                targets = np.array(record["targets_rad"])
                self.assertEqual(targets.shape, (450, 6))
                np.testing.assert_array_equal(targets, [call.args[0] for call in sim.step.call_args_list])
                self.assertAlmostEqual(targets[0, 0], desktop.LIMITS[0][1])
                np.testing.assert_allclose(targets[62:89], .2)
                np.testing.assert_allclose(targets[100:, 0], .3)
                np.testing.assert_allclose(targets[100:, 1:], .2)

    def test_invalid_generated_policy_cannot_be_replayed_as_an_older_model(self):
        with (
            TemporaryDirectory() as tmp,
            patch("weight_space_decoder.movement.load_movement") as old_load,
            patch.object(desktop, "_legacy_record") as legacy,
        ):
            directory = Path(tmp)
            metadata = dict(id="321", skill="direct", model_kind="generated-movement-v2",
                            task=scene_for("Hold the green toy."), scored=True)
            (directory / "generate.json").write_text(json.dumps(metadata))
            adapter = directory / "adapter.safetensors"
            generated_movement.save_policy(self._weights()[:generated_movement.flat_size()], adapter)
            with self.assertRaisesRegex(ValueError, "wrist correction"):
                simulate(directory)
            adapter.write_bytes(b"invalid policy")
            with self.assertRaisesRegex(ValueError, "Invalid generated movement"):
                simulate(directory)
            old_load.assert_not_called()
            legacy.assert_not_called()

    def test_movement_v1_replay_refines_only_after_88_commands_if_enabled(self):
        task = scene_for("Put the red cube in the right tray.")
        path = np.zeros((150, 6))
        path[:2, 0] = 10  # Verify the same clipping for prediction and replay.
        refined = np.full_like(path, .2)
        refined[88, 0] = -10
        path[-1] = .1
        refined[-1] = .3
        for late in (False, True):
            metadata = dict(id="321", skill="direct", model_kind="movement-v1", direction=int(late),
                            late=late, task=task if late else scene_for("Hold the green toy."), scored=True)
            with (
                self.subTest(late=late),
                TemporaryDirectory() as tmp,
                patch("weight_space_decoder.desktop_environments.simulation") as scene,
                patch("weight_space_decoder.movement.load_movement") as load,
                patch.object(desktop, "measured_trace") as replay,
            ):
                directory = Path(tmp)
                (directory / "generate.json").write_text(json.dumps(metadata))
                sim = scene.return_value.__enter__.return_value
                sim.state = np.zeros(6)
                sim.object_xyz = np.zeros(3)
                sim.metrics.return_value = {"success": True}
                sim.wrist_image.side_effect = lambda: sim.step.call_count
                model = load.return_value
                model.direction, model.late = int(late), late
                model.plan.return_value = path
                model.adjust.return_value = refined
                trace = simulate(directory)
                load.assert_called_once_with(directory / "adapter.safetensors")
                model.plan.assert_called_once_with(sim.state, 0)
                if late:
                    model.adjust.assert_called_once()
                    correction_path, state, frame = model.adjust.call_args.args
                    np.testing.assert_array_equal(correction_path, np.clip(path, *np.array(desktop.LIMITS).T))
                    self.assertIs(state, sim.state)
                    self.assertEqual(frame, 88)
                else:
                    model.adjust.assert_not_called()
                self.assertIs(trace, replay.return_value)
                record = json.loads((directory / "targets.json").read_text())
                replay.assert_called_once_with(record | {"joint_names": desktop.JOINTS}, "direct")
                self.assertEqual(record["wrist_frames"], [0, 88] if late else [0])
                self.assertEqual(sim.wrist_image.call_count, len(record["wrist_frames"]))
                self.assertEqual(sim.step.call_count, 450)
                self.assertEqual(record["clipped_joint_values"], 3 if late else 2)
                targets = np.array(record["targets_rad"])
                np.testing.assert_array_equal(targets[:2, 0], desktop.LIMITS[0][1])
                np.testing.assert_array_equal(targets[2:88], 0)
                self.assertEqual(targets[88, 0], desktop.LIMITS[0][0] if late else 0)
                np.testing.assert_array_equal(targets[89:149], .2 if late else 0)
                np.testing.assert_array_equal(targets[149:], .3 if late else .1)

    def test_downloaded_movement_must_match_the_direction_of_the_run(self):
        with TemporaryDirectory() as tmp, patch("weight_space_decoder.movement.load_movement") as load:
            metadata = dict(model_kind="movement-v1", direction=-1, late=True)
            directory = Path(tmp)
            (directory / "generate.json").write_text(json.dumps(metadata))
            load.return_value.direction = 1
            with self.assertRaisesRegex(ValueError, "do not match"):
                simulate(directory)

    @unittest.skipUnless(
        importlib.util.find_spec("mujoco") and (ASSETS / "so101.xml").exists(),
        "Needs the pinned MuJoCo arm",
    )
    def test_prediction_and_replay_load_the_same_known_scene(self):
        task = dict(
            scene_for("Hold the green toy."), scene_id="toy-left", start_pan=-0.12
        )

        with (
            TemporaryDirectory() as tmp,
            patch(
                "weight_space_decoder.desktop_environments.simulation",
                side_effect=SyntheticScene,
            ) as load,
            patch("weight_space_decoder.policy.Profile.load"),
            patch("weight_space_decoder.policy.SO101Policy"),
            patch.object(SyntheticScene, "wrist_image", return_value=np.zeros((256, 256, 3), dtype=np.uint8)),
            patch("weight_space_decoder.synthetic_rollout.observe", side_effect=self._direct_prediction) as predict,
        ):
            directory = Path(tmp)
            metadata = {
                "id": "123",
                "skill": "direct",
                "task": task,
                "scored": False,
            }
            (directory / "generate.json").write_text(json.dumps(metadata))
            trace = simulate(directory)
            record = json.loads((directory / "targets.json").read_text())
            self._assert_desktop_motion(record, trace)
            self.assertEqual(predict.call_count, 9)
            self.assertTrue(all(call.args[1] == task["command"] for call in predict.call_args_list))
            self.assertIsNone(trace["success"])
            self.assertFalse(record["scored"])
            self.assertEqual(record["task"], task)
            self.assertEqual(load.call_count, 2)
            for call in load.call_args_list:
                self.assertEqual(call.args, (task, record["seed"]))
            self.assertEqual(trace["scene"]["object"], "toy")

    @staticmethod
    def _direct_prediction(runner, command, states, wrist, noise):
        targets = states.clone()
        targets[:, 0] += 0.04
        return None, targets[:, None, None, :].expand(-1, noise.size(1), 50, -1)

    def _assert_desktop_motion(self, record, trace):
        self.assertEqual(len(record["targets_rad"]), 450)
        self.assertEqual(len({tuple(action) for action in record["targets_rad"][::50]}), 9)
        self.assertEqual(record["fps"], 30)
        self.assertEqual(trace["fps"], 30)
        self.assertEqual(len(trace["frames"]), 451)
        self.assertNotEqual(trace["frames"][0]["gripper"], trace["frames"][-1]["gripper"])

    @unittest.skipUnless(
        importlib.util.find_spec("mujoco") and (ASSETS / "so101.xml").exists(),
        "Needs the pinned MuJoCo arm",
    )
    def test_canonical_desktop_simulation_predicts_nine_fresh_action_chunks(self):
        def predict(images, state, command):
            self.assertIn("wrist", images)
            targets = np.array(state)
            targets[0] += 0.04
            return np.tile(targets, (50, 1))

        with (
            TemporaryDirectory() as tmp,
            patch("weight_space_decoder.policy.Profile.load"),
            patch("weight_space_decoder.policy.SO101Policy") as policy,
            patch.object(SO101Sim, "images", return_value={"wrist": np.zeros((256, 256, 3), dtype=np.uint8)}),
        ):
            runner = policy.return_value
            runner.profile.fps = 30
            runner.policy.config.chunk_size = 50
            runner.predict.side_effect = predict
            directory = Path(tmp)
            for skill in ("hold", "place"):
                with self.subTest(skill=skill):
                    runner.predict.reset_mock()
                    metadata = {"id": "123", "skill": skill, "scored": True}
                    (directory / "generate.json").write_text(json.dumps(metadata))
                    trace = simulate(directory)
                    record = json.loads((directory / "targets.json").read_text())
                    self._assert_desktop_motion(record, trace)
                    self.assertEqual(runner.predict.call_count, 9)
                    self.assertEqual(trace["scene"]["destination"], "hold" if skill == "hold" else "tray")

    @unittest.skipUnless(
        importlib.util.find_spec("mujoco") and (ASSETS / "so101.xml").exists(),
        "Needs the pinned MuJoCo arm",
    )
    def test_benchmark_still_defaults_to_three_predictions(self):
        task = scene_for("Hold the green toy.")
        with (
            SyntheticScene(task, 9020304) as sim,
            patch.object(SyntheticScene, "wrist_image", return_value=np.zeros((256, 256, 3), dtype=np.uint8)),
            patch("weight_space_decoder.synthetic_rollout.observe", side_effect=self._direct_prediction) as predict,
        ):
            (record,) = play(object(), task, [sim])
            self.assertEqual(sim.fps, 30)
        self.assertEqual(predict.call_count, 3)
        for field in ("targets_rad", "states_rad", "object_xyz"):
            self.assertEqual(len(record[field]), 150)

    @unittest.skipUnless(
        importlib.util.find_spec("mujoco") and (ASSETS / "so101.xml").exists(),
        "Needs the pinned MuJoCo arm",
    )
    def test_trace_uses_measured_poses_and_task_specific_scoring(self):
        record = dict(demonstration(), clipped_joint_values=0)
        trace = measured_trace(record, "place")
        self.assertEqual(trace["fps"], 30)
        self.assertEqual(len(trace["frames"]), 151)
        self.assertEqual(len(trace["frames"][0]["gripper"]), 7)
        np.testing.assert_allclose(trace["frames"][0]["block"][:3], START)
        np.testing.assert_allclose(trace["frames"][0]["slot"][:2], GOAL)
        np.testing.assert_allclose(
            trace["frames"][-1]["block"][:3], record["metrics"]["cube_xyz_m"]
        )
        self.assertTrue(trace["success"])
        self.assertIsNone(
            measured_trace(dict(record, scored=False), "place")["success"]
        )
        self.assertEqual(trace["scene"]["destination"], "tray")
        self.assertEqual(len(trace["scene"]["parts"]), 6)
        held = measured_trace(record, "hold")
        self.assertFalse(held["success"])
        self.assertEqual([p["body"] for p in held["scene"]["parts"]], ["block"])

    @unittest.skipUnless(
        importlib.util.find_spec("mujoco") and (ASSETS / "so101.xml").exists(),
        "Needs the pinned MuJoCo arm",
    )
    def test_custom_scene_replay_uses_saved_layout_and_local_geometry(self):
        def stationary(prompt, seed):
            task = scene_for(prompt)
            with SyntheticScene(task, seed) as sim:
                targets = [sim.state.tolist()] * 150
                for action in targets:
                    sim.step(action)
                record = {
                    "task": task,
                    "seed": seed,
                    "targets_rad": targets,
                    "metrics": sim.metrics(),
                    "clipped_joint_values": 0,
                }
            trace = measured_trace(record, "direct")
            self.assertEqual(
                trace["frames"][0]["block"][:3], record["metrics"]["start_xyz_m"]
            )
            self.assertEqual(
                trace["frames"][-1]["block"][:3], record["metrics"]["object_xyz_m"]
            )
            return trace

        prompt = "Place the yellow block beside the green cup."
        first = stationary(prompt, 9020304)
        second = stationary(prompt, 9020305)
        self.assertNotEqual(first["frames"][0]["block"], second["frames"][0]["block"])
        self.assertEqual(first["scene"]["destination"], "cup")
        self.assertIsNone(first["success"])
        self.assertEqual(first["scene"]["parts"][1]["type"], "cylinder")
        self.assertEqual(first["scene"]["parts"][0]["size"], [0.017, 0.012, 0.012])
        hold = stationary("Hold the blue screwdriver.", 9020306)
        self.assertFalse(hold["success"])
        self.assertNotIn("slot", hold["frames"][0])
        shaft = hold["scene"]["parts"][1]
        self.assertEqual(shaft["type"], "capsule")
        self.assertEqual(shaft["pos"], [0.034, 0, -0.006])
        np.testing.assert_allclose(shaft["quat"], np.sqrt(0.5) * np.array([1, 0, 1, 0]))


class SavedAdapterTests(unittest.TestCase):
    @staticmethod
    def prepare(root):
        run = root / "123"
        run.mkdir()
        task = dict(scene_for("Hold the green toy."), scene_id="green-toy-left")
        metadata = {
            "id": "123",
            "skill": "direct",
            "scene_id": task["scene_id"],
            "task": task,
            "scored": True,
        }
        (run / "generate.json").write_text(json.dumps(metadata))
        (run / "adapter.safetensors").write_bytes(b"matching adapter bytes")
        (run / "simulate.json").write_text("original trace")
        (run / "targets.json").write_text("original targets")
        return run, metadata

    def test_check_saved_reuses_its_scene_and_keeps_each_run_separate(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            run, metadata = self.prepare(root)
            source = run / "adapter.safetensors"
            supplied = root / "chosen downloaded model.safetensors"
            supplied.write_bytes(source.read_bytes())
            trace = {"success": True, "fps": 30, "liftCm": 4.1}

            def simulate_saved(directory):
                self.assertNotEqual(directory, run.resolve())
                self.assertEqual(
                    json.loads((directory / "generate.json").read_text()), metadata
                )
                self.assertEqual(
                    (directory / "adapter.safetensors").read_bytes(),
                    supplied.read_bytes(),
                )
                (directory / "targets.json").write_text(
                    json.dumps({"targets_rad": [[0] * 6] * 450})
                )
                return trace

            with (
                patch.object(desktop, "DESKTOP_ROOT", root),
                patch.object(desktop, "simulate", side_effect=simulate_saved) as simulate,
            ):
                first = desktop.check_saved("123", supplied)
                second = desktop.check_saved("123", supplied)

            self.assertEqual(simulate.call_count, 2)
            for result in (first, second):
                self.assertEqual(result["run_id"], "123")
                self.assertEqual(result["scene_id"], "green-toy-left")
                self.assertEqual(result["outcome"], "success")
                self.assertEqual(result["fps"], 30)
                self.assertEqual(result["steps"], 450)
                self.assertEqual(result["peak_lift_cm"], 4.1)
                trace_path = Path(result["trace_path"])
                self.assertTrue(trace_path.is_relative_to(root.resolve() / "checks"))
                self.assertEqual(json.loads(trace_path.read_text()), trace)
                self.assertEqual(Path(result["targets_path"]).parent, trace_path.parent)
            self.assertNotEqual(first["trace_path"], second["trace_path"])
            self.assertNotEqual(first["targets_path"], second["targets_path"])
            self.assertEqual((run / "simulate.json").read_text(), "original trace")
            self.assertEqual((run / "targets.json").read_text(), "original targets")
            self.assertEqual(supplied.read_bytes(), source.read_bytes())

    def test_check_saved_rejects_unmatched_weights_and_invalid_inputs(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.prepare(root)
            supplied = root / "wrong.safetensors"
            supplied.write_bytes(b"some other weights")
            with (
                patch.object(desktop, "DESKTOP_ROOT", root),
                patch.object(desktop, "simulate") as simulate,
            ):
                for run_id, path in (
                    ("123", supplied),
                    ("../123", supplied),
                    ("１２３", supplied),
                    ("123", Path("relative.safetensors")),
                ):
                    with self.subTest(run_id=run_id, path=path):
                        with self.assertRaises(ValueError):
                            desktop.check_saved(run_id, path)
                simulate.assert_not_called()

    def test_check_saved_cli_rejects_non_numeric_id(self):
        process = subprocess.run(
            [
                sys.executable, "-m", "weight_space_decoder.desktop",
                "check-saved", "../123", "/unused.safetensors",
            ],
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(process.returncode, 0)
        self.assertRegex(process.stderr, r"(?i)(numeric|digits)")
        self.assertNotIn("Traceback", process.stderr)


if __name__ == "__main__":
    unittest.main()
