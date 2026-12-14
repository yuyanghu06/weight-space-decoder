"""Check the two-camera training records against the physics timeline."""

import unittest
from hashlib import sha256
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

from weight_space_decoder import vla_data
from weight_space_decoder.general_layouts import scene, seed_for, task_for
from weight_space_decoder.so101 import ASSETS


class Replay:
    """A simple clock. Both images and the joints encode the current frame."""

    def __init__(self):
        self.commands = []

    @property
    def state(self):
        return np.full(6, len(self.commands))

    def step(self, action):
        self.commands.append(action)

    def metrics(self):
        return {"success": len(self.commands) == 35}

    def read(self, sim):
        frame = np.full((128, 128, 3), len(sim.commands), dtype=np.uint8)
        return frame, 255 - frame


class RecordTests(unittest.TestCase):
    def test_dense_images_precede_every_action_and_exclude_settling(self):
        sim = Replay()
        actions = np.arange(30 * 6).reshape(30, 6)
        data = vla_data.record(sim, sim, actions, 7, "lift", "test", dense=True, settle=5)
        np.testing.assert_array_equal(data["steps"], np.arange(30))
        np.testing.assert_array_equal(data["front"][:, 0, 0, 0], data["steps"])
        np.testing.assert_array_equal(data["wrist"][:, 0, 0, 0], 255 - data["steps"])
        np.testing.assert_array_equal(data["actions"], sim.commands[:30])
        self.assertTrue(data["success"])

    def test_both_images_and_state_precede_the_same_action(self):
        actions = np.arange(30 * 6).reshape(30, 6) / 137
        for index in (0, 13):
            sim = Replay()
            data = vla_data.record(sim, sim, actions, index, "pick", "test", settle=5)
            steps = [0, 10, 20] if not index else [0, 3, 13, 23]
            self.assertEqual(data["steps"].tolist(), steps)
            self.assertEqual(data["steps"].dtype, np.int32)
            for k, step in enumerate(steps):
                np.testing.assert_array_equal(data["front"][k], step)
                np.testing.assert_array_equal(data["wrist"][k], 255 - step)
                np.testing.assert_array_equal(data["state"][k], step)
            np.testing.assert_array_equal(data["initial"], data["state"][0])
            np.testing.assert_array_equal(data["actions"], actions)
            np.testing.assert_array_equal(sim.commands[:30], actions)
            np.testing.assert_array_equal(sim.commands[30:], np.tile(actions[-1], (5, 1)))
            self.assertTrue(data["success"])

    def test_initial_only_skips_replay_and_has_no_score(self):
        sim = Replay()
        actions = np.ones((150, 6))
        data = vla_data.record(
            sim, sim, actions, 7, "pick", "test", settle=300, initial_only=True
        )
        self.assertEqual(sim.commands, [])
        self.assertNotIn("success", data)
        self.assertEqual(data["steps"].tolist(), [0])
        self.assertEqual(data["front"].shape, (1, 128, 128, 3))
        np.testing.assert_array_equal(data["actions"], actions)


class DenseCacheTests(unittest.TestCase):
    def test_cache_keeps_aligned_projected_images_without_simulator_state(self):
        from weight_space_decoder import vla_cache

        def image_tokens(front, wrist):
            values = torch.from_numpy(np.stack([front, wrist], axis=1)[:, :, 0, 0, 0])
            return values.float()[:, :, None, None].expand(-1, -1, 64, vla_cache.VISION_WIDTH)

        sim = Replay()
        actions = np.arange(7 * 6).reshape(7, 6)
        ep = vla_data.record(sim, sim, actions, 5, "turn", "private details", dense=True)
        channels = 2 * torch.eye(vla_cache.VISION_WIDTH, 32)
        with (
            TemporaryDirectory() as tmp,
            patch.object(vla_cache, "FrozenEncoder") as encoder,
            patch.object(vla_data, "episodes", return_value=[(5, ep)]) as replay,
        ):
            root = Path(tmp)
            (root / "dense").mkdir()
            torch.save({"encoder": "old"}, root / "channels.pt")
            torch.save(
                {"encoder": vla_cache.SCHEMA, "channels": channels},
                root / "dense" / "channels.pt",
            )
            encoder.return_value.to.return_value.images.side_effect = image_tokens
            vla_cache.prepare_dense(root, ["rotate"], "guard", 5, 1, batch=3)
            replay.assert_called_once_with(
                "rotate", "guard", [5], dense=True, paired=False, reverse=False
            )
            path = root / "dense" / "features" / "rotate-guard-00005.pt"
            data = torch.load(path, weights_only=True)
            self.assertEqual(set(data), {
                "images", "steps", "actions", "command", "success", "channels_sha256", "encoder"
            })
            self.assertEqual(data["images"].shape, (7, 2, 64, 32))
            self.assertEqual(data["command"], "turn")
            self.assertEqual(data["encoder"], vla_cache.SCHEMA)
            self.assertFalse(data["success"])
            self.assertEqual(data["channels_sha256"], sha256(channels.numpy().tobytes()).hexdigest())
            torch.testing.assert_close(data["steps"], torch.arange(7))
            torch.testing.assert_close(data["actions"], torch.from_numpy(actions).float())
            torch.testing.assert_close(data["images"][:, 0, 0, 0], 2 * torch.arange(7).float())
            torch.testing.assert_close(data["images"][:, 1, 0, 0], 2 * (255 - torch.arange(7).float()))
            self.assertEqual(vla_cache._pending({5: path}, False, data["channels_sha256"]), [])
            with self.assertRaisesRegex(ValueError, "--paired"):
                vla_cache._pending({5: path}, True, data["channels_sha256"])
            with self.assertRaisesRegex(ValueError, "projection"):
                vla_cache._pending({5: path}, False, "different")


@unittest.skipUnless(
    find_spec("mujoco") and (ASSETS / "so101.xml").is_file(),
    "Requires local MuJoCo and SO-101 assets",
)
class CameraTests(unittest.TestCase):
    def test_paired_demos_replay_same_scene_from_reset_and_measure_each_order(self):
        class ClockCameras:
            def __init__(self, sim):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                pass

            def read(self, sim):
                return sim.frames % 256, 255 - sim.frames % 256

        with patch.object(vla_data, "Cameras", ClockCameras), patch.object(vla_data, "SIZE", 1):
            def replay(reverse):
                [(index, ep)] = vla_data.episodes(
                    "sort", "guard", [3], dense=True, paired=True, reverse=reverse
                )
                self.assertEqual(index, 3)
                self.assertTrue(ep["success"])
                np.testing.assert_array_equal(ep["front"][:, 0, 0, 0], np.arange(300) % 256)
                return ep

            forward, backward = replay(False), replay(True)
            self.assertEqual(forward["order"], backward["order"][::-1])
            np.testing.assert_array_equal(forward["state"][0], backward["state"][0])
            np.testing.assert_array_equal(forward["actions"][:150], backward["actions"][150:])
            np.testing.assert_array_equal(forward["actions"][150:], backward["actions"][:150])
            self.assertFalse(np.array_equal(forward["state"][20], backward["state"][20]))

    def test_reuse_matches_fresh_rendering_after_motion(self):
        import mujoco

        with (
            scene(task_for("ball", "train", 0), seed_for("ball", "train", 0)) as first,
            vla_data.Cameras(first) as cameras,
            scene(task_for("ball", "train", 1), seed_for("ball", "train", 1)) as sim,
        ):
            cameras.read(first)
            before = cameras.read(sim)
            for action in sim.expert_targets()[:40]:
                sim.step(action)
            time = sim.data.time
            positions = sim.data.qpos.copy()
            pair = cameras.read(sim)
            self.assertEqual(sim.data.time, time)
            np.testing.assert_array_equal(sim.data.qpos, positions)
            opts = mujoco.MjvOption()
            opts.geomgroup[3:] = 0
            with mujoco.Renderer(sim.model, 128, 128) as renderer:
                for i, name in enumerate(("front", "wrist_cam")):
                    renderer.update_scene(sim.data, camera=name, scene_option=opts)
                    self.assertEqual(pair[i].dtype, np.uint8)
                    self.assertFalse(np.array_equal(before[i], pair[i]))
                    np.testing.assert_array_equal(pair[i], renderer.render())

    def test_train_replays_cached_commands_and_resumes_without_rewriting(self):
        group = "sort"
        task = task_for(group, "train", 0)
        with TemporaryDirectory() as tmp, patch.object(vla_data, "LABELS", Path(tmp)):
            root = Path(tmp) / "episodes"
            # Label archive deliberately has no geometry features or fitted weights.
            actions = np.tile([0, -0.55, 0.45, 1.15, 0.049, 0.60], (300, 1))
            np.savez(Path(tmp) / "sort.npz", y=actions.reshape(2, 900), count=1)
            self.assertEqual(vla_data.collect(group, "train", 0, 1, root), 1)
            self.assertEqual(vla_data.collect(group, "train", 0, 1, root), 0)
            with np.load(root / "sort-train-00000.npz") as data:
                self.assertEqual(
                    set(data.files),
                    {"front", "wrist", "steps", "state", "initial", "actions",
                     "success", "command", "description"},
                )
                np.testing.assert_array_equal(data["actions"], actions)
                self.assertEqual(data["front"].shape, (30, 128, 128, 3))
                self.assertEqual(data["command"].item(), task["command"])
                self.assertEqual(data["description"].item(), task["capability_description"])
                self.assertFalse(data["success"].item())
