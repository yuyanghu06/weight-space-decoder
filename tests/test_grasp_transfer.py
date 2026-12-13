"""Check the training split, radian turn cue, and camera cut-off for transfer."""

from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from weight_space_decoder import grasp_transfer as transfer, synthetic_rollout


class TransferFitTests(unittest.TestCase):
    def test_train_uses_only_fit_command_arrays(self):
        groups = {"fit": {"family": ["left", "hold", "right"]},
                  "tune": {"family": ["tune"]}, "diagnostic": {"family": ["diagnostic"]}}
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            accepted = root / "accepted.jsonl"
            accepted.write_text("".join(json.dumps({"id": name, "split": "train"}) + "\n"
                                        for group in groups.values() for name in group["family"]))
            episodes = root / "episodes"
            expected = sha256()
            for label, name in zip((-1, 0, 1), groups["fit"]["family"], strict=True):
                folder = episodes / name
                folder.mkdir(parents=True)
                for i in range(2):
                    commands = np.zeros((150, 6), dtype=np.float32)
                    commands[32, :4] = i * .1
                    commands[61] = i * .2
                    commands[62:, 1] = label * .4 + i * .05
                    commands[89:100, 0] = label * .4
                    path = folder / f"{i:03d}.npz"
                    np.savez(path, targets_rad=commands, success=True, seed=1 + i)
                    expected.update(f"{name}/{path.name}".encode())
                    expected.update(commands.tobytes())
            for name in ("tune", "diagnostic"):
                folder = episodes / name
                folder.mkdir()
                (folder / "000.npz").write_bytes(b"must never be opened")

            output = root / "transfer.pt"
            with (patch.object(transfer, "partition", return_value=groups),
                  patch.object(transfer, "RECORDINGS", 2)):
                self.assertEqual(transfer.train(accepted, episodes, output), {-1: 2, 0: 2, 1: 2})
            saved = torch.load(output, weights_only=True, map_location="cpu")
            self.assertEqual(saved["groups"], groups)
            self.assertEqual(saved["fit_sha256"], expected.hexdigest())
            self.assertEqual(saved["accepted_sha256"], sha256(accepted.read_bytes()).hexdigest())
            pickup = torch.zeros(3, 62, 6)
            pickup[:, 32, :4] = .05
            pickup[:, 61] = .1
            tail = transfer.predict(saved["models"], pickup, torch.tensor([-.4, 0., .4]))
            self.assertEqual(tail.shape, (3, 88, 6))
            torch.testing.assert_close(tail[:, :, 1], torch.tensor([-.375, .025, .425], dtype=torch.double)
                                       .unsqueeze(1).expand(-1, 88))
            torch.testing.assert_close(tail[:, 27:38, 0],
                                       torch.tensor([-.4, 0., .4], dtype=torch.double).unsqueeze(1).expand(-1, 11))

    def test_rejects_nontraining_manifest(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            accepted = root / "accepted.jsonl"
            accepted.write_text(json.dumps({"id": "holdout", "split": "test", "group": "grasp"}) + "\n")
            with self.assertRaisesRegex(ValueError, "Expected a training skill ID"):
                transfer.train(accepted, root / "episodes", root / "transfer.pt")

    def test_direction_threshold_uses_radians(self):
        rads = torch.deg2rad(torch.tensor([-16., -14., 0., 14., 16.], dtype=torch.double))
        self.assertEqual(transfer.direction(rads).tolist(), [-1, 0, 0, 0, 1])
        self.assertEqual(transfer.direction(torch.tensor([-.25, .25], dtype=torch.double)).tolist(), [-1, 1])


class Scene:
    """Fail if a transfer method ever asks for a state or image after frame 50."""

    def __init__(self, seed):
        self.observations = []
        self.completed = []
        self.reset_episode(seed)

    def reset_episode(self, seed):
        self.seed = seed
        self.actions = []
        self._state = np.zeros(6)

    @property
    def state(self):
        assert len(self.actions) <= 50, "transfer read a later state"
        return self._state

    def wrist_image(self):
        frame = len(self.actions)
        assert frame <= 50, "transfer read a later camera image"
        self.observations.append(frame)
        return np.full((2, 2, 3), frame, dtype=np.uint8)

    def step(self, action):
        self._state = np.asarray(action).copy()
        self.actions.append(self._state)

    def metrics(self):
        if len(self.actions) == 150:
            self.completed.append(np.stack(self.actions))
        return {"frames": len(self.actions), "start_xyz_m": [self.seed, 0, 0],
                "goal_xy_m": [1, 0], "success": False}


class TransferCompareTests(unittest.TestCase):
    def test_transfer_reads_only_initial_and_frame_fifty_observations(self):
        scenes = [Scene(11), Scene(12)]
        task = {"id": "cube", "command": "Put the cube in the box on the arm's right."}
        pickup = torch.zeros(2, 62, 6, dtype=torch.double)
        pickup[:, :, 2] = torch.arange(62, dtype=torch.double) / 100
        models = {
            key: dict(center=torch.zeros(10, dtype=torch.double), scale=torch.ones(10, dtype=torch.double),
                      mean=torch.tensor([key * .4, 0, 0, 0, 0, .2], dtype=torch.double).repeat(88),
                      coefficients=torch.zeros((10, 88 * 6), dtype=torch.double))
            for key in (-1, 0, 1)
        }
        streams = [torch.Generator().manual_seed(seed) for seed in synthetic_rollout.DRAW_SEEDS]
        synthetic_rollout._noise(streams)
        expected_noise = synthetic_rollout._noise(streams)

        def camera_inputs(states, images):
            torch.testing.assert_close(states, torch.zeros(2, 6))
            self.assertEqual(images[:, 0, 0, 0].tolist(), [0, 0])
            return states

        def estimate(runner, command, states, images, noise):
            self.assertEqual(command, task["command"])
            self.assertEqual(images[:, 0, 0, 0].tolist(), [50, 50])
            torch.testing.assert_close(states[:, 2], torch.full((2,), .49))
            torch.testing.assert_close(noise, expected_noise.expand(2, -1, -1, -1))
            draws = torch.zeros((2, len(synthetic_rollout.DRAW_SEEDS), 50, 6))
            draws[:, :, :39, 0] = 1.0  # These commands must not decide the turn.
            draws[0, :, 39:, 0] = -.4
            draws[1, :, 39:, 0] = .1
            return None, draws

        raw_metrics = [s.metrics() for s in scenes]
        with (
            patch.object(synthetic_rollout, "play", return_value=[{"metrics": m} for m in raw_metrics]) as raw,
            patch("weight_space_decoder.grasp_camera.camera_inputs", side_effect=camera_inputs) as camera,
            patch("weight_space_decoder.synthetic_fit.observe", side_effect=estimate) as observation,
        ):
            result = transfer.compare(None, task, scenes, lambda _: pickup, models)
        raw.assert_called_once_with(None, task, scenes)
        camera.assert_called_once()
        observation.assert_called_once()
        self.assertEqual(result["seeds"], [11, 12])
        self.assertEqual(result["direction"], [-1, 0])
        self.assertEqual(result["command_direction"], 1)
        self.assertEqual(list(result["methods"]), ["raw", "transfer", "command", "reverse"])
        for scene, turns in zip(scenes, ((-.4, .4, .4), (0., .4, 0.)), strict=True):
            self.assertEqual(scene.observations, [0, 50])
            self.assertEqual(len(scene.completed), 3)
            for actions, turn in zip(scene.completed, turns, strict=True):
                self.assertEqual(actions.shape, (150, 6))
                np.testing.assert_array_equal(actions[:62], pickup[0].numpy())
                np.testing.assert_array_equal(actions[62:, 0], np.full(88, turn))


if __name__ == "__main__":
    unittest.main()
