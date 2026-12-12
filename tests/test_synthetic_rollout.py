"""Test paired SO-101 evaluations, including camera feedback and independent merges."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from weight_space_decoder import synthetic_rollout as sr
from weight_space_decoder.adapters import AdapterSchema, LayerSpec, save_adapter


class FakeScene:
    def __init__(self, task, seed):
        self.reset_episode(seed)

    def reset_episode(self, seed):
        self.seed = seed
        self.state = np.zeros(6)
        self.object_xyz = np.zeros(3)
        self.frame = 0

    def wrist_image(self):
        return np.full((2, 2, 3), self.frame, dtype=np.uint8)

    def expert_targets(self):
        # References stay separate from the observed state and image.
        return np.zeros((150, 6))

    def step(self, action):
        self.frame += 1
        self.state = action.copy()

    def metrics(self):
        return {"success": bool(self.state[0] > 0.5), "frames": self.frame}

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass


class RolloutTests(unittest.TestCase):
    def test_same_initial_inputs_fresh_feedback_and_no_weight_accumulation(self):
        schema = AdapterSchema("fake", "revision", (LayerSpec("proj", 1, 1, 1),))
        policy = torch.nn.Module()
        policy.proj = torch.nn.Linear(1, 1, bias=False)
        policy.proj.weight.data.fill_(0.1)
        runner = SimpleNamespace(policy=policy)
        calls = []

        def observe(runner, command, state, wrist, noise):
            calls.append((command, state.clone(), wrist.clone(), noise.clone()))
            pred = torch.zeros(len(state), 8, 50, 6)
            pred[..., 0] = runner.policy.proj.weight.item()
            pred[:, :, -1, 1] = 10
            return None, pred

        with TemporaryDirectory() as temp:
            root = Path(temp)
            tasks = root / "tasks.jsonl"
            task = {
                "id": "tray",
                "group": "place-in-container",
                "command": "Move it.",
                "split": "test",
            }
            tasks.write_text(
                json.dumps(task)
                + "\n"
                + json.dumps({**task, "id": "other", "split": "train"})
                + "\n"
            )
            profile = root / "profile.json"
            sr.Profile(("wrist",), "radians", [0] * 6, [1] * 6, [0] * 6, [1] * 6).save(
                profile
            )
            for method, value in (("first", 0.6), ("second", 0.2)):
                folder = root / "adapters" / method
                folder.mkdir(parents=True)
                save_adapter(
                    folder / "tray.safetensors",
                    {"proj": (torch.ones(1, 1), torch.tensor([[value]]))},
                    schema=schema,
                )
            with (
                patch.object(sr, "smolvla_schema", return_value=schema),
                patch.object(sr, "SyntheticScene", FakeScene),
                patch.object(sr, "observe", observe),
                patch.object(sr, "SO101Policy", return_value=runner),
            ):
                result = sr.evaluate(
                    tasks, root / "adapters", root / "out", 3, "test", "cpu", profile
                )
                self.assertEqual(result["methods"]["first"]["successes"], 3)
                self.assertEqual(result["methods"]["second"]["successes"], 0)
                self.assertEqual(result["methods"]["second"]["clipped_joint_values"], 9)
                self.assertAlmostEqual(
                    result["methods"]["second"]["path_mse_rad2"],
                    (0.3**2 + sr.HIGH[1] ** 2 / 50) / 6,
                )
                self.assertEqual(len(result["trials"]), 6)
                self.assertEqual(
                    [r["seed"] for r in result["trials"]],
                    [9000000, 9000001, 9000002] * 2,
                )
                for index, (command, state, wrist, noise) in enumerate(calls):
                    self.assertEqual(command, "Move it.")
                    self.assertEqual(wrist[:, 0, 0, 0].tolist(), [50 * (index % 3)] * 3)
                    expected = 0.0 if index % 3 == 0 else (0.7 if index < 3 else 0.3)
                    torch.testing.assert_close(state[:, 0], torch.full((3,), expected))
                    torch.testing.assert_close(noise, calls[index % 3][3])
                    torch.testing.assert_close(noise[0], noise[2])
                self.assertFalse(torch.equal(calls[0][3], calls[1][3]))
                trace = json.loads((root / "out" / "second" / "tray.json").read_text())
                self.assertEqual(len(trace["records"][0]["targets_rad"]), 150)
                self.assertEqual(trace["records"][0]["metrics"]["frames"], 150)
                (root / "adapters" / "second" / "tray.safetensors").unlink()
                with self.assertRaises(FileNotFoundError):
                    sr.evaluate(
                        tasks,
                        root / "adapters",
                        root / "incomplete",
                        3,
                        "test",
                        "cpu",
                        profile,
                    )
                self.assertFalse((root / "incomplete").exists())


if __name__ == "__main__":
    unittest.main()
