"""Check time alignment, ridge correction and movement scoring without a model download."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch
from safetensors.torch import load_file

from weight_space_decoder import synthetic_fit as sf
from weight_space_decoder.adapters import load_adapter, save_adapter
from weight_space_decoder.smolvla import smolvla_schema


def episode(path, seed, success=True):
    state = np.arange(150 * 6, dtype=np.float32).reshape(150, 6) / 900
    images = np.broadcast_to(
        np.array([1, 2, 3], dtype=np.uint8)[:, None, None, None], (3, 256, 256, 3)
    )
    np.savez_compressed(
        path,
        seed=seed,
        success=success,
        states_rad=state,
        targets_rad=state + 1,
        wrist=images,
    )


class SpecialistTests(unittest.TestCase):
    def test_pre_action_states_and_camera_frames(self):
        with TemporaryDirectory() as folder:
            a, b = Path(folder) / "a.npz", Path(folder) / "b.npz"
            episode(a, 1)
            episode(b, 2)
            state, target, wrist, seeds = sf.read_episodes([a, b])
            self.assertEqual(seeds, [1, 2])
            self.assertEqual(wrist[:, 0, 0, 0].tolist(), [1, 2, 3] * 2)
            self.assertEqual(target.shape, (6, 50, 6))
            torch.testing.assert_close(state, target[:, 0].float() - 1)
            episode(b, 1)
            with self.assertRaisesRegex(ValueError, "unique seeds"):
                sf.read_episodes([a, b])
            episode(b, 2, False)
            with self.assertRaisesRegex(ValueError, "Failed demonstration"):
                sf.read_episodes([a, b])

    def test_absolute_loss_and_gradient_match_direct_predictions(self):
        rng = torch.Generator().manual_seed(71)
        x = torch.randn(3, 2, 50, 720, generator=rng)
        pred = torch.randn(3, 2, 50, 6, generator=rng)
        target = torch.randn(3, 50, 6, generator=rng)
        std = torch.linspace(0.03, 0.33, 6, dtype=torch.double)
        stats = sf.empty_stats()
        for batch in [slice(0, 2), slice(2, 3)]:
            sf.accumulate(
                stats, x[batch].flatten(0, 1), pred[batch], target[batch], std
            )
        self.assertEqual(stats["count"].item(), 300)
        teacher = torch.randn(32, 720, generator=rng).double() * 0.05
        update = torch.randn(
            32, 720, generator=rng, dtype=torch.double, requires_grad=True
        )
        cached = sf.angle_mse(stats, update, teacher, std)
        direct = (
            (
                pred.double()
                - target[:, None]
                - (x.double() @ (update - teacher)[:6].T) * std
            )
            .square()
            .mean()
        )
        torch.testing.assert_close(cached, direct, atol=1e-10, rtol=1e-10)
        torch.testing.assert_close(
            torch.autograd.grad(cached, update)[0],
            torch.autograd.grad(direct, update)[0],
            atol=1e-10,
            rtol=1e-10,
        )

    def test_fit_preserves_other_layers_and_resumes_verified_rows(self):
        schema = smolvla_schema(16, full=True)
        with TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "source.safetensors"
            factors = {
                l.name: (torch.zeros(l.a_shape), torch.zeros(l.b_shape))
                for l in schema.layers
            }
            save_adapter(source, factors, schema=schema)
            profile = root / "profile.json"
            sf.Profile(("wrist",), "radians", [0] * 6, [1] * 6, [0] * 6, [1] * 6).save(
                profile
            )
            path = root / "task"
            path.mkdir()
            episode(path / "000.npz", 999)
            tasks = root / "tasks.jsonl"
            task = {
                "id": "task",
                "split": "train",
                "command": "Lift.",
                "capability_description": "Hold a toy.",
            }
            tasks.write_text(json.dumps(task) + "\n")
            out = root / "output"
            inputs = (tasks, root, out, source, profile, 2, 2, "cpu")
            calls = []

            def observe(runner, command, states, images, noise):
                calls.append((command, len(states)))
                x = torch.zeros(len(states) * 2, 50, 720)
                x[:, :, 0] = 1
                return x, torch.zeros(len(states), 2, 50, 6)

            with patch.object(sf, "SO101Policy"), patch.object(sf, "observe", observe):
                sf.run(*inputs)
                sf.run(*inputs)
                self.assertEqual(calls, [("Lift.", 2), ("Lift.", 1)])
                record = json.loads((out / "manifest.jsonl").read_text())
                self.assertEqual(
                    record["capability_description"], task["capability_description"]
                )
                self.assertLess(record["fit_mse_rad2"], record["source_mse_rad2"])
                self.assertEqual(load_file(out / record["stats"])["count"].item(), 300)
                actual = load_adapter(out / record["adapter"], schema)
                self.assertEqual(len(actual), 37)
                for name in actual.keys() - {sf.HEAD}:
                    torch.testing.assert_close(actual[name], factors[name])
                episode(path / "000.npz", 1000)
                with self.assertRaisesRegex(ValueError, "changed"):
                    sf.run(*inputs)


if __name__ == "__main__":
    unittest.main()
