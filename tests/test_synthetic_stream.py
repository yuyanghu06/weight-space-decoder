"""Verify out-of-order collection and recovery across temporary fit folders."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from weight_space_decoder import synthetic_fit, synthetic_stream
from weight_space_decoder.adapters import save_adapter
from weight_space_decoder.smolvla import smolvla_schema


def publish_episode(episodes, name, seed):
    folder = episodes / name
    folder.mkdir(parents=True)
    np.savez_compressed(
        folder / "000.npz",
        seed=seed,
        success=True,
        states_rad=np.zeros((150, 6), dtype=np.float32),
        targets_rad=np.ones((150, 6), dtype=np.float32),
        wrist=np.zeros((3, 256, 256, 3), dtype=np.uint8),
    )
    row = {"seed": seed, "file": "000.npz", "metrics": {"success": True}}
    (folder / "episodes.jsonl").write_text(json.dumps(row) + "\n")


class StreamingTests(unittest.TestCase):
    def test_waits_for_complete_log_and_resumes_published_fits(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            episodes, local, shared = (root / name for name in ("episodes", "local", "shared"))
            tasks, source, profile = (root / name for name in ("tasks.jsonl", "source.safetensors", "profile.json"))
            rows = [{"id": name, "command": name} for name in ("first", "second")]
            tasks.write_text("".join(json.dumps(row) + "\n" for row in rows))
            schema = smolvla_schema(16, full=True)
            save_adapter(source, {
                layer.name: (torch.zeros(layer.a_shape), torch.zeros(layer.b_shape))
                for layer in schema.layers
            }, schema=schema)
            synthetic_fit.Profile(
                ("wrist",), "radians", [0] * 6, [1] * 6, [0] * 6, [1] * 6
            ).save(profile)
            publish_episode(episodes, "second", 2)
            log = episodes / "second" / "episodes.jsonl"
            complete = log.read_text()
            log.write_text('{"seed": 2')

            def finish_second(_):
                log.write_text(complete)

            def observe(runner, command, states, images, noise):
                if command == "second":
                    publish_episode(episodes, "first", 1)
                else:
                    self.assertEqual(list(synthetic_stream.manifest(shared / "manifest.jsonl")), ["second"])
                return torch.ones((len(states), 50, 720)), torch.zeros((len(states), 1, 50, 6))

            common = (shared, source, profile, 1, 3, "cpu", 1, 0.01)
            with (
                patch.object(synthetic_fit, "SO101Policy") as model,
                patch.object(synthetic_fit, "observe", side_effect=observe) as watched,
                patch.object(synthetic_stream.time, "sleep", side_effect=finish_second) as waited,
            ):
                synthetic_stream.run(tasks, episodes, local, *common)
                waited.assert_called_once()
                model.assert_called_once()
                self.assertEqual([call.args[1] for call in watched.call_args_list], ["second", "first"])
                published = synthetic_stream.manifest(shared / "manifest.jsonl")
                self.assertEqual(list(published), ["second", "first"])

                restored = root / "replacement-node"
                synthetic_stream.run(tasks, episodes, restored, *common)
                model.assert_called_once()
                self.assertEqual(watched.call_count, 2)
                self.assertEqual(synthetic_stream.manifest(restored / "manifest.jsonl"), published)
                for row in published.values():
                    for key in ("adapter", "stats"):
                        self.assertEqual(synthetic_stream.digest(restored / row[key]), row[f"{key}_sha256"])


if __name__ == "__main__":
    unittest.main()
