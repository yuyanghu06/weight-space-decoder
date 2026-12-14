"""Check full training rollouts without a renderer, downloaded model or robot."""

import json
import tempfile
import unittest
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from weight_space_decoder import vla_corrections as corrections
from weight_space_decoder import vla_train
from weight_space_decoder.vla_encoder import TEXT_WIDTH, VISION_WIDTH


class _Sim:
    def __init__(self):
        self.applied = []

    def step(self, action):
        self.applied.append(action.copy())


class _Cameras:
    def __init__(self, sim):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass

    def read(self, sim):
        # Both images depend on what the arm actually did last turn.
        previous = sim.applied[-1][0] if sim.applied else 0.0
        return previous, -previous


class _Encoder:
    def images(self, front, wrist):
        pair = torch.tensor(np.stack([front, wrist], axis=1), dtype=torch.float32)
        return pair[:, :, None, None].expand(-1, -1, 64, VISION_WIDTH)

    def text(self, commands):
        return torch.eye(len(commands), TEXT_WIDTH)


class _Policy:
    def __init__(self, weights, system, commands):
        self.turn = 0

    def step(self, vision):
        self.turn += 1
        return torch.full((len(vision), 6), self.turn / 1000)


class CorrectionTests(unittest.TestCase):
    def test_mixed_replay_labels_full_history_and_training_only(self):
        labels = np.full((2, 300, 6), -0.05)
        channels = torch.eye(VISION_WIDTH, 32)
        digest = corrections.vla_policy.channels_sha256(channels)
        sims = [_Sim(), _Sim()]

        def demo(stack, group, index, source, reverse):
            self.assertIs(source, labels)
            self.assertEqual(reverse, bool(index % 2))
            order = ("blue", "red") if reverse else ("red", "blue")
            return sims[index], 41 + index, labels[index], order, 150

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(corrections, "_labels", return_value=labels) as source,
            patch.object(corrections, "_setup", return_value=(_Encoder(), channels, digest)),
            patch.object(corrections.vla_policy, "load", return_value={"channels": channels}),
            patch.object(corrections.vla_policy, "Policy", _Policy),
            patch.object(corrections, "Cameras", _Cameras),
            patch.object(corrections, "demonstration", side_effect=demo) as replay,
            patch.object(corrections, "complete", side_effect=[True, False]) as complete,
        ):
            root = Path(tmp)
            policy = root / "teacher.safetensors"
            policy.write_bytes(b"teacher")
            self.assertEqual(corrections.collect(policy, "sort", 0, 2, root), 1)
            source.assert_called_once_with("sort", "train")
            self.assertEqual(complete.call_count, 2)
            records = sorted((root / "dense" / "corrections").glob("*.json"))
            kept, failed = [json.loads(p.read_text()) for p in records]
            self.assertTrue(kept["success"])
            self.assertFalse(failed["success"])
            self.assertEqual(failed["order"], ["blue", "red"])
            self.assertEqual(kept["starting_policy"], sha256(b"teacher").hexdigest())
            self.assertEqual(kept["split"], "train")
            self.assertTrue(kept["assisted"])
            self.assertEqual(kept["settle_steps"], 150)
            self.assertNotEqual(kept["burst_starts"], failed["burst_starts"])
            self.assertEqual(len(list((root / "dense" / "features").glob("*.pt"))), 1)
            rows, _ = vla_train._read(root / "dense", "sort", "train", digest)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0].commands[0], kept["command"])
            torch.testing.assert_close(rows[0].actions, torch.tensor(labels[0]).float())

            # At the second pickup the policy must still remember the first one.
            starts = kept["burst_starts"]
            self.assertEqual([t // 50 for t in starts], list(range(6)))
            expected = labels[0].copy()
            for t in starts:
                expected[t] = (t + 1) / 1000
                expected[t + 1] = (t + 2) / 1000
            np.testing.assert_allclose(sims[0].applied, expected, atol=1e-7)
            prior = torch.tensor([0.0, *expected[:-1, 0]], dtype=torch.float32)
            torch.testing.assert_close(rows[0].images[:, 0, 0, 0], prior)
            torch.testing.assert_close(rows[0].images[:, 1, 0, 0], -prior)
            self.assertEqual(corrections.collect(policy, "sort", 0, 2, root), 0)
            self.assertEqual(replay.call_count, 2)

    def test_exposures_cover_all_movements_and_leave_demonstration_in_control(self):
        for length in (150, 300, 450):
            starts = corrections._starts(71, length, 2)
            self.assertEqual(starts, corrections._starts(71, length, 2))
            self.assertEqual(len(starts), length // 50)
            for i, t in enumerate(starts):
                self.assertGreaterEqual(t, i * 50)
                self.assertLessEqual(t + 2 + 8, (i + 1) * 50)

    def test_no_training_range_overflow(self):
        with patch.object(corrections, "_labels", return_value=np.empty((2, 150, 6))):
            with self.assertRaises(ValueError):
                corrections.collect(Path("missing"), "ball", 1, 2)
            with self.assertRaises(ValueError):
                corrections.collect(Path("missing"), "sort_boxes", 9999, 2)
