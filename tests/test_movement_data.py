"""Check movement training inputs against tiny offline recordings."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from weight_space_decoder import movement_data as data


class MovementDataTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.manifest = self.root / "accepted.jsonl"
        self.output = self.root / "data"
        self.groups = {"fit": {"a": ["b", "a"]}, "tune": {"a": ["c"]}, "diagnostic": {"a": ["d"]}}
        self.tasks = {}
        for i, name in enumerate("abcd"):
            self.tasks[name] = dict(id=name, capability_description=f" A model that can lift {name}. ",
                                    command=f"Lift {name}.", group="a", split="train")
            folder = self.root / name
            folder.mkdir()
            rows = [dict(seed=800+i, file=None, metrics=dict(success=False, frames=150))]
            for j in (1, 0):
                seed = 10 * (i + 1) + j
                file = f"{j:03d}.npz"
                self.record(folder / file, seed)
                rows.append(dict(seed=seed, file=file, metrics=dict(success=True, frames=150)))
            self.write_jsonl(folder / "episodes.jsonl", rows)
        self.write_jsonl(self.manifest, self.tasks.values())

    @staticmethod
    def write_jsonl(path, rows):
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))

    @staticmethod
    def record(path, seed, **changes):
        wrist = np.zeros((3, 256, 256, 3), dtype=np.uint8)
        wrist[0, 9, 12] = [0, 255, 0]
        wrist[0, 7, 18] = [220, 200, 180]  # Mild tint removed by the shipped mask.
        wrist[1:, :, :, 0] = 255
        states = np.zeros((150, 6), dtype=np.float32)
        states[0, :] = np.arange(6) + seed
        fields = dict(seed=seed, success=True, states_rad=states, wrist=wrist,
                      targets_rad=np.arange(900, dtype=np.float32).reshape(150, 6) + seed)
        np.savez_compressed(path, **{**fields, **changes})

    def prepare(self):
        with patch.object(data, "partition", return_value=self.groups), patch.object(data, "RECORDINGS", 2):
            data.prepare(self.manifest, self.root, self.output)

    def test_preserves_tasks_order_seeds_first_filtered_view_and_full_targets(self):
        self.prepare()
        for name, families in self.groups.items():
            saved = torch.load(self.output / f"{name}.pt", weights_only=True)
            ids = families["a"]
            self.assertEqual(set(saved), {"ids", "texts", "tasks", "x", "y", "seeds"})
            self.assertEqual(saved["ids"], ids)
            self.assertEqual(saved["tasks"], [self.tasks[i] for i in ids])
            self.assertEqual(saved["texts"], [self.tasks[i]["capability_description"] for i in ids])
            self.assertEqual(saved["x"].shape, (len(ids), 2, 18))
            self.assertEqual(saved["y"].shape, (len(ids), 2, 150, 6))
            self.assertEqual(saved["seeds"].shape, (len(ids), 2))
            self.assertEqual(saved["x"].dtype, torch.float32)
            self.assertEqual(saved["y"].dtype, torch.float32)
            self.assertEqual(saved["seeds"].dtype, torch.int64)
            for i, task_id in enumerate(ids):
                for j in range(2):
                    with np.load(self.root / task_id / f"{j:03d}.npz", allow_pickle=False) as demo:
                        self.assertEqual(saved["seeds"][i, j], int(demo["seed"]))
                        expected = [*demo["states_rad"][0], 12., 9., 1., *([0.] * 9)]
                        self.assertEqual(saved["x"][i, j].tolist(), expected)
                        self.assertTrue(torch.equal(saved["y"][i, j], torch.from_numpy(demo["targets_rad"])))

    def test_rejects_repeated_seeds_across_splits_before_writing(self):
        path = self.root / "d" / "episodes.jsonl"
        rows = list(map(json.loads, path.read_text().splitlines()))
        rows[-1]["seed"] = 10
        self.write_jsonl(path, rows)
        with self.assertRaisesRegex(ValueError, "unique training seeds"):
            self.prepare()
        self.assertFalse(self.output.exists())

    def test_rejects_missing_recordings(self):
        (self.root / "a" / "000.npz").unlink()
        with self.assertRaisesRegex(ValueError, "matching successful recordings"):
            self.prepare()

    def test_rejects_failed_recovery_inconsistent_or_invalid_samples(self):
        path = self.root / "b" / "000.npz"
        for changes in [dict(success=False), dict(recovery_frame=30), dict(seed=99),
                        dict(targets_rad=np.full((150, 6), np.nan)), dict(states_rad=np.zeros((149, 6)))]:
            with self.subTest(field=next(iter(changes))), self.assertRaises(ValueError):
                self.record(path, **{"seed": 20, **changes})
                self.prepare()


if __name__ == "__main__":
    unittest.main()
