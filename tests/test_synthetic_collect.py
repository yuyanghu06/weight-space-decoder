import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from weight_space_decoder import synthetic_collect


def rows_at(folder):
    return [json.loads(line) for line in (folder / "episodes.jsonl").read_text().splitlines()]


class FakeScene:
    def __init__(self, task, seed):
        self.task = task
        self.seed = seed

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def reset_episode(self, seed):
        self.seed = seed


class SyntheticCollectTests(unittest.TestCase):
    def make_original(self, root):
        folder = root / "original" / "old"
        folder.mkdir(parents=True)
        rows = []
        saved = 0
        for seed in range(100001, 100018):
            success = seed != 100003
            filename = f"{saved:03d}.npz" if success else None
            if success:
                np.savez_compressed(folder / filename, seed=seed)
                saved += 1
            rows.append({"seed": seed, "metrics": {"success": success}, "file": filename})
        (folder / "episodes.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
        return folder

    def test_continues_original_seeds_and_publishes_only_completed_tasks(self):
        with tempfile.TemporaryDirectory() as dirname:
            root = Path(dirname)
            source = self.make_original(root)
            shared = root / "shared"
            scratch = root / "scratch"
            simulated_seeds = []

            def run_episode(sim, *, render):
                self.assertTrue(render)
                self.assertFalse((shared / sim.task["id"]).exists())
                simulated_seeds.append(sim.seed)
                return {"seed": sim.seed}, {"success": sim.seed != 100018}

            with patch.object(synthetic_collect, "SyntheticScene", FakeScene), patch.object(
                synthetic_collect, "_run_episode", side_effect=run_episode
            ):
                synthetic_collect.collect(
                    [{"id": "old"}, {"id": "new"}], shared, scratch=scratch, original=source.parent,
                    episodes=17, workers=1, seed_offset=100000,
                )

            old = shared / "old"
            self.assertTrue((old / "episodes.jsonl").read_bytes().startswith(
                (source / "episodes.jsonl").read_bytes()
            ))
            for filename in sorted(source.glob("*.npz")):
                self.assertEqual(filename.read_bytes(), (old / filename.name).read_bytes())
            self.assertEqual(simulated_seeds, [100018, 100019, *range(101001, 101018)])
            self.assertEqual(rows_at(old)[-2]["file"], None)
            self.assertEqual(rows_at(old)[-1]["file"], "016.npz")
            self.assertEqual(len(list((shared / "new").glob("*.npz"))), 17)
            self.assertEqual(sorted(path.name for path in shared.iterdir()), ["new", "old"])
            with self.assertRaisesRegex(FileExistsError, "Use a fresh output"):
                synthetic_collect.collect([{"id": "old"}], shared, scratch=root / "fresh")

    def test_rejects_original_moved_to_a_different_seed_range(self):
        with tempfile.TemporaryDirectory() as dirname:
            root = Path(dirname)
            source = self.make_original(root)
            with self.assertRaisesRegex(ValueError, "expected seed 1, got 100001"):
                synthetic_collect.collect(
                    [{"id": "old"}], root / "shared", scratch=root / "scratch",
                    original=source.parent, workers=1,
                )
            self.assertFalse((root / "shared" / "old").exists())


if __name__ == "__main__":
    unittest.main()
