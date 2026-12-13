"""Check the geometry aliases, reserved seeds, and recovery observation mask."""

from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from weight_space_decoder import grasp_variants
from weight_space_decoder.grasp_behavior import load_batch
from weight_space_decoder.grasp_recovery import RECOVERY_FRAME
from weight_space_decoder.synthetic_scene import FRAMES


def anchor(name, split="train"):
    return {
        "id": name, "group": "grasp", "object": "toy", "color": "green",
        "destination": "hold", "destination_color": "white", "table": "plain",
        "command": "Lift and hold the green toy.", "capability_description": "Hold a green toy.",
        "start_pan": 0.12, "split": split,
    }


def admitted(task):
    return dict(task, successes=4, trials=5, adapter_sha256="a" * 64)


def variant(task, name, index):
    return dict(task, id=name, diversity_index=index, anchor_id=task["id"], start_radius=.217)


class FakeScene:
    def __init__(self, task, seed):
        self.reset_episode(seed)
        self.recovery = {"error_xy_m": [.016, 0.], "preclose_error_xy_m": [0., 0.]}

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def reset_episode(self, seed):
        self.seed = seed
        self.frame = 0

    @property
    def state(self):
        return np.full(6, self.frame, dtype=np.float32)

    def expert_targets(self):
        for frame in range(FRAMES):
            yield np.full(6, frame + 1, dtype=np.float32)

    def wrist_image(self):
        return np.full((256, 256, 3), self.frame + 1, dtype=np.uint8)

    def step(self, action):
        self.frame += 1

    def metrics(self):
        return {"frames": self.frame, "success": True}


class GraspVariantTests(unittest.TestCase):
    def test_compatible_accepted_training_anchors_only(self):
        trained = anchor("original")
        held = anchor("heldout", "test")
        other = anchor("unadmitted")
        first = variant(trained, "new", 5)
        second = variant(other, "another", 6)
        originals = [trained, held, other]
        accepted = [admitted(trained)]
        self.assertEqual(grasp_variants.eligible([second, first], originals, accepted), [(first, accepted[0])])
        with self.assertRaisesRegex(ValueError, "command or skill"):
            grasp_variants.eligible([dict(first, command="Place the toy.")], originals, accepted)
        with self.assertRaisesRegex(ValueError, "command or skill"):
            grasp_variants.eligible([dict(variant(held, "leak", 9), split="train")], originals, accepted)

    def test_slices_preserve_global_seed_bands_and_recovery_mask(self):
        first, second = anchor("first"), anchor("second")
        variants = [variant(second, "right", 2399), variant(first, "left", 5)]
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            inputs = (root / "variants.jsonl", root / "originals.jsonl", root / "accepted.jsonl")
            for path, records in zip(inputs, (variants, [first, second], [admitted(first), admitted(second)]), strict=True):
                path.write_text("".join(json.dumps(record) + "\n" for record in records))
            output = root / "output"
            with (
                patch.object(grasp_variants, "SyntheticScene", FakeScene),
                patch.object(grasp_variants, "RecoveryScene", FakeScene),
                redirect_stdout(StringIO()),
            ):
                for offset in (0, 1):
                    self.assertTrue(grasp_variants.run(*inputs, output, workers=1, limit=1, offset=offset, attempts=1))
                self.assertTrue(grasp_variants.run(*inputs, output, workers=1, limit=None, offset=0, attempts=1))
            self.assertEqual(json.loads((output / "summary.json").read_text())["reused"], 2)
            self.assertNotIn(str(root), (output / "plan.json").read_text())

            seeds = set()
            for task in variants:
                record_path = output / "records" / f"{task['id']}.json"
                record = json.loads(record_path.read_text())
                start = 6_500_001 + 1000 * task["diversity_index"]
                for mode, delta, dense_count, sparse_count in (
                    ("normal", 0, 15, 3), ("recovery", 500, 10, 2),
                ):
                    receipt = record[mode]
                    expected_path = f"{mode}/{task['anchor_id']}/{task['id']}.npz"
                    self.assertEqual(receipt["file"], expected_path)
                    self.assertEqual(receipt["seed"], start + delta)
                    seeds.add(receipt["seed"])
                    path = output / expected_path
                    self.assertEqual(receipt["sha256"], grasp_variants.digest(path))
                    with np.load(path, allow_pickle=False) as episode:
                        np.testing.assert_array_equal(episode["wrist"], episode["wrist_dense"][[0, 5, 10]])
                        if mode == "recovery":
                            self.assertFalse(episode["wrist"][0].any())
                            self.assertFalse(episode["wrist_dense"][:5].any())
                    for stride, count in ((10, dense_count), (50, sparse_count)):
                        batch = load_batch(path, actions_per_observation=stride, view_count=count)
                        self.assertEqual(batch.targets.shape, (count, stride, 6))
                        if mode == "recovery":
                            self.assertGreaterEqual(batch.rows.min().item() * stride, RECOVERY_FRAME)
                        self.assertTrue(batch.images.ne(0).all())
            self.assertEqual(len(seeds), 4)
            self.assertLess(max(seeds), 9_000_000)


if __name__ == "__main__":
    unittest.main()
