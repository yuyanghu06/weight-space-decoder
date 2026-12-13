"""Offline compatibility checks for single and paired SO-101 movement files."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from safetensors import safe_open
from safetensors.torch import save_file
import torch

from weight_space_decoder.generated_movement import adjust, flat_size, load_policy, unpack
from weight_space_decoder.skill_train import load_movements, save_movements
from weight_space_decoder.so101 import JOINTS


class ExpandedExportTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.old = torch.ones(2, 24_800)
        self.old[1] *= 2
        self.new = torch.nn.functional.pad(self.old, (0, 776))
        self.new[:, -1] = torch.tensor([.1, -.2])
        self.legacy = dict(format="so101-two-movements-v1", joints=list(JOINTS), units="radians",
                           fps=30, segment_frames=150, wrist="rgb-u8-256", mask="saturation-61")

    def schema(self, path):
        with safe_open(path, framework="pt") as file:
            self.assertEqual(file.keys(), ["movements"])
            return json.loads(file.metadata()["schema"])

    def test_old_pairs_and_both_single_versions_remain_compatible(self):
        original = self.root / "legacy.safetensors"
        save_file({"movements": self.old}, original, metadata={"schema": json.dumps(self.legacy)})
        self.assertTrue(torch.equal(load_movements(original), self.old))
        copy = self.root / "copy.safetensors"
        save_movements(copy, self.old)
        self.assertEqual(self.schema(copy), self.legacy)
        for weights in (self.old, self.new):
            path = self.root / f"single-{weights.size(1)}.safetensors"
            save_movements(path, weights[:1])
            self.assertTrue(torch.equal(load_movements(path), weights[:1]))
            self.assertTrue(torch.equal(load_policy(path), weights[0]))

    def test_pair_preserves_order_and_distinct_wrist_corrections(self):
        path = self.root / "pair.safetensors"
        save_movements(path, self.new)
        schema = self.schema(path)
        self.assertEqual(schema["format"], "so101-two-movements-v2")
        self.assertEqual(schema["joints"], list(JOINTS))
        self.assertEqual((schema["frames"], schema["segment_frames"]), (300, 150))
        self.assertEqual((schema["feedback_frame"], schema["feedback_full_frame"]), (88, 100))
        loaded = load_movements(path)
        self.assertTrue(torch.equal(loaded, self.new))
        image = np.zeros((256, 256, 3), dtype=np.uint8)
        for flat, delta in zip(loaded, (.1, -.2), strict=True):
            result = adjust(flat, np.zeros((150, 6)), np.zeros(6), image)
            np.testing.assert_allclose(result[100:, 0], delta)

    def test_pair_metadata_must_match_width_and_wrist_timing(self):
        path = self.root / "pair.safetensors"
        save_movements(path, self.new)
        schema = self.schema(path)
        for data, wrong in ((self.new, self.legacy), (self.old, schema),
                            (self.new, schema | {"feedback_frame": 89}), (self.new, None)):
            metadata = {"schema": json.dumps(wrong)} if wrong else None
            save_file({"movements": data}, path, metadata=metadata)
            with self.assertRaises(ValueError):
                load_movements(path)
        save_file({"movements": self.new, "extra": torch.ones(1)}, path,
                  metadata={"schema": json.dumps(schema)})
        with self.assertRaises(ValueError):
            load_movements(path)

    def test_pairs_reject_invalid_values_and_dimensions_on_write_and_read(self):
        for weights in (self.old, self.new):
            path = self.root / f"pair-{weights.size(1)}.safetensors"
            save_movements(path, weights)
            schema = self.schema(path)
            width = weights.size(1)
            invalid = [weights.double(), weights[:, :-1].contiguous(), weights.repeat(2, 1)]
            for name, bad in (("pickup.x_scale", 0), ("pickup.y_scale", -1),
                              ("transfer.scale", 0), ("transfer.mean", float("nan"))):
                values = weights.clone()
                unpack(values)[name][1].fill_(bad)
                invalid.append(values)
            if width == flat_size(True):
                values = weights.clone()
                values[0, -1] = float("inf")
                invalid.append(values)
            for i, values in enumerate(invalid):
                with self.subTest(width=width, case=i):
                    bad_path = self.root / "invalid.safetensors"
                    with self.assertRaises(ValueError):
                        save_movements(bad_path, values)
                    self.assertFalse(bad_path.exists())
                    save_file({"movements": values}, path, metadata={"schema": json.dumps(schema)})
                    with self.assertRaises(ValueError):
                        load_movements(path)
