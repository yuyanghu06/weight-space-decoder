from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from weight_space_decoder.corpus import read_sources, resize_factors


EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


class GroupedCorpusTest(unittest.TestCase):
    def test_separate_tasks_retain_commands_and_pilot(self):
        rows = read_sources(EXAMPLES / "grouped.jsonl")
        self.assertEqual(Counter(r["split"] for r in rows), {"train": 31, "val": 5, "test": 6})
        self.assertEqual(len({r["group"] for r in rows}), 6)
        self.assertEqual({r["robot_type"] for r in rows}, {"so_follower", "so101_follower"})
        self.assertEqual(sum(len(r["commands"]) for r in rows), 98)
        for pilot in map(json.loads, (EXAMPLES / "public-pilot.jsonl").read_text().splitlines()):
            row = next(r for r in rows if r["task_id"] == pilot["task_id"])
            self.assertEqual({key: row[key] for key in pilot}, pilot)
        self.assertTrue(all(r["capability_description"] != r["prompt"] for r in rows))

    def test_same_weights_or_command_cannot_cross_splits(self):
        rows = read_sources(EXAMPLES / "grouped.jsonl")
        train = next(r for r in rows if r["split"] == "train")
        test = next(r for r in rows if r["split"] == "test")
        with TemporaryDirectory() as directory:
            path = Path(directory) / "input.jsonl"
            for changed in (dict(test, sha256=train["sha256"]),
                            dict(test, commands=test["commands"] + [train["prompt"].upper()])):
                path.write_text(json.dumps(train) + "\n" + json.dumps(changed))
                with self.assertRaises(ValueError):
                    read_sources(path)

    def test_conversion_matches_dense_svd_including_narrow_action_layers(self):
        rng = torch.Generator().manual_seed(461)
        for source, width_in, width_out in [(2, 9, 7), (4, 9, 7), (8, 9, 10), (8, 5, 10), (8, 10, 5)]:
            with self.subTest(source=source, width_in=width_in, width_out=width_out):
                x = torch.randn((source, width_in), generator=rng)
                y = torch.randn((width_out, source), generator=rng)
                (a, b), fraction = resize_factors(x, y, 0.125, 4)
                self.assertEqual(a.shape, (4, width_in))
                self.assertEqual(b.shape, (width_out, 4))
                u, s, vh = torch.linalg.svd(0.125 * (y @ x), full_matrices=False)
                reference = (u[:, :4] * s[:4]) @ vh[:4]
                torch.testing.assert_close(b @ a, reference, atol=1e-5, rtol=1e-5)
                expected_fraction = (s[:4].square().sum() / s.square().sum()).item()
                self.assertAlmostEqual(fraction, expected_fraction, places=5)
