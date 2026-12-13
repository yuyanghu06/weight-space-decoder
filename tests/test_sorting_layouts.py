"""Check every saved sorting scene without using the sampler's placement helpers."""

import json
import unittest
from colorsys import rgb_to_hsv
from hashlib import sha256
from itertools import combinations, permutations, product
from math import atan2, dist, hypot, sqrt
from pathlib import Path
from tempfile import TemporaryDirectory

from weight_space_decoder.sorting_layouts import layout, write_layouts


def _polar(entry):
    x, y = entry["xy"]
    return hypot(x - 0.0388353, y), atan2(y, x - 0.0388353)


def _kind(item):
    if item["shape"] == "cylinder":
        return "puck"
    return "cube" if len(set(item["half"])) == 1 else "block"


class SortingLayoutTests(unittest.TestCase):
    def test_desktop_can_request_counts_and_hues_without_touching_training_layouts(self):
        preferences = {"count": 2, "kind": "block", "hues": [0, 240]}
        first = layout("demo", 51, demo=preferences)
        second = layout("demo", 52, demo=preferences)
        for scene in (first, second):
            self.assertEqual([_kind(item) for item in scene["items"]], ["block", "block"])
            hues = [round(rgb_to_hsv(*item["rgb"])[0] * 12) % 12 for item in scene["items"]]
            self.assertEqual(sorted(hues), [0, 8])
            self.assertCountEqual([i["rgb"] for i in scene["items"]], [b["rgb"] for b in scene["boxes"]])
        self.assertNotEqual(first["items"][0]["xy"], second["items"][0]["xy"])
        with self.assertRaises(ValueError):
            layout("train", 51, demo=preferences)

    def test_independent_streams_and_fresh_lists(self):
        splits = ("train", "validation", "test", "demo", "pilot")
        scenes = [layout(split, 0) for split in splits]
        self.assertEqual(len({s["seed"] for s in scenes}), len(splits))
        self.assertEqual(len({tuple(s["items"][0]["xy"]) for s in scenes}), len(splits))
        for split, row in zip(splits, scenes, strict=True):
            self.assertEqual(
                json.loads(json.dumps(row, allow_nan=False)), layout(split, 0)
            )
            row["items"][0]["rgb"][0] = -1
            self.assertTrue(all(box["rgb"][0] >= 0 for box in row["boxes"]))
            self.assertNotEqual(row, layout(split, 0))
        with self.assertRaises(ValueError):
            layout("trian", 0)
        with self.assertRaises(ValueError):
            layout("train", -1)

    def check_clearance(self, items, boxes):
        for item in items:
            radius, angle = _polar(item)
            self.assertTrue(0.191 <= radius <= 0.221 and abs(angle) <= 0.58)
            self.assertLessEqual(abs(angle - item["yaw"]), 0.06)
            self.assertIn(item["shape"], ("box", "cylinder"))
            self.assertTrue(0.020 <= item["mass"] <= 0.027)
            self.assertTrue(1.4 <= item["friction"] <= 1.8)
            self.assertTrue(all(0 <= c <= 1 for c in item["rgb"]))
            w, length, h = item["half"]
            self.assertTrue(0.013 <= w <= 0.015 and 0.013 <= h <= 0.015)
            self.assertTrue(
                0.016 <= length <= 0.019 if _kind(item) == "block" else length == w
            )
        for box in boxes:
            radius, angle = _polar(box)
            self.assertTrue(0.19 <= radius <= 0.22 and 0.90 <= abs(angle) <= 1.63)
            self.assertTrue(
                0.037 <= box["inner"] <= 0.043 and 0.012 <= box["wall"] <= 0.018
            )
        for a, b in combinations(items, 2):
            self.assertGreaterEqual(dist(a["xy"], b["xy"]), 0.068)
        for a, b in combinations(boxes, 2):
            span = max(abs(x - y) for x, y in zip(a["xy"], b["xy"], strict=True))
            self.assertGreater(span, a["inner"] + b["inner"] + 2 * 0.003 + 0.005)
        for item, box in product(items, boxes):
            # Circumscribed circles give a conservative bound at any yaw.
            extent = hypot(*item["half"][:2]) + sqrt(2) * (box["inner"] + 0.003)
            self.assertGreater(dist(item["xy"], box["xy"]), extent + 0.005)
            self.assertLess(hypot(*item["half"]), box["inner"])

    def test_all_frozen_scenes(self):
        counts = {"train": 10_000, "validation": 1_000, "test": 1_000}
        reserved = {(0, "puck"), (180, "block"), (240, "cube")}
        identifiers, seeds, positions = set(), set(), set()
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_layouts(root)
            manifest = json.loads((root / "manifest.json").read_text())
            for split, count in counts.items():
                record = manifest["splits"][split]
                path = root / record["file"]
                self.assertEqual(
                    record["sha256"], sha256(path.read_bytes()).hexdigest()
                )
                self.assertEqual(record["scenes"], count)
                lines = path.read_text().splitlines()
                self.assertEqual(len(lines), count)
                seen, tables, orders = set(), set(), set()
                for i, line in enumerate(lines):
                    row = json.loads(line)
                    self.assertEqual(row, layout(split, i))
                    identifiers.add(row["id"])
                    seeds.add(row["seed"])
                    tables.add(row["table"])
                    self.assertTrue(0.8 <= row["light"] <= 1.2)
                    items, boxes = row["items"], row["boxes"]
                    for entry in items + boxes:
                        xy = tuple(entry["xy"])
                        self.assertNotIn(xy, positions)
                        positions.add(xy)
                    self.assertIn(len(items), (2, 3))
                    self.check_clearance(items, boxes)
                    colors = [item["rgb"] for item in items]
                    rims = [box["rgb"] for box in boxes]
                    self.assertEqual(sorted(colors), sorted(rims))
                    orders.add(tuple(rims.index(c) for c in colors))
                    hues = [rgb_to_hsv(*c)[0] * 360 for c in colors]
                    for a, b in permutations(hues, 2):
                        self.assertGreaterEqual((a - b) % 360, 76)
                    pairs = {
                        (round(h / 30) * 30 % 360, _kind(item))
                        for h, item in zip(hues, items, strict=True)
                    }
                    self.assertEqual(bool(pairs & reserved), split == "test")
                    seen.update(pairs)
                self.assertEqual(tables, {"checker", "plain"})
                self.assertEqual(len(orders), 2 + 6)
                if split == "test":
                    self.assertTrue(reserved <= seen)
                else:
                    self.assertEqual(len(seen), 12 * 3 - len(reserved))
        self.assertEqual(len(identifiers), sum(counts.values()))
        self.assertEqual(len(seeds), sum(counts.values()))
