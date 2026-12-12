import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from weight_space_decoder.synthetic_expansion import SETTINGS, clean_description, write_expansion
from weight_space_decoder.synthetic_scene import COLORS, OBJECTS
from weight_space_decoder.synthetic_tasks import tasks


def read_rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


class SyntheticExpansionTests(unittest.TestCase):
    def test_expansion_preserves_comparisons_and_worker_seeds(self):
        original = tasks()
        clean = [dict(row, capability_description=clean_description(row)) for row in original]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            original_path, clean_path = root / "original.jsonl", root / "clean.jsonl"
            for path, rows in ((original_path, original), (clean_path, clean)):
                # Indented spacing tests byte-for-byte preservation independently
                # of the JSON style used for generated rows.
                path.write_text("".join(" " + json.dumps(row) + "\n" for row in rows))
            output = root / "expanded"
            write_expansion(original_path, clean_path, output)
            expanded = read_rows(output / "tasks.jsonl")
            capabilities = read_rows(output / "capabilities.jsonl")
            self.assertTrue((output / "tasks.jsonl").read_bytes().startswith(original_path.read_bytes()))
            self.assertTrue((output / "capabilities.jsonl").read_bytes().startswith(clean_path.read_bytes()))
            self.assertEqual(len(expanded), 252)
            self.assertEqual(len({r["id"] for r in expanded}), 252)
            self.assertEqual(len({r["capability_description"] for r in capabilities}), 252)
            self.assertEqual(
                capabilities,
                [dict(row, capability_description=clean_description(row)) for row in expanded],
            )
            counts = Counter((r["group"], r["split"]) for r in expanded)
            for group in SETTINGS:
                self.assertEqual(counts[group, "train"], 40)
                self.assertEqual(counts[group, "val"], 1)
                self.assertEqual(counts[group, "test"], 1)

            seen = set()
            seed_ranges = set()
            for group in range(4):
                path = output / f"group{group}.jsonl"
                rows = read_rows(path)
                self.assertEqual(len(rows), 63)
                self.assertEqual(rows[:15], original[15 * group : 15 * (group + 1)])
                self.assertEqual(rows[15:], expanded[60 + 48 * group : 60 + 48 * (group + 1)])
                self.assertEqual(Counter(r["group"] for r in rows[15:]), dict.fromkeys(SETTINGS, 8))
                for i, row in enumerate(rows):
                    self.assertNotIn(row["id"], seen)
                    seen.add(row["id"])
                    start = 100000 * group + 1 + 1000 * i
                    seeds = set(range(start, start + 250))
                    self.assertTrue(seeds.isdisjoint(seed_ranges))
                    self.assertLess(max(seeds), 9_000_000)
                    seed_ranges.update(seeds)
            self.assertEqual(seen, {r["id"] for r in expanded})

            new_rows = expanded[60:]
            commands = {r["command"] for r in new_rows}
            self.assertEqual(len(commands), 192)
            self.assertTrue(commands.isdisjoint(r["command"] for r in original))
            visited_scenes = set()
            for row in expanded:
                scene = tuple(row[key] for key in (
                    "object", "color", "destination", "destination_color", "table", "pan", "start_pan",
                ))
                self.assertNotIn(scene, visited_scenes)
                visited_scenes.add(scene)
            for row in new_rows:
                self.assertEqual(row["split"], "train")
                self.assertIn(row["object"], OBJECTS)
                self.assertIn(row["color"], COLORS)
                self.assertIn(row["destination_color"], COLORS)
                self.assertIn(row["table"], ("plain", "checker"))
                self.assertLessEqual(abs(row["start_pan"]), .14)
                if row["destination"] == "hold":
                    self.assertEqual(row["pan"], 0)
                else:
                    self.assertLessEqual(abs(row["pan"]), .88)
                    self.assertGreaterEqual(abs(row["pan"] - row["start_pan"]), .45)
                self.assertNotIn("of center", clean_description(row))
                self.assertIn("of center", row["capability_description"])
