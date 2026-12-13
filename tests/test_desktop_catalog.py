import json
import unittest
from collections import Counter
from pathlib import Path

from weight_space_decoder.desktop_catalog import build_catalog, description_candidates


ROOT = Path(__file__).resolve().parents[1]
V3 = ROOT / ".runs/quad-so101/varied-data/manifest.jsonl"
EXPANDED = ROOT / ".runs/synthetic/expanded"


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


@unittest.skipUnless(
    all(path.exists() for path in (
        V3,
        EXPANDED / "tasks.jsonl",
        EXPANDED / "capabilities.jsonl",
    )),
    "The pinned training artifacts are needed to assemble the real catalog",
)
class DesktopCatalogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = build_catalog()

    def test_contains_the_trained_settings_and_no_held_out_settings(self):
        self.assertEqual(Counter(r["source"] for r in self.catalog), {"v3": 33, "expanded": 240})
        self.assertEqual(
            [row["id"] for row in self.catalog if row["source"] == "v3"],
            [row["id"] for row in rows(V3) if row["split"] == "train"],
        )
        by_id = {row["id"]: row for row in self.catalog}
        self.assertEqual(len(by_id), 273)
        self.assertEqual(
            {(row["id"], row["skill"]) for row in self.catalog if row["task"] is None},
            {("sim-hold", "hold"), ("sim-place", "place")},
        )
        for row in rows(V3):
            if row["split"] != "train":
                self.assertNotIn(row["id"], by_id)
                continue
            scene = by_id[row["id"]]
            self.assertEqual(scene["source"], "v3")
            self.assertIn(row["capability_description"], scene["phrases"])
            self.assertTrue(set(row.get("commands") or [row["command"]]) <= set(scene["phrases"]))
            if scene["task"]:
                self.assertEqual(scene["task"]["preset"], row["id"])
                self.assertEqual(scene["task"]["command"], row.get("command") or row["prompt"])

    def test_expanded_candidates_keep_descriptions_and_original_commands(self):
        by_id = {row["id"]: row for row in self.catalog}
        for row in rows(EXPANDED / "capabilities.jsonl"):
            if row["split"] != "train":
                self.assertNotIn(row["id"], by_id)
                continue
            scene = by_id[row["id"]]
            candidates = description_candidates(scene)
            self.assertIn((row["capability_description"], row["command"]), candidates)
            self.assertIn((row["command"], row["command"]), candidates)

    def test_short_expanded_candidates_keep_layout_details(self):
        by_id = {row["id"]: row for row in self.catalog}
        bowl = by_id["synth-purple-cube-white-bowl-left-checker"]
        candidates = dict(description_candidates(bowl))
        self.assertEqual(
            candidates["Put a purple cube in the white bowl on the left."],
            bowl["task"]["command"],
        )
        self.assertIn("Move a purple cube from a checkered table to the white bowl on the left.", candidates)
        block = by_id["synth-red-block-hold-left-plain"]
        candidates = dict(description_candidates(block))
        self.assertEqual(candidates["Lift a red block."], block["task"]["command"])
        self.assertIn("Pick up a red block from a plain table.", candidates)

    def test_complex_aliases_preserve_represented_commands(self):
        by_id = {row["id"]: row for row in self.catalog}
        screwdriver = dict(description_candidates(by_id["screwdriver-placement"]))
        self.assertEqual(
            screwdriver["put a screwdriver on a black square"],
            "Grip screwdriver and put onto black square.",
        )
        self.assertEqual(
            screwdriver["Grip screwdriver and put onto black square."],
            "Grip screwdriver and put onto black square.",
        )
        water = dict(description_candidates(by_id["refill-water"]))
        self.assertIn("dispenser", water["refill a water cup"])
        bananas = dict(description_candidates(by_id["bananas-plate"]))
        self.assertEqual(bananas["sort fruit onto a plate"], by_id["bananas-plate"]["task"]["command"])

    def test_unrepresented_secondary_commands_are_excluded(self):
        for row in self.catalog:
            candidates = dict(description_candidates(row))
            with self.subTest(id=row["id"]):
                self.assertTrue(candidates)
                self.assertIn(row["phrases"][0], candidates)
                self.assertTrue(set(candidates).isdisjoint(row.get("unrepresented_commands", ())))
                self.assertNotIn(row["id"], candidates)

    def test_canonical_scenes_use_clear_phrases_and_no_alternate_command(self):
        by_id = {row["id"]: row for row in self.catalog}
        hold = dict(description_candidates(by_id["sim-hold"]))
        place = dict(description_candidates(by_id["sim-place"]))
        self.assertTrue({"hold the red cube", "hold red cube"} <= hold.keys())
        self.assertTrue({"put the red cube in the red tray", "put red cube in red tray"} <= place.keys())
        self.assertNotIn("Pick up the red cube.", place)
        self.assertEqual(set(hold.values()) | set(place.values()), {None})
