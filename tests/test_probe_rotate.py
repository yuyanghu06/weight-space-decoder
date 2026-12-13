"""Check the rotation probe independently of any trained policy."""

from collections import Counter
import unittest

from weight_space_decoder.probe_rotate import pairs
from weight_space_decoder.skill_rotate import tasks


class RotationProbeTests(unittest.TestCase):
    def test_reproducible_unique_pairs_cover_the_catalog_and_both_directions(self):
        catalog = tasks()
        selected = pairs()
        self.assertEqual(len(selected), 30)
        self.assertEqual(selected, pairs())
        seen, unseen = zip(*selected)
        for task in seen:
            self.assertIn(task, catalog)
        for field in ("id", "command", "capability_description"):
            self.assertEqual(len({t[field] for t in (*seen, *unseen)}), 60)
            self.assertTrue({t[field] for t in unseen}.isdisjoint(t[field] for t in catalog))
        self.assertEqual({(t["pan"], t["radius"]) for t in unseen},
                         {(t["pan"], t["radius"]) for t in catalog})
        self.assertEqual(Counter(t["degrees"] for t in unseen),
                         {d: 5 for d in (-105, -75, -45, 45, 75, 105)})
        self.assertEqual(len({(t["color"], t["degrees"]) for t in unseen}), 30)

    def test_only_the_amount_of_turn_changes(self):
        for seen, unseen in pairs():
            with self.subTest(task=unseen["id"]):
                old, new = seen["degrees"], unseen["degrees"]
                self.assertEqual(abs(old - new), 15)
                self.assertGreater(old * new, 0)
                direction = "counterclockwise" if new > 0 else "clockwise"
                self.assertEqual(unseen["id"], f"rotate-{seen['color']}-{abs(new)}-{direction}")
                for field in ("capability_description", "command"):
                    turn = f"{abs(new)} degrees {direction}"
                    self.assertIn(turn, unseen[field])
                    self.assertEqual(unseen[field].replace(turn, f"{abs(old)} degrees {direction}"),
                                     seen[field])
                for key in seen.keys() - {"id", "degrees", "capability_description", "command"}:
                    self.assertEqual(unseen[key], seen[key])
