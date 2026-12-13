"""Verify that each unseen pull changes only distance, text, and target location."""

import re
import unittest

from weight_space_decoder.probe_pull import pairs
from weight_space_decoder.skill_pull import tasks


class PullProbeTests(unittest.TestCase):
    def test_reproducible_sample_and_unseen_prompts(self):
        catalog = tasks()
        sample = pairs()
        self.assertEqual(sample, pairs())
        self.assertEqual(len(sample), 30)
        known, novel = zip(*sample)
        self.assertTrue(all(t in catalog for t in known))
        for key in ("id", "capability_description", "command"):
            self.assertEqual(len({t[key] for t in known + novel}), 60)
            self.assertTrue({t[key] for t in novel}.isdisjoint(t[key] for t in catalog))
        for key in ("pan", "object", "start_radius"):
            self.assertEqual({t[key] for t in novel}, {t[key] for t in catalog})

    def test_labels_and_physical_distances_match(self):
        trained = {round(1000 * (t["start_radius"] - t["goal_radius"])) for t in tasks()}
        distances = set()
        for known, novel in pairs():
            for key in ("object", "pan", "behavior", "table", "start_radius"):
                self.assertEqual(known[key], novel[key])
            self.assertGreater(abs(known["goal_radius"] - novel["goal_radius"]), .012)
            mm = round((novel["start_radius"] - novel["goal_radius"]) * 1000)
            distances.add(mm)
            self.assertTrue(min(trained) < mm < max(trained))
            self.assertNotIn(mm, trained)
            for key in ("command", "capability_description"):
                expected = re.sub(r"\b\d+ cm\b", f"{mm / 10:g} cm", known[key])
                self.assertEqual(novel[key], expected)
                self.assertAlmostEqual(float(re.search(r"([\d.]+) cm", novel[key])[1]) / 100,
                                       novel["start_radius"] - novel["goal_radius"])
        self.assertEqual(distances, {55, 60, 65, 80})
