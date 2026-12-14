"""Check separate generator and live language, including pairs on the same pad layout."""

import re
import unittest
from importlib.util import find_spec
from itertools import permutations

import numpy as np

from weight_space_decoder import (
    general_prompts,
    vla_contrast,
    vla_data,
    vla_encoder,
    vla_language,
)
from weight_space_decoder.general_layouts import GROUPS
from weight_space_decoder.so101 import ASSETS
from weight_space_decoder.synthetic_expansion import PALETTE

GROUPS = (*GROUPS, "sort_boxes")


class LanguageTests(unittest.TestCase):
    def test_balanced_capabilities_and_disjoint_splits(self):
        seen = set()
        for group in GROUPS:
            for split, n in (("train", 32), ("tune", 4), ("test", 6)):
                rows = vla_language.prompts(group, split)
                self.assertEqual(len(rows), n)
                old = general_prompts.prompts(group, split)
                self.assertEqual(rows[0], old[0])
                if split != "train":
                    self.assertEqual(rows[:-1], old)
                for row in rows:
                    key = re.sub("[^a-z0-9]", "", row.lower())
                    self.assertTrue(key)
                    self.assertNotIn(key, seen, row)
                    self.assertNotRegex(row, r"degrees|radians|\d+\.\d+|_")
                    seen.add(key)
                rows.clear()
                self.assertEqual(vla_language.prompts(group, split)[0], old[0])

    def test_commands_are_independent_of_layout_and_distinguish_order(self):
        self.assertEqual(len(set(vla_language.systems())), 3)
        for group in GROUPS:
            controls = vla_language.commands(group)
            self.assertEqual(controls[0], general_prompts.prompts(group, "train")[0])
            self.assertEqual(len(set(controls)), 3)
            for sentence in controls:
                self.assertNotRegex(sentence, r"\d|left|right|degrees|radians|_")
        for group, colors in (("sort", ["red", "blue"]), ("sort_three", ["green", "red", "blue"])):
            seen = set()
            for order in permutations(colors):
                variants = vla_language.commands(group, order)
                for sentence in variants:
                    self.assertIn(f"{order[0]} first", sentence)
                    if len(colors) == 3:
                        self.assertIn(f"then {order[1]}", sentence)
                    self.assertNotIn(sentence, seen)
                    seen.add(sentence)
        with self.assertRaises(ValueError):
            vla_language.commands("sort", ["red", "red"])

    @unittest.skipUnless(
        all((vla_encoder.DIRECTORY / f).exists() for f in vla_encoder.FILES),
        "Requires pinned local TinyCLIP files",
    )
    def test_frozen_tokenizer_preserves_full_phrases_and_reserved_text(self):
        model, tokenizer = vla_encoder._shared()
        splits = {
            split: [p for group in GROUPS for p in vla_language.prompts(group, split)]
            for split in ("train", "tune", "test")
        }
        controls = [x for group in GROUPS for x in vla_language.commands(group)]
        controls.extend(vla_language.systems())
        for group, n in (("sort", 2), ("sort_three", 3)):
            for order in permutations((*PALETTE, "pink"), n):
                controls.extend(vla_language.commands(group, order))
        splits["live"] = list(set(controls))
        ids = {}
        for split, rows in splits.items():
            encoded = {tuple(tokens.ids) for tokens in tokenizer.encode_batch(rows)}
            self.assertEqual(len(encoded), len(rows))
            self.assertLessEqual(max(map(len, encoded)), model.config.text_config.max_position_embeddings)
            ids[split] = encoded
        self.assertTrue(ids["test"].isdisjoint(ids["tune"]))
        self.assertTrue((ids["tune"] | ids["test"]).isdisjoint(ids["train"] | ids["live"]))


class ContrastTests(unittest.TestCase):
    def test_moves_are_reordered_without_reversing_time_within_a_pickup(self):
        order = ("red", "blue", "orange")
        original = np.arange(450 * 6).reshape(450, 6)
        copy = original.copy()
        reverse = vla_contrast.reverse_actions(original, order)
        np.testing.assert_array_equal(original, copy)
        for i in range(3):
            np.testing.assert_array_equal(
                reverse[150*i:150*(i+1)], original[150*(2-i):150*(3-i)]
            )
        with self.assertRaises(ValueError):
            vla_contrast.reverse_actions(original[:-1], order)

    def test_success_needs_stable_placements_and_correct_measured_lift_order(self):
        rows = [
            {"color": "red", "success": True, "lifted_at_frame": 200},
            {"color": "blue", "success": True, "lifted_at_frame": 50},
        ]
        metrics = {"objects": rows, "success": False}
        self.assertTrue(vla_contrast.completed(metrics, ["blue", "red"]))
        self.assertFalse(vla_contrast.completed(metrics, ["red", "blue"]))
        rows[0]["success"] = False
        self.assertFalse(vla_contrast.completed(metrics, ["blue", "red"]))

    @unittest.skipUnless(
        find_spec("mujoco") and (ASSETS / "so101.xml").is_file(),
        "Requires local MuJoCo and SO-101 assets",
    )
    def test_both_orders_achievable_from_identical_camera_views(self):
        for group in ("sort", "sort_three"):
            examples = []
            for reverse in (False, True):
                rows = list(vla_data.episodes(group, "train", [0], paired=True, reverse=reverse))
                examples.append(rows[0][1])
            forward, backward = examples
            self.assertTrue(forward["success"] and backward["success"])
            self.assertEqual(forward["order"], backward["order"][::-1])
            for key in ("front", "wrist"):
                np.testing.assert_array_equal(forward[key][0], backward[key][0])
                self.assertFalse(np.array_equal(forward[key], backward[key]))
            self.assertFalse(np.array_equal(forward["actions"], backward["actions"]))
