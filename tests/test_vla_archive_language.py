"""Ensure a capability always names one setting and never uses simulator observations."""

import re
import unittest
from pathlib import Path
from types import SimpleNamespace

from weight_space_decoder import (
    vla_archive,
    vla_archive_language,
    vla_encoder,
    vla_language,
)
from weight_space_decoder.general_layouts import GROUPS

SPLITS = {"train": 32, "tune": 4, "test": 6}


class ArchiveLanguageTests(unittest.TestCase):
    def test_only_documented_capability_is_required(self):
        text = ("A model that can pick up blue cubes on a plain table and "
                "put them in a gray box on the left.")
        record = SimpleNamespace(group="box", task={"capability_description": text})
        rows = {s: vla_archive_language.prompts(record, s) for s in SPLITS}
        self.assertEqual(rows["train"][0], text)
        self.assertEqual(len({p for split in rows.values() for p in split}), sum(SPLITS.values()))
        for split, count in SPLITS.items():
            self.assertEqual(len(rows[split]), count)
            surface = {
                "train": "plain table", "tune": "solid-colored tabletop", "test": "table with no pattern",
            }[split]
            for phrase in rows[split]:
                for detail in ("blue cube", surface, "gray box", "left"):
                    self.assertIn(detail, phrase)
        # Vary the verb and clause order while holding the intended result fixed.
        self.assertTrue(any(p.startswith("Carry the blue cube") for p in rows["train"]))
        self.assertTrue(any(p.startswith("The blue cube is") for p in rows["train"]))
        self.assertFalse(any("transfer the blue cube" in p for p in rows["train"]))
        self.assertTrue(any("transfer the blue cube" in p for p in rows["tune"]))

    def test_specific_requested_turn_is_preserved_without_angle_of_the_arm(self):
        text = (
            "A model that can grip the orange dial on the near center-right, turn it "
            "90 degrees counterclockwise and leave its white pointer aligned with the gold mark."
        )
        record = SimpleNamespace(group="rotate", task={
            "capability_description": text, "command": "private", "pan": 0.18, "id": "example_id",
        })
        for split in SPLITS:
            for phrase in vla_archive_language.prompts(record, split):
                self.assertIn("orange dial", phrase)
                if split == "test":
                    self.assertRegex(phrase, "close by|toward the front")
                    self.assertIn("just right of center", phrase)
                else:
                    self.assertIn("near center-right", phrase)
                self.assertIn("90 degrees counterclockwise", phrase)
                self.assertNotRegex(phrase, r"private|example_id|0\.18")

    @unittest.skipUnless(
        Path(".runs/weightgen/data/fit.pt").is_file()
        and Path(".runs/expanded592/skills.pt").is_file()
        and (vla_encoder.DIRECTORY / "tokenizer.json").is_file(),
        "Requires both local training archives and the frozen tokenizer",
    )
    def test_all_archive_requests_are_distinct_and_fit_without_truncation(self):
        from tokenizers import Tokenizer

        tokenizer = Tokenizer.from_file(str(vla_encoder.DIRECTORY / "tokenizer.json"))
        tokenizer.no_truncation()
        tokenizer.no_padding()
        records = vla_archive.records()
        reserved = [
            p for group in (*GROUPS, "sort_boxes") for split in SPLITS
            for p in vla_language.prompts(group, split)
        ]
        reserved.extend(r.task["command"] for r in records)
        seen = {tuple(t.ids) for t in tokenizer.encode_batch(reserved)}
        earlier_sentences = set()
        details = r"\b(?:left|right|red|orange|yellow|green|blue|purple|pink|white|gray|black|brown)\b"
        for split, count in SPLITS.items():
            phrases = []
            for record in records:
                rows = vla_archive_language.prompts(record, split)
                self.assertEqual(len(rows), count)
                original = record.task["capability_description"]
                requested = r"\d+ (?:cm|degrees (?:counter)?clockwise)"
                required = set(re.findall(details, original))
                for row in rows:
                    self.assertEqual(re.findall(requested, row), re.findall(requested, original))
                    self.assertNotRegex(re.sub(requested, "", row), r"[\d_]|\. [a-z]")
                    if split != "train":
                        self.assertTrue(required.issubset(re.findall(details, row.lower())), row)
                phrases.extend(rows)
            # Even a unique request can repeat an entire setting from a prior split.
            sentences = {
                tuple(re.findall(r"\w+", s.lower()))
                for phrase in phrases for s in re.split(r"[.?!]", phrase) if s.strip()
            }
            self.assertFalse(earlier_sentences & sentences)
            earlier_sentences.update(sentences)
            ids = {tuple(t.ids) for t in tokenizer.encode_batch(phrases)}
            self.assertEqual(len(ids), 592 * count)
            self.assertLessEqual(max(map(len, ids)), 77)
            self.assertTrue(seen.isdisjoint(ids))
            seen.update(ids)
