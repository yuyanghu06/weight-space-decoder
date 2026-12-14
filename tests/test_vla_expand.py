"""Check the new data cannot replace previous demonstrations or validations."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from weight_space_decoder import vla_expand


class ExpansionTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.directory = self.root / "dense" / "features"
        self.directory.mkdir(parents=True)
        (self.root / "dense" / "channels.pt").write_bytes(b"frozen")

    def test_retains_previous_data_and_samples_fresh_sequences(self):
        examples = ["ball-train-00191-correction-abc-1.pt", "ball-guard-15000.pt"]
        for name in [*examples, "ball-test-00001.pt", "box-train-00022.pt"]:
            (self.directory / name).touch()
        with patch.object(vla_expand.vla_cache, "prepare_dense") as capture:
            target = vla_expand.prepare("ball", self.root)
        self.assertEqual(
            {f.name for f in (target / "features").iterdir()}, set(examples)
        )
        self.assertTrue(
            (target / "channels.pt").samefile(self.root / "dense" / "channels.pt")
        )
        self.assertEqual(capture.call_args.args[1:], (["ball"], "train", 192, 64))

    def test_paired_pad_examples_use_disjoint_indices(self):
        with patch.object(vla_expand.vla_cache, "prepare_dense") as capture:
            vla_expand.prepare("sort_three", self.root)
        first, second = capture.call_args_list
        self.assertEqual(first.args[2:], ("train", 128, 32))
        self.assertEqual(second.args[2:], ("train", 160, 16))
        self.assertTrue(second.kwargs["paired"])

    def test_accepted_group_is_skipped(self):
        with (
            patch.object(vla_expand.vla_validate, "accepted", return_value="digest"),
            patch.object(vla_expand, "prepare") as prepare,
        ):
            vla_expand.expand("hold", self.root)
            prepare.assert_not_called()

    def test_extended_preserves_paired_clips_and_stays_within_archive(self):
        features = self.root / "diverse/dense/features"
        features.mkdir(parents=True)
        (features.parent / "channels.pt").write_bytes(b"frozen")
        for suffix in ("train-00016", "train-00016-reverse", "guard-15000", "test-00000"):
            (features / f"sort_three-{suffix}.pt").touch()
        with (
            patch.object(vla_expand.vla_data, "_labels", return_value=range(192)),
            patch.object(vla_expand.vla_cache, "prepare_dense") as collect,
        ):
            result = vla_expand._fill_recordings("sort_three", self.root, self.root / "extra")
        self.assertEqual([c.args[3:] for c in collect.call_args_list],
                         [(0, 16), (24, 136), (176, 16)])
        for source in features.iterdir():
            copy = result / "features" / source.name
            if "test" in source.name:
                self.assertFalse(copy.exists())
            else:
                self.assertTrue(copy.samefile(source))

    def test_extended_cleans_only_private_views_and_retains_source(self):
        report = self.root / "diverse/teachers/simulation/pull.json"
        report.parent.mkdir(parents=True)
        report.touch()
        with (
            patch.object(vla_expand.vla_validate, "accepted", return_value=None),
            patch.object(vla_expand, "_fill_recordings", side_effect=lambda g,r,t: t) as prepare,
            patch.object(vla_expand.vla_train, "train") as train,
            patch.object(vla_expand.vla_validate, "check"),
            patch.object(vla_expand.vla_validate, "assemble"),
        ):
            vla_expand.extended("pull", self.root)
        scratch = prepare.call_args.args[2]
        self.assertEqual(train.call_args.kwargs["root"], scratch)
        self.assertFalse(scratch.exists())
        self.assertTrue(report.exists())
