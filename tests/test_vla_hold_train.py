"""Paired demonstrations share a physical pickup before learning different goals."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from weight_space_decoder import vla_hold_train as paired


class PairedTrainingTests(unittest.TestCase):
    def test_joint_fit_uses_pairs_from_the_first_epoch_and_preserves_guard(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        original = root / "dense/features"
        paired_data = root / "two_goals/features"
        original.mkdir(parents=True)
        paired_data.mkdir(parents=True)
        for name in ("box-train-00000", "box-train-00032-offset", "box-guard-15000"):
            (original / f"{name}.pt").touch()
        for name in ("box-train-00000", "box-train-00000-hold", "box-guard-15000"):
            (paired_data / f"{name}.pt").touch()
        output = root / "two_goals/redirect/fresh"
        output.mkdir(parents=True)
        (output / "box-switch.json").write_text(json.dumps({"summary": {}, "paired": {}}))
        with (
            patch.object(paired, "collect"),
            patch.object(paired, "add_redirects") as corrections,
            patch.object(paired.vla_train, "train") as fit,
            patch.object(paired.vla_validate, "check"),
        ):
            self.assertEqual(paired.paired_fit("box", root), output)
        corrections.assert_called_once_with("box", paired_data.parent, output.parent)
        options = fit.call_args.kwargs
        self.assertNotIn("resume_from", options)
        self.assertTrue(options["switch_commands"] and options["frame_balanced"])
        self.assertEqual(options["motion_weight"], 64)
        self.assertEqual(options["hold_examples"], original.parent)
        features = options["root"] / "features"
        for p in paired_data.iterdir():
            self.assertTrue(p.samefile(features / p.name))
        self.assertTrue((features / "box-train-00032-offset.pt").is_file())

    def test_replays_archived_prefix_before_capturing_new_views(self):
        targets = np.full((150, 6), 0.33)
        desired = torch.tensor(targets, dtype=torch.float32)
        desired[62:] = 0.7
        placement = {
            "actions": desired,
            "archive_id": "test",
            "channels_sha256": "fixed",
            "images": torch.zeros(150, 2, 64, 32),
        }
        observed = []
        sim = SimpleNamespace(expert_targets=lambda: targets, step=observed.append)
        with (
            patch.object(
                paired.vla_data,
                "record",
                return_value={
                    "front": None,
                    "wrist": None,
                    "success": True,
                },
            ) as record,
            patch.object(
                paired.vla_cache, "_encode", return_value=torch.ones(88, 2, 64, 32)
            ),
        ):
            row = paired.held_demo(sim, placement, None, None, None)
        self.assertEqual(row["shared_turns"], 62)
        np.testing.assert_array_equal(np.array(observed), desired[:62].numpy())
        np.testing.assert_array_equal(
            record.call_args.args[2], targets[62:].astype(np.float32)
        )
        self.assertEqual(record.call_args.kwargs["settle"], 300)
        self.assertTrue(row["hold_instead"])
        self.assertTrue(torch.equal(row["images"][:62], placement["images"][:62]))
        self.assertTrue(row["images"][62:].eq(1).all())
        self.assertFalse(torch.equal(row["actions"][62:], placement["actions"][62:]))

    def test_rejects_a_different_pickup(self):
        sim = SimpleNamespace(expert_targets=lambda: np.zeros((150, 6)))
        with self.assertRaisesRegex(ValueError, "same pickup"):
            paired.held_demo(sim, {"actions": torch.ones(150, 6)}, None, None, None)

    def test_recovery_uses_only_the_opposite_history_before_the_correction(self):
        actions = np.ones((150, 6))
        lifts = actions.copy()
        lifts[62:] = 0.0
        place = {
            "actions": torch.tensor(actions).float(), "images": torch.ones(150, 2),
            "channels_sha256": "projection", "encoder": "fixed",
        }
        hold = dict(
            place, actions=torch.tensor(lifts).float(), images=torch.zeros(150, 2),
            shared_turns=62,
        )
        for want_hold in (True, False):
            observed = []
            sim = SimpleNamespace(
                kind="box", expert_targets=lambda: lifts, step=observed.append,
                metrics=lambda value=want_hold: {"success": value},
            )
            row = paired.redirect(sim, place, hold, actions, want_hold=want_hold)
            self.assertEqual(sim.kind, "hold" if want_hold else "box")
            self.assertEqual(row["success"], want_hold)
            self.assertEqual(row["hold_instead"], want_hold)
            self.assertEqual(len(observed), 450)
            self.assertEqual(row["corrected_at"], 74)
            before, after = (place, hold) if want_hold else (hold, place)
            self.assertTrue(torch.equal(row["images"], before["images"][:75]))
            self.assertTrue(torch.equal(row["actions"], after["actions"][:75]))
            np.testing.assert_array_equal(observed[:74], before["actions"][:74].numpy())
            np.testing.assert_array_equal(observed[74:150], after["actions"][74:].numpy())
