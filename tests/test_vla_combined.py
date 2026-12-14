"""Resume broad fits from a portable copy, without rendering or training."""

import json
import os
import unittest
from hashlib import sha256
from pathlib import Path, PureWindowsPath
from tempfile import TemporaryDirectory
from unittest.mock import patch

from weight_space_decoder import vla_combined as combined


def _write(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record))


def _report(folder, group, training, **options):
    folder.mkdir(parents=True, exist_ok=True)
    policy = folder / f"{group}.safetensors"
    policy.write_bytes(folder.name.encode())
    report = dict(
        group=group,
        converged=True,
        sha256=sha256(policy.read_bytes()).hexdigest(),
        train=[{"file": name} for name in training],
        guard=[{"file": f"{group}-guard-15000.pt"}],
        **options,
    )
    _write(policy.with_suffix(".json"), report)
    policy.with_suffix(".jsonl").write_text("epochs")
    return report


def _score(policy, group, output, *, split="guard", start=230_000, count=5, wins=0):
    digest = sha256(policy.read_bytes()).hexdigest()
    trials = [
        {
            "condition": "normal",
            "sha256": digest,
            "success": i < wins,
            "index": start + i,
            "seed": combined.vla_validate._seed(group, start + i),
        }
        for i in range(count)
    ]
    result = {
        "group": group,
        "sha256": digest,
        "split": split,
        "trials": trials,
        "summary": {"normal": {"successes": wins, "trials": count}},
    }
    _write(output, result)
    return result


class CombinedTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())) / "copied VLA"
        self.initial = self.root / "extended"
        self.work = self.root / "combined"
        self.fit = self.enterContext(
            patch.object(combined.vla_train, "train", side_effect=self.train)
        )
        self.fill = self.enterContext(
            patch.object(
                combined.vla_expand, "_fill_recordings", side_effect=self.record
            )
        )
        self.collect = self.enterContext(
            patch.object(combined.vla_corrections, "collect", side_effect=self.recover)
        )
        self.capture = self.enterContext(
            patch.object(combined.vla_cache, "prepare_dense", side_effect=self.extra)
        )
        self.follow = self.enterContext(
            patch.object(combined.vla_evaluate, "evaluate", side_effect=self.evaluate)
        )
        self.enterContext(patch.object(combined.torch, "set_num_threads"))
        self.enterContext(patch.dict(os.environ, WSD_VLA_DEVICE="cuda"))

    def sources(self, group):
        prior = _report(self.initial, group, [f"{group}-train-00000.pt"])
        _score(
            self.initial / f"{group}.safetensors",
            group,
            self.initial / f"simulation/{group}.json",
        )
        self.digest = prior["sha256"]
        self.names = list(combined._recoveries(group, self.digest).values())
        required = [self.names[0]]
        if group in combined.EXTRA:
            required.append(f"{group}-train-00512.pt")
        _report(
            self.root / "practice/continue",
            group,
            required,
            previous_sha256=self.digest,
        )
        return prior

    def record(self, group, root, scratch):
        self.assertEqual(scratch.parent, self.work)
        features = scratch / "dense/features"
        features.mkdir(parents=True)
        (features / f"{group}-train-00000.pt").touch()
        (features / f"{group}-guard-15000.pt").touch()
        return features.parent

    def recover(self, policy, group, start, count, *, root, burst):
        self.assertEqual(policy, self.initial / f"{group}.safetensors")
        self.assertEqual((count, burst), (64, 4))
        for offset, name in enumerate(self.names):
            # The old successful recovery fails now. Another layout is newly successful.
            row = {
                "group": group,
                "index": start + offset,
                "split": "train",
                "starting_policy": self.digest,
                "burst": burst,
                "assisted": True,
                "success": offset == 1,
            }
            _write((root / "dense/corrections" / name).with_suffix(".json"), row)
            if row["success"]:
                (root / "dense/features" / name).touch()

    def extra(self, scratch, groups, split, start, count, batch):
        self.assertEqual((split, start, count, batch), ("train", 512, 512, 48))
        (scratch / "dense/features" / f"{groups[0]}-train-00512.pt").touch()

    def train(self, group, root, output, **options):
        self.assertEqual(os.environ["WSD_VLA_DEVICE"], "cuda")
        self.assertTrue(options["frame_balanced"])
        self.assertEqual(options["motion_weight"], 64.0)
        self.assertEqual(options["label_pad_order"], group in combined.PADS)
        if output.name == "continue":
            self.assertEqual(options.pop("resume_from"), self.initial)
            self.assertEqual(options.pop("lr"), 0.0003)
            options["previous_sha256"] = self.digest
        else:
            self.assertNotIn("resume_from", options)
        names = [p.name for p in (root / "features").glob(f"{group}-train-*.pt")]
        self.assertNotIn(self.names[0], names)
        self.assertIn(self.names[1], names)
        _report(output, group, names, root=str(PureWindowsPath(root)), **options)

    def evaluate(self, policy, group, path, **options):
        # Only the second fit passes. Follow-up results are separate from selection.
        wins = 4 if path.parent.parent.name == "refit" else 0
        return _score(policy, group, path, wins=wins, **options)

    def test_windows_retry_and_changed_recovery_successes(self):
        self.sources("push")
        original = (self.work / "corrections" / self.names[0]).with_suffix(".json")
        _write(original, {"success": True})
        combined.run(["push"], self.root)
        self.assertEqual(self.fit.call_count, 2)
        self.assertEqual(self.collect.call_args.args[2:], (512, 64))
        self.assertEqual(self.capture.call_count, 1)
        self.assertEqual(
            self.follow.call_args.kwargs,
            {"split": "guard", "start": 231000, "count": 10},
        )
        self.assertTrue(combined.vla_validate.accepted(self.root / "selected", "push"))
        self.assertEqual(json.loads(original.read_text()), {"success": True})
        audit = next((self.work / "replays").glob("*.json"))
        result = json.loads(audit.read_text())
        self.assertEqual((result["lost"], result["gained"]), ([512], [513]))
        self.assertEqual(len(result["attempts"]), 64)
        self.assertFalse(self.fill.call_args.args[2].exists())
        combined.run(["push"], self.root)
        self.assertEqual(self.fill.call_count, 1)

    def test_resume_completed_pad_fits_without_regeneration(self):
        self.sources("sort_three")
        self.follow.side_effect = _score
        combined.run(["sort_three"], self.root)
        self.assertEqual(self.collect.call_args.args[2], 128)
        self.capture.assert_not_called()
        self.assertFalse((self.work / "sort_three-additional.json").exists())
        combined.run(["sort_three"], self.root)
        self.assertEqual(self.fill.call_count, 1)
        self.assertEqual(self.fit.call_count, 2)
        self.assertEqual(self.follow.call_count, 2)

    def test_missing_recording_or_failed_recovery_with_clip_rejected(self):
        self.sources("tool")
        self.collect.side_effect = None
        with self.assertRaises(FileNotFoundError):
            combined.run(["tool"], self.root)
        self.assertEqual(self.collect.call_args.args[2], 192)

        def invalid(*args, **kwargs):
            self.recover(*args, **kwargs)
            (kwargs["root"] / "dense/features" / self.names[0]).touch()

        self.collect.side_effect = invalid
        with self.assertRaisesRegex(ValueError, "Recovery result"):
            combined.run(["tool"], self.root)
        self.fit.assert_not_called()

    def test_previous_fit_and_all_source_recordings_required(self):
        self.sources("push")
        self.capture.side_effect = None
        with self.assertRaisesRegex(ValueError, "push-train-00512"):
            combined.run(["push"], self.root)
        (self.initial / "push.safetensors").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "unchanged"):
            combined.run(["push"], self.root)
        self.fit.assert_not_called()

    def test_requires_completed_box_practice_before_rendering(self):
        self.sources("sort_boxes")
        with self.assertRaisesRegex(FileNotFoundError, "practice/refit"):
            combined.run(["sort_boxes"], self.root)
        self.fill.assert_not_called()
