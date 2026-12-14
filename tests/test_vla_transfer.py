"""Exercise local specialist transfers using only temporary files and synthetic scores."""

import io
import json
import sys
import unittest
from contextlib import redirect_stdout
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
from filelock import FileLock, Timeout

from weight_space_decoder import vla_archive, vla_policy, vla_runtime
from weight_space_decoder import vla_archive_eval as ev
from weight_space_decoder import vla_transfer as transfer
from weight_space_decoder.vla_encoder import VISION_WIDTH


class TransferTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.source = self.root / "worker" / "archive"
        self.bundle = self.root / "review"
        self.destination = self.root / "receiver" / "archive"
        self.ids = self.root / "ids.txt"
        self.ids.write_bytes(b"\xef\xbb\xbfalpha\r\nbeta\r\n")
        self.records = [
            vla_archive.Record(
                name, "hold", {}, tuple(range(start, start + 50)), torch.empty(0)
            )
            for name, start in (("alpha", 0), ("beta", 100))
        ]
        self.enterContext(
            patch.object(vla_archive, "records", return_value=self.records)
        )
        self.channels = torch.eye(VISION_WIDTH, 32)
        self.weights = vla_policy.pack(vla_policy.VLA().state_dict(), self.channels)
        self._evidence(self.source / "selected", self.records[0], 4)
        for attempt, wins in zip(transfer.ATTEMPTS, (0, 1, 3), strict=True):
            self._evidence(self.source / attempt, self.records[1], wins)

    def _evidence(self, folder, record, wins):
        (folder / "simulation").mkdir(parents=True, exist_ok=True)
        path = folder / f"{record.id}.safetensors"
        vla_policy.save(self.weights, path)
        digest = sha256(path.read_bytes()).hexdigest()
        rows = [{"seed": s, "archive_id": record.id} for s in record.seeds]
        common = {"teacher_id": record.id, "group": record.group, "sha256": digest}
        fit = dict(
            common,
            converged=True,
            epochs=2,
            best_epoch=1,
            motion_weight=dict(ev.RETRIES).get(folder.name, 8.0),
            channels_sha256=vla_policy.channels_sha256(self.channels),
            train=rows[:40],
            guard=rows[40:],
        )
        path.with_suffix(".json").write_text(json.dumps(fit))
        history = [
            {"group": "hold", "epoch": i, "best_epoch": 1, "converged": i == 2}
            for i in (1, 2)
        ]
        path.with_suffix(".jsonl").write_bytes(
            "".join(json.dumps(row) + "\r\n" for row in history).encode()
        )
        trials = []
        for i, seed in enumerate(ev._seeds(record)):
            win = i < wins
            measured = vla_runtime._result(
                "hold",
                {
                    "success": win,
                    "goal_xy_m": None,
                    "both_jaws_contact": win,
                    "grasped_lift_3cm": win,
                    "hold_seconds": int(win),
                },
            )
            trials.append(
                dict(
                    measured,
                    sha256=digest,
                    seed=seed,
                    system=vla_policy.DEFAULT_SYSTEM,
                    instruction=ev._command(record)[0],
                )
            )
        report = dict(common, split="guard", successes=wins, trials=trials)
        (folder / "simulation" / f"{record.id}.json").write_text(json.dumps(report))

    def _export(self):
        return transfer.transfer("export", self.ids, self.bundle, self.source)

    def _import(self):
        return transfer.transfer("import", self.ids, self.bundle, self.destination)

    def test_round_trip_honors_bom_windows_lines_and_keeps_evidence_bytes(self):
        (self.source / "private.txt").write_text("leave it")
        for mode, folder, flag in (
            ("export", self.source, "--output"),
            ("import", self.destination, "--input"),
        ):
            argv = [
                "vla_transfer",
                mode,
                "--archive",
                str(folder),
                "--ids-file",
                str(self.ids),
                flag,
                str(self.bundle),
            ]
            with patch.object(sys, "argv", argv), redirect_stdout(io.StringIO()) as log:
                transfer.main()
            self.assertIn("1 accepted, 1 failed", log.getvalue())
        manifest = json.loads((self.bundle / "manifest.json").read_text())
        self.assertEqual(len(manifest["files"]), 16)
        for name, digest in manifest["files"].items():
            data = (self.source / name).read_bytes()
            self.assertEqual(sha256(data).hexdigest(), digest)
            self.assertEqual((self.destination / name).read_bytes(), data)
        self.assertFalse((self.destination / "private.txt").exists())
        self.assertFalse((self.bundle / "private.txt").exists())
        self.assertTrue(ev.accepted(self.destination / "selected", self.records[0]))
        self.assertTrue(ev.failed_attempts(self.destination, self.records[1]))
        with self.assertRaises(FileExistsError):
            self._import()
        with self.assertRaises(FileExistsError):
            self._export()

    def test_reject_unknown_duplicate_empty_or_incomplete_lists(self):
        for text in ("../alpha", "alpha\nalpha\n", "  \n"):
            self.ids.write_text(text)
            with self.assertRaises(ValueError):
                self._export()
        self.ids.write_text("alpha\nbeta")
        self._export()
        self.ids.write_text("alpha")
        with self.assertRaisesRegex(ValueError, "manifest"):
            self._import()
        self.assertFalse(self.destination.exists())

    def test_missing_evidence_or_truncated_log_blocks_entire_export(self):
        path = self.source / "steady/beta.jsonl"
        original = path.read_bytes()
        for data in (b"", original.splitlines()[0], None):
            if data is None:
                path.unlink()
            else:
                path.write_bytes(data)
            with self.assertRaises(ValueError):
                self._export()
            self.assertFalse(self.bundle.exists())

    def test_cannot_promote_a_failed_attempt_or_misreport_simulation_wins(self):
        self._evidence(self.source / "position", self.records[1], 5)
        with self.assertRaisesRegex(ValueError, "failed simulation"):
            self._export()
        report = self.source / "selected/simulation/alpha.json"
        scores = json.loads(report.read_text())
        scores["successes"] += 1
        report.write_text(json.dumps(scores))
        with self.assertRaisesRegex(ValueError, "selected specialist"):
            self._export()
        self.assertFalse(self.bundle.exists())

    def test_three_copies_of_one_failed_fit_are_not_three_attempts(self):
        prior = self.source / "beta.json"
        (self.source / "steady/beta.json").write_bytes(prior.read_bytes())
        with self.assertRaisesRegex(ValueError, "training attempt"):
            self._export()
        self.assertFalse(self.bundle.exists())

    def test_detect_changes_to_log_bytes_after_export(self):
        self._export()
        log = self.bundle / "steady/beta.jsonl"
        log.write_bytes(log.read_bytes().replace(b"\r\n", b"\n"))
        with self.assertRaisesRegex(ValueError, "manifest"):
            self._import()
        self.assertFalse(self.destination.exists())

    def test_existing_partial_evidence_or_busy_worker_blocks_entire_import(self):
        self._export()
        locks = self.destination / "locks"
        locks.mkdir(parents=True)
        with FileLock(locks / "beta.lock"), self.assertRaises(Timeout):
            self._import()
        local = self.destination / "selected/beta.json"
        local.parent.mkdir()
        local.write_text("unrelated local work")
        with self.assertRaises(FileExistsError):
            self._import()
        self.assertEqual(local.read_text(), "unrelated local work")
        self.assertFalse((local.parent / "alpha.json").exists())

    def test_refuse_redirected_evidence_or_different_projection(self):
        self._export()
        projection = self.destination.parent / "dense/channels.pt"
        projection.parent.mkdir(parents=True)
        torch.save({"channels": -self.channels}, projection)
        with self.assertRaisesRegex(ValueError, "projection"):
            self._import()
        projection.unlink()
        self.destination.mkdir()
        try:
            (self.destination / "selected").symlink_to(
                self.root, target_is_directory=True
            )
        except OSError:
            self.skipTest("Creating local symbolic links unavailable")
        with self.assertRaisesRegex(ValueError, "redirected"):
            self._import()
        self.assertFalse((self.root / "alpha.json").exists())

    def test_exclusive_creation_rolls_back_only_this_import_after_a_conflict(self):
        self._export()
        conflict = self.destination / "selected/alpha.json"
        link = Path.hardlink_to

        def concurrent_copy(path, source):
            if path == conflict:
                path.write_text("created during import")
            return link(path, source)

        with (
            patch.object(Path, "hardlink_to", concurrent_copy),
            self.assertRaises(FileExistsError),
        ):
            self._import()
        self.assertEqual(conflict.read_text(), "created during import")
        self.assertEqual(list(conflict.parent.iterdir()), [conflict])
