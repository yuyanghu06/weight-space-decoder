"""Exercise reservation, resume and failure handling without launching training."""

import io
import os
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
from types import SimpleNamespace
from unittest.mock import patch

from weight_space_decoder import vla_workers as workers


class WorkerTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.ids = self.root / "windows.txt"
        self.stdout = self.enterContext(redirect_stdout(io.StringIO()))
        self.stderr = self.enterContext(redirect_stderr(io.StringIO()))
        records = {s: SimpleNamespace(id=s) for s in ("a", "b", "c", "d", "other")}
        self.enterContext(patch.object(workers, "_records", return_value=records))
        self.evidence = {}

        def verify(folder, record):
            wins = self.evidence.get((record.id, folder.name))
            return None if wins is None else ("checked", wins)

        self.enterContext(
            patch.object(
                workers.vla_archive_eval, "verified_result", side_effect=verify
            )
        )
        self.train = self.enterContext(patch.object(workers.vla_archive_train, "run"))

        # Substitute a local executor so every task uses the fake training routine.
        def pool(max_workers, mp_context):
            self.assertEqual(mp_context.get_start_method(), "spawn")
            return ThreadPoolExecutor(max_workers=max_workers)

        self.pool = self.enterContext(
            patch.object(workers, "ProcessPoolExecutor", side_effect=pool)
        )

    def test_only_unfinished_reservations_run_once_and_resume_skips_them(self):
        self.ids.write_bytes(b"\xef\xbb\xbfa\r\nb\r\n c \r\n\r\nc\r\nd\r\n")
        self.evidence["a", "selected"] = 4
        self.evidence["b", self.root.name] = 0
        self.evidence["b", "position"] = 2
        self.evidence["b", "steady"] = 3
        self.evidence["c", self.root.name] = 1
        self.evidence["c", "position"] = 0  # Third attempt still needed.
        barrier = Barrier(2)

        def fit(records, output):
            self.assertEqual(output, self.root)
            self.assertEqual(os.environ["WSD_VLA_DEVICE"], "cuda")
            (record,) = records
            barrier.wait(timeout=5)
            if record.id == "c":
                self.evidence["c", "steady"] = 0
            else:
                self.evidence[record.id, "selected"] = 5

        self.train.side_effect = fit
        with patch.dict(os.environ, WSD_VLA_DEVICE="cuda"):
            counts = workers.run(self.ids, 2, output=self.root)
            again = workers.run(self.ids, 2, output=self.root)
        self.assertCountEqual(
            [call.args[0][0].id for call in self.train.call_args_list], ["c", "d"]
        )
        self.assertEqual(counts["reserved"], 4)
        self.assertEqual(counts["queued"], 2)
        self.assertEqual(counts["accepted"], 1)
        self.assertEqual(counts["below"], 1)
        self.assertEqual(again["skipped_accepted"], 2)
        self.assertEqual(again["skipped_below"], 2)
        self.assertEqual(again["queued"], 0)
        self.pool.assert_called_once()

    def test_limit_applies_after_completed_settings_and_preserves_file_order(self):
        self.ids.write_text("a\nd\nb\nc\n")
        self.evidence["a", "selected"] = 4
        # The trainer skips settings locked by another process.
        counts = workers.run(self.ids, 2, limit=1, output=self.root)
        self.assertEqual(counts["skipped_accepted"], 1)
        self.assertEqual(counts["deferred"], 2)
        self.assertEqual(counts["unfinished"], 1)
        self.assertEqual(self.train.call_args.args[0][0].id, "d")
        self.assertIn("Specialist d unfinished", self.stdout.getvalue())

    def test_invalid_reservation_stops_before_any_work(self):
        self.ids.write_text("a\nunknown\n")
        with self.assertRaisesRegex(ValueError, "unknown"):
            workers.run(self.ids, 2, output=self.root)
        self.pool.assert_not_called()

    def test_cli_reports_worker_error_and_processes_remaining_ids(self):
        self.ids.write_text("a\nb\nc\n")

        def fit(records, output):
            if records[0].id == "a":
                raise RuntimeError("fixture failure")
            self.evidence[records[0].id, "selected"] = 4

        self.train.side_effect = fit
        argv = [
            "vla_workers",
            "--ids-file",
            str(self.ids),
            "--workers",
            "1",
            "--limit",
            "2",
        ]
        with patch.object(sys, "argv", argv):
            self.assertEqual(workers.main(), 1)
        self.assertIn("Specialist failed a", self.stderr.getvalue())
        self.assertIn("RuntimeError: fixture failure", self.stderr.getvalue())
        self.assertIn('"accepted": 1', self.stdout.getvalue())
        self.assertIn('"errors": 1', self.stdout.getvalue())
        self.assertEqual(self.train.call_count, 2)
