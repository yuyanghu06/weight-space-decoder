"""Verify private handoff extraction using disposable files, without Hub credentials."""

import hashlib
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

from weight_space_decoder import vla_handoff as handoff


class RestoreTest(unittest.TestCase):
    def test_windows_entry_points_import_without_unix_resource(self):
        subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import sys, torch; sys.modules['resource'] = None; "
                    "from weight_space_decoder import vla_later, vla_workers, vla_smoke, "
                    "vla_combined, vla_fit, vla_climb, vla_return"
                ),
            ],
            check=True,
        )

    def test_refuses_conflicts_and_supports_repeated_runs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            archive = root / "snapshot.zip"
            name = "vla/archive/fixture.json"
            with ZipFile(archive, "w") as out:
                out.writestr(name, b"ok")
            entries = {name: [2, hashlib.sha256(b"ok").hexdigest()]}
            self.assertEqual(handoff._restore(archive, entries, root), 1)
            self.assertEqual(handoff._restore(archive, entries, root), 0)
            (root / name).write_bytes(b"my")
            with self.assertRaisesRegex(ValueError, "differs"):
                handoff._restore(archive, entries, root)
            self.assertEqual((root / name).read_bytes(), b"my")

    def test_rejects_bad_bytes_unknown_files_and_escape(self):
        for name in ("bad", "../escape", "C:/escape", "unexpected"):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                file = root / "snapshot.zip"
                with ZipFile(file, "w") as out:
                    out.writestr(name, b"x")
                entries = {name: [1, "wrong-digest"]} if name != "unexpected" else {}
                with self.assertRaises(ValueError):
                    handoff._restore(file, entries, root)
                self.assertEqual(list(root.iterdir()), [file])
