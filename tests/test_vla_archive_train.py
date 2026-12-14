"""Keep archived movements separate and preserve only camera features and training targets."""

import io
import json
import unittest
from contextlib import nullcontext, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from weight_space_decoder import vla_archive
from weight_space_decoder import vla_archive_train as trainer


def _setting(name, group):
    return vla_archive.Record(
        name,
        group,
        {"pan": 1.23},
        tuple(range(50)),
        torch.arange(50 * 6).reshape(50, 1, 6).float(),
    )


class ArchiveTrainingTests(unittest.TestCase):
    def test_local_reservation_skips_only_windows_assignments(self):
        records = [_setting("ours", "box"), _setting("theirs", "hold")]
        with TemporaryDirectory() as folder, redirect_stdout(io.StringIO()):
            root = Path(folder)
            (root / "reserved-windows.txt").write_text("theirs\n")
            self.assertEqual([r.id for r in trainer._available(records, root)], ["ours"])
            self.assertFalse((root / "locks/theirs.lock").exists())
            self.assertEqual(len(list(trainer._available(records, root / "pc"))), 2)

    def test_parallel_workers_skip_busy_settings_and_release_them(self):
        records = [_setting("first", "box"), _setting("second", "hold")]
        with TemporaryDirectory() as folder:
            root = Path(folder)
            worker = trainer._available(records, root)
            self.assertEqual(next(worker).id, "first")
            self.assertEqual([r.id for r in trainer._available(records, root)], ["second"])
            worker.close()
            self.assertEqual([r.id for r in trainer._available(records, root)], ["first", "second"])

    def test_retry_reuses_views_and_keeps_both_fits(self):
        record = _setting("a", "box")

        def render(row, directory, *args):
            (directory / "features").mkdir()

        def train(group, *, output, teacher_id, motion_weight, **options):
            output.mkdir(parents=True, exist_ok=True)
            (output / f"{teacher_id}.json").write_text(
                json.dumps({"motion_weight": motion_weight, "converged": True})
            )

        with (
            TemporaryDirectory() as folder,
            redirect_stdout(io.StringIO()),
            patch.object(trainer.vla_cache, "_setup", return_value=()),
            patch.object(trainer, "render", side_effect=render) as capture,
            patch.object(trainer.vla_train, "train", side_effect=train) as fit,
            patch.object(trainer.vla_archive_eval, "accepted", return_value=None),
            patch.object(
                trainer.vla_archive_eval, "check", side_effect=[3, 2, 4]
            ) as check,
            patch.object(trainer, "_retain", side_effect=[False, False, True]),
        ):
            out = Path(folder)
            trainer.run([record], out)
            self.assertEqual(capture.call_count, 1)
            self.assertEqual(
                [call.kwargs["motion_weight"] for call in fit.call_args_list],
                [8.0, 0.0, 64.0],
            )
            self.assertEqual(check.call_count, 3)
            self.assertTrue(
                all((out / name).exists() for name in ("a.json", "position/a.json", "steady/a.json"))
            )
            self.assertFalse(list(out.glob("views-*")))

    def test_rotate_families_without_losing_settings(self):
        rows = [_setting("a", "box"), _setting("b", "box"), _setting("c", "tool")]
        self.assertEqual([r.id for r in trainer.schedule(rows)], ["a", "c", "b"])

    def test_held_out_starts_and_inputs(self):
        row = _setting("a", "box")
        demo = {"front": None, "wrist": None, "success": True, "state": "private"}
        with (
            TemporaryDirectory() as directory,
            redirect_stdout(io.StringIO()),
            patch.object(
                trainer.vla_archive, "scene", side_effect=lambda *a: nullcontext(1)
            ),
            patch.object(trainer.vla_data, "Cameras", return_value=nullcontext(2)),
            patch.object(trainer.vla_data, "record", return_value=demo),
            patch.object(
                trainer.vla_cache, "_encode", return_value=torch.ones(1, 2, 64, 32)
            ),
        ):
            root = Path(directory)
            trainer.render(row, root, None, None, "identity")
            for split, seeds in (("train", range(40)), ("guard", range(40, 50))):
                files = sorted((root / "features").glob(f"box-{split}-*.pt"))
                for file, seed in zip(files, seeds, strict=True):
                    data = torch.load(file, weights_only=True)
                    self.assertEqual(data["seed"], seed)
                    self.assertEqual(data["archive_id"], row.id)
                    self.assertEqual(
                        set(data),
                        {
                            "images",
                            "steps",
                            "actions",
                            "success",
                            "encoder",
                            "channels_sha256",
                            "order",
                            "seed",
                            "archive_id",
                        },
                    )
                    self.assertTrue(torch.equal(data["actions"], row.actions[seed]))
