"""Check that one spawned recorder can overlap a specialist fit without changing its inputs."""

import importlib.util
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from weight_space_decoder import grasp_scale as scale
from weight_space_decoder.adapters import AdapterSchema, LayerSpec, save_adapter
from weight_space_decoder.policy import Profile
from weight_space_decoder.so101 import ASSETS


def tiny_recording(task, folder, normal, recovery, stride):
    """Picklable fixture that runs inside the actual spawned worker."""
    (folder / "process").write_text(str(os.getpid()))
    if task.get("fail"):
        raise RuntimeError("recording interrupted")
    recordings = []
    for correcting, count in ((False, normal), (True, recovery)):
        seed = scale.recording_seed(task["diversity_index"], correcting)
        directory = folder / ("recovery" if correcting else "normal")
        directory.mkdir()
        paths = [directory / f"{i:03d}.npz" for i in range(count)]
        for i, path in enumerate(paths):
            np.savez(path, seed=seed + i, stride=stride)
        recordings.append((paths, dict(first_seed=seed, attempts=count,
                                       files={p.name: scale.digest(p) for p in paths})))
    return tuple(recordings)


class PrefetchTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.scratch = self.root / "scratch"
        self.scratch.mkdir()
        self.tasks = [dict(id=f"cube-{i}", diversity_index=i, split="train", group="grasp",
                           object="cube", color="purple", destination="bowl", destination_color="white",
                           table="checker", start_pan=-0.09, pan=-0.79, capability_description="Lift it")
                      for i in range(3)]

    def test_resume_and_retry_match_sequential_and_keep_one_setting_ahead(self):
        for filename in ("tasks", "capabilities"):
            (self.root / f"{filename}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in self.tasks))
        profile = self.root / "profile.json"
        Profile(("wrist",), "radians", [0] * 6, [1] * 6, [0] * 6, [1] * 6).save(profile)
        calls = []
        options = dict(scratch=self.scratch, profile=profile, offset=0, limit=3, normal=2, recovery=1,
                       epochs=1, batch_size=10, focus=2, device="cpu", max_bytes=1_000_000_000,
                       retry_epochs=1, retry_lr=3e-6, keep_pending=True, actions_per_observation=50)

        def screen(_runner, _swap, task, normal, fixes, initial, adapter, output, config, retry):
            index = task["diversity_index"]
            work = normal[0].parents[1]
            self.assertEqual(work, fixes[0].parents[1])
            self.assertTrue(all(p.is_file() for p in normal + fixes))
            with np.load(fixes[0]) as data:
                self.assertEqual(data["stride"], 50)
            calls.append((index, retry, int((work / "process").read_text()), len(list(self.scratch.iterdir()))))
            schema = AdapterSchema("fixture", "version", (LayerSpec("layer", 32, 32, 32),))
            save_adapter(adapter, {"layer": (torch.ones(32, 32), torch.full((32, 32), 1.0 + index + retry))},
                         schema=schema)
            seeds = scale.screen_seeds(index, retry)
            successes = 4 if retry and index != 2 else 3
            trace = output / "traces" / f"{task['id']}-{retry}.json.gz"
            checksum = scale.digest(adapter)
            records = [dict(seed=s, metrics={"success": i < successes}) for i, s in enumerate(seeds)]
            trace.write_bytes(scale.gzip.compress(json.dumps(dict(
                task=task, records=records, actions_per_observation=50, adapter_sha256=checksum,
            )).encode(), mtime=0))
            return dict(rollout_seeds=seeds, training=dict(
                changed_layers=300, actions_per_observation=50, epochs=1, epoch_offset=int(retry),
                learning_rate=config["retry_lr"] if retry else scale.LEARNING_RATE,
            ), multilayer=dict(
                adapter_sha256=checksum, trials=5, successes=successes, trace_sha256=scale.digest(trace),
                trace=str(trace.relative_to(output)), merged_coverage={"initial_adapter_sha256": scale.digest(initial)},
            ))

        sequential = self.root / "sequential"
        parallel = self.root / "parallel"
        with (patch.object(scale, "_record_setting", tiny_recording),
              patch.object(scale, "SO101Policy"), patch.object(scale, "FullAdapterSwap"),
              patch.object(scale, "screen_round", side_effect=screen)):
            scale.run(self.root, None, sequential, **options)
            self.assertTrue(all(pid == os.getpid() and n == 1 for _, _, pid, n in calls))
            scale.run(self.root, None, parallel, **dict(options, limit=1))
            calls.clear()
            scale.run(self.root, None, parallel, prefetch=True, **options)
            self.assertEqual([(i, retry) for i, retry, _, _ in calls], [(1, False), (1, True), (2, False), (2, True)])
            self.assertEqual([n for _, _, _, n in calls], [2, 2, 1, 1])
            self.assertEqual(calls[0][2], os.getpid())
            self.assertNotEqual(calls[2][2], os.getpid())
            calls.clear()
            scale.run(self.root, None, parallel, **options)
            self.assertFalse(calls)
        self.assertEqual(list(self.scratch.iterdir()), [])
        for path in sequential.rglob("*"):
            if path.is_dir() or path.name == "summary.json":
                continue
            other = parallel / path.relative_to(sequential)
            if path.parent.name == "tasks":
                a, b = json.loads(path.read_text()), json.loads(other.read_text())
                a.pop("seconds")
                b.pop("seconds")
                self.assertEqual(a, b)
            else:
                self.assertEqual(path.read_bytes(), other.read_bytes())

    def test_failed_fit_or_worker_joins_before_cleanup(self):
        first, second = self.tasks[:2]
        with patch.object(scale, "_record_setting", tiny_recording):
            with self.assertRaisesRegex(RuntimeError, "fit interrupted"):
                with scale.recording_window(self.scratch, 1, 1, 10, True) as take:
                    with take(first, second):
                        raise RuntimeError("fit interrupted")
            self.assertEqual(list(self.scratch.iterdir()), [])
            with self.assertRaisesRegex(RuntimeError, "recording interrupted"):
                with scale.recording_window(self.scratch, 1, 1, 10, True) as take:
                    with take(first, dict(second, fail=True)):
                        pass
                    with take(second):
                        self.fail("A partial recording cannot be used")
            self.assertEqual(list(self.scratch.iterdir()), [])

    def test_little_scratch_space_falls_back_to_one_setting(self):
        with (patch.object(scale, "_record_setting", tiny_recording),
              patch.object(scale.shutil, "disk_usage") as disk,
              patch.object(scale, "ProcessPoolExecutor") as pool):
            disk.return_value.free = 10_000_000
            with scale.recording_window(self.scratch, 1, 1, 10, True) as take:
                with take(*self.tasks[:2]):
                    self.assertEqual(len(list(self.scratch.iterdir())), 1)
            pool.return_value.submit.assert_not_called()
            self.assertEqual(list(self.scratch.iterdir()), [])

    @unittest.skipUnless(
        importlib.util.find_spec("mujoco") and (ASSETS / "so101.xml").exists()
        and (sys.platform == "darwin" or os.environ.get("MUJOCO_GL") in ("egl", "osmesa")),
        "Requires the pinned SO-101 and a working MuJoCo renderer",
    )
    def test_rendered_demonstrations_are_byte_identical(self):
        first, second = self.tasks[:2]
        with scale.recording_window(self.scratch, 1, 1, 10, False) as take:
            with take(second) as (_, normal, recovery):
                expected = (normal[1], recovery[1])
        with scale.recording_window(self.scratch, 1, 1, 10, True) as take:
            with take(first, second):
                pass
            with take(second) as (_, normal, recovery):
                self.assertEqual((normal[1], recovery[1]), expected)
                self.assertEqual((len(normal[0]), len(recovery[0])), (1, 1))
        self.assertEqual(list(self.scratch.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
