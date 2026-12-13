"""Check the failed-task filter and independent training and validation starts."""

import json
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
import torch

from weight_space_decoder import retry_demos as retry


class RetryDemoTests(unittest.TestCase):
    def test_one_failure_qualifies_and_benchmark_order_is_preserved(self):
        tasks = retry.task_list("stack")[:3]

        def row(index, outcomes):
            task = tasks[index]
            trials = [{"methods": {"expanded": {"success": passed}}} for passed in outcomes]
            return dict(id=task["id"], group="stack", description=task["capability_description"], trials=trials)

        report = dict(split="new", tasks=[row(2, (True, False)), row(0, (True, True)), row(1, (False, False))])
        self.assertEqual(retry.missed_tasks(report), [tasks[2], tasks[1]])
        with self.assertRaisesRegex(ValueError, "new skill"):
            retry.missed_tasks(dict(report, split="test"))

    def test_failed_demonstrations_cannot_cross_the_seed_boundary(self):
        scene = MagicMock()
        with patch.object(retry, "record", return_value=(None, {"success": False})):
            with self.assertRaisesRegex(RuntimeError, "Not enough successful"):
                retry._successful(scene, 1000, 8)
        self.assertEqual([call.args[0] for call in scene.reset_episode.call_args_list], list(range(1000, 1500)))

    def test_sorting_pairs_use_the_same_seed_and_a_fresh_second_view(self):
        task = retry.task_list("sort")[0]
        index = 7
        first = retry.SEED_BASE + 1000 * index
        scene = MagicMock()
        state = np.zeros((301, 8), np.float32)
        state[150, :6] = 1.
        images = np.zeros((2, 256, 256, 3), np.uint8)
        images[1, :40, :40, 0] = 255

        def example(sim):
            offset = sim.reset_episode.call_args.args[0] - first
            if offset in (1, 500):
                return None, dict(success=False)
            actions = np.full((300, 6), offset, dtype=np.float32)
            actions[150:] += .5
            return dict(targets_rad=actions, qpos=state, wrist=images), dict(success=True)

        with (patch.object(retry, "family") as family, patch.object(retry, "record", side_effect=example),
              patch.object(torch, "set_num_threads")):
            family.return_value.Scene.return_value.__enter__.return_value = scene
            x, y, seeds = retry.collect_one(index, task)
        expected = np.array([0, 2, 3, 4, 5, 6, 7, 8, 501, 502])
        np.testing.assert_array_equal(seeds, first + expected)
        self.assertEqual(x.shape, (2, 10, 18))
        self.assertEqual(y.shape, (2, 10, 150, 6))
        np.testing.assert_array_equal(x[0, :, :6], 0.)
        np.testing.assert_array_equal(x[1, :, :6], 1.)
        self.assertFalse(np.array_equal(x[0, :, 6:], x[1, :, 6:]))
        np.testing.assert_array_equal(y[0, :, 0, 0], expected)
        np.testing.assert_array_equal(y[1, :, 0, 0], expected + .5)

    @unittest.skipUnless(retry.OUTPUT.is_file() and retry.BENCHMARK.is_file(), "Needs saved retry data")
    def test_saved_data_has_only_missed_tasks_and_nonoverlapping_splits(self):
        report = json.loads(retry.BENCHMARK.read_text())
        expected = [t["id"] for t in report["tasks"]
                    if not all(r["methods"]["expanded"]["success"] for r in t["trials"])]
        data = torch.load(retry.OUTPUT, weights_only=True, map_location="cpu")
        self.assertEqual(expected, data["ids"])
        self.assertEqual([t["id"] for t in data["tasks"]], expected)
        self.assertEqual(len(set(expected)), 255)
        self.assertEqual(data["x"].shape, (319, 10, 18))
        self.assertEqual(data["y"].shape, (319, 10, 150, 6))
        self.assertEqual(data["seeds"].shape, (255, 10))
        self.assertEqual(data["seeds"].unique().numel(), 2550)
        offsets = data["seeds"] - retry.SEED_BASE - 1000 * torch.arange(255)[:, None]
        self.assertTrue((offsets[:, :8] < 500).all() and (offsets[:, 8:] >= 500).all())
        self.assertTrue((offsets >= 0).all() and (offsets < 1000).all())
