"""Check retry selection, seed boundaries and the original movement input format."""

import unittest
from unittest.mock import MagicMock, patch

import numpy as np
import torch

from weight_space_decoder import retry_original as retry


class RetryOriginalTests(unittest.TestCase):
    def setUp(self):
        self.tasks = [dict(id=str(i), capability_description=f"Task {i}", group="example")
                      for i in range(9)]
        rows = []
        for task in reversed(self.tasks):
            name = task["id"]
            methods = dict(expanded=dict(success=name == "4"), hybrid=dict(success=name != "4"))
            rows.append(dict(id=name, description=task["capability_description"], group=task["group"],
                             trials=[dict(id=name, methods=methods)]))
        self.report = dict(split="fit", tasks=rows)

    def test_only_expanded_failures_in_report_order(self):
        with patch.object(retry, "_settings", return_value=(self.tasks, [])):
            result = retry.missed_tasks(self.report)
            self.assertEqual(result, [self.tasks[i] for i in (8, 7, 6, 5, 3, 2, 1, 0)])
            self.report["tasks"][0]["description"] = "unrelated request"
            with self.assertRaisesRegex(ValueError, "Invalid original"):
                retry.missed_tasks(self.report)

    def test_rejects_non_training_reports(self):
        with self.assertRaisesRegex(ValueError, "training benchmark"):
            retry.missed_tasks(dict(self.report, split="diagnostic"))

    def test_only_successes_and_separate_seed_intervals(self):
        wrist = np.zeros((3, 256, 256, 3), dtype=np.uint8)
        wrist[0, 7, 16] = [255, 0, 0]
        wrist[0, 3, 4] = [255, 210, 210]  # Excluded by the saturation filter.
        wrist[1:, 2, 1] = [255, 0, 0]
        state = np.arange(900, dtype=np.float32).reshape(150, 6)

        def simulate(sim, *, render):
            self.assertTrue(render)
            seed = sim.reset_episode.call_args.args[0]
            sample = dict(states_rad=state, wrist=wrist, targets_rad=state + seed % 1000)
            return sample, dict(success=seed % 500 != 0, frames=150)

        with patch.object(retry, "SyntheticScene"), patch.object(retry, "_run_episode", simulate):
            data = retry.collect(self.tasks[:2])
        self.assertEqual(data["ids"], ["0", "1"])
        self.assertEqual(data["tasks"], self.tasks[:2])
        self.assertEqual(data["seeds"].dtype, torch.long)
        self.assertEqual(data["x"].shape, (2, 10, 18))
        self.assertEqual(data["y"].shape, (2, 10, 150, 6))
        for i in range(2):
            for j, offset in enumerate([*range(1, 9), 501, 502]):
                self.assertEqual(data["seeds"][i, j], 510_000_000 + i * 1000 + offset)
                expected = torch.tensor([*range(6), 16., 7., 1., *([0.] * 9)])
                torch.testing.assert_close(data["x"][i, j], expected)
                torch.testing.assert_close(data["y"][i, j], torch.from_numpy(state + offset))

    def test_exhausted_training_seeds_never_enter_validation(self):
        sim = MagicMock()
        with patch.object(retry, "_run_episode", return_value=({}, dict(success=False))):
            with self.assertRaisesRegex(RuntimeError, "Only 0 successes"):
                retry._examples(sim, retry.FIRST_SEED, 8)
        self.assertEqual(sim.reset_episode.call_count, 500)
        sim.reset_episode.assert_called_with(retry.FIRST_SEED + 499)
