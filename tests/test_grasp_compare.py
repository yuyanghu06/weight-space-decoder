"""Check the saved-basis reconstruction and paired training-only diagnosis."""

from contextlib import nullcontext
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from safetensors.torch import load_file, save_file
import torch

from weight_space_decoder import grasp_compare as gc
from weight_space_decoder.adapters import AdapterSchema, LayerSpec, save_adapter
from weight_space_decoder.multilayer_generator import make_space


class GraspComparisonTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))

    def test_recovery_matches_training_coordinates_including_action_head(self):
        schema = AdapterSchema("fixture", "revision", (
            LayerSpec("vision", 4, 5, 2), LayerSpec(gc.HEAD, 5, 3, 2), LayerSpec("constant", 3, 3, 2),
        ))
        rng = torch.Generator().manual_seed(86)
        fixed_a = torch.tensor([[1., 2., 3., 4.], [0., 1., -4., 5.]])
        paths = []
        for i in range(9):
            factors = {
                "vision": (fixed_a, torch.randn(5, 2, generator=rng)),
                gc.HEAD: (torch.randn(2, 5, generator=rng), torch.randn(3, 2, generator=rng)),
                "constant": (torch.eye(2, 3), torch.ones(3, 2)),
            }
            path = self.root / f"{i}.safetensors"
            save_adapter(path, factors, schema=schema)
            paths.append(path)
        _, _, _, objective = make_space(paths, schema, self.root, 3, return_loss=True, per_layer=True)
        space = sorted((self.root / "space").glob("*.safetensors"))
        chosen = [8, 0, 3]
        scores, error = gc.reconstruct(paths, schema, space, chosen, 3)
        self.assertLess(error, 1e-6)
        torch.testing.assert_close(scores, objective.coordinates[chosen], atol=1e-5, rtol=1e-5)
        # Matching to the stored axes must also handle a changed sign convention.
        data = load_file(space[1])
        data["basis"][1].neg_()
        save_file(data, space[1])
        reversed_scores, _ = gc.reconstruct(paths, schema, space, chosen, 3)
        scores[:, 1, 1].neg_()
        torch.testing.assert_close(reversed_scores, scores, atol=1e-5, rtol=1e-5)

    def test_sampling_is_balanced_and_rejects_held_out_rows(self):
        rows = [{"id": f"task-{i}", "group": i % 6, "split": "train"} for i in range(24)]
        chosen = gc.select(rows, 2)
        self.assertEqual(sorted(rows[i]["group"] for i in chosen), sorted(list(range(6)) * 2))
        self.assertEqual([rows[i]["id"] for i in chosen],
                         [rows[::-1][i]["id"] for i in gc.select(rows[::-1], 2)])
        rows[-1]["split"] = "val"
        with self.assertRaisesRegex(ValueError, "training settings"):
            gc.select(rows, 2)

    def test_identical_layouts_for_three_methods_and_both_camera_intervals(self):
        seeds = [701, 702]
        adapters = {name: self.root / name for name in gc.METHODS}
        for label, path in adapters.items():
            path.write_text(label)
        reset = Mock()

        def scene(task, seed):
            data = SimpleNamespace(qpos=np.zeros(6))
            jaw = SimpleNamespace(xpos=-gc.GRASP_POINT, xmat=np.eye(3))
            data.body = lambda _: jaw
            return nullcontext(SimpleNamespace(
                seed=seed, reset_episode=reset, model=None, ik_data=data,
                mj=SimpleNamespace(mj_kinematics=lambda *_: None),
            ))

        def play(runner, task, scenes, *, frames, actions_per_observation):
            self.assertEqual(frames, 150)
            self.assertEqual([scene.seed for scene in scenes], seeds)
            records = []
            for seed in seeds:
                xyz = [[0., 0., 0.]] * frames
                xyz[32] = [.003, -.004, -.002]
                records.append(dict(
                    seed=seed, initial_rad=[0] * 6, targets_rad=[[0] * 6] * frames,
                    states_rad=[[0] * 6] * frames, object_xyz=xyz, clipped_joint_values=0,
                    metrics=dict(frames=frames, peak_lift_m=.031, goal_xy_m=[1., 0.],
                                 both_jaws_contact=True, grasped_lift_3cm=True,
                                 success=actions_per_observation == 10),
                ))
            return records

        task = {"id": "familiar", "group": "grasp"}
        swap = Mock()
        with patch.object(gc, "SyntheticScene", side_effect=scene), patch.object(gc, "play", side_effect=play) as simulate:
            args = (None, swap, task, seeds, adapters, [50, 10], self.root)
            trials = gc.compare_task(*args)
            self.assertEqual(simulate.call_count, 6)
            self.assertEqual(swap.restore.call_count, 3)
            self.assertEqual(reset.call_count, 12)
            self.assertEqual(len(trials), 12)
            for record in trials:
                self.assertEqual(record["horizontal_error_mm"], 5.0)
                self.assertEqual(record["vertical_error_mm"], 2.0)
                self.assertEqual(record["peak_lift_mm"], 31.0)
            self.assertEqual(gc.totals(trials)["successes"], 6)
            self.assertEqual(gc.compare_task(*args), trials)
            self.assertEqual(simulate.call_count, 6)
            trace = self.root / trials[-1]["trace"]
            changed = json.loads(trace.read_text())
            changed["records"][0]["initial_rad"][0] = 1
            gc.write_json(trace, changed)
            with self.assertRaisesRegex(ValueError, "Starting layouts"):
                gc.compare_task(*args)


if __name__ == "__main__":
    unittest.main()
