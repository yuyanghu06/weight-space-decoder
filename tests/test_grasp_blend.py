"""Check paired retention trials with real 305-layer adapter files on a small CPU policy."""

from contextlib import nullcontext, redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from weight_space_decoder import grasp_blend as blend, synthetic_rollout
from weight_space_decoder.adapters import save_adapter
from weight_space_decoder.full_adapter import full_schema


class Scene:
    def reset_episode(self, seed):
        self.seed = seed
        self.frame = 0
        self.state = np.zeros(6)
        self.object_xyz = np.zeros(3)

    def wrist_image(self):
        return np.zeros((2, 2, 3), dtype=np.uint8)

    def step(self, action):
        self.state = action
        self.frame += 1

    def metrics(self):
        return dict(frames=self.frame, success=self.seed % 2 == 0, goal_xy_m=[0., .1], close_alignment_m=.003)


class BlendTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(redirect_stdout(StringIO()))
        self.enterContext(torch.random.fork_rng(devices=[]))
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.tasks = self.root / "tasks.jsonl"
        self.accepted = self.root / "accepted.jsonl"
        self.profile = self.root / "profile.json"
        blend.Profile(("wrist",), "radians", [0] * 6, [1] * 6, [0] * 6, [1] * 6).save(self.profile)
        self.rows = [dict(id=name, split=split, command="Pick it up.", capability_description="Hint")
                     for name, split in (("first", "train"), ("held", "test"), ("second", "train"))]
        self.tasks.write_text("".join(json.dumps(row) + "\n" for row in self.rows))
        self.policy = torch.nn.ModuleList([torch.nn.Linear(32, 32, bias=False) for _ in range(305)])
        self.base = self.policy[0].weight.detach().clone()
        self.load = self.enterContext(patch.object(blend, "SO101Policy", return_value=SimpleNamespace(policy=self.policy)))
        self.enterContext(patch.object(blend, "GraspFocusScene", side_effect=lambda t, s: nullcontext(Scene())))
        self.simulate = self.enterContext(patch.object(blend, "play", wraps=synthetic_rollout.play))

        def observe(runner, command, states, wrist, noise):
            self.assertFalse(torch.equal(self.base, runner.policy[0].weight))
            return None, torch.zeros(len(states), 8, 50, 6)

        self.enterContext(patch.object(synthetic_rollout, "observe", side_effect=observe))

    def adapters(self):
        schema = full_schema(self.policy)
        entries = []
        for task in (self.rows[0], self.rows[2]):
            name = task["id"]
            path = self.root / "adapters" / f"{name}.safetensors"
            path.parent.mkdir(exist_ok=True)
            save_adapter(path, {layer.name: (torch.eye(32), torch.eye(32)) for layer in schema.layers}, schema=schema)
            relative = path.relative_to(self.root).as_posix()
            checksum = blend.digest(path)
            entries.append(dict(task, capability_description="Plain", successes=4, trials=5,
                                adapter=relative, adapter_sha256=checksum))
            blend.write_json(self.root / "tasks" / f"{name}.json", {
                "id": name, "adapter": relative, "multilayer": {"adapter_sha256": checksum, "successes": 0},
                "inputs": {"tasks_sha256": blend.digest(self.tasks), "profile_sha256": blend.digest(self.profile)},
            })
        self.accepted.write_text("".join(json.dumps(row) + "\n" for row in entries))

    def test_training_sources_match_starts_and_reuse_one_policy(self):
        self.adapters()
        report = blend.run(self.tasks, self.accepted, self.root / "original", task_ids=["second", "first"],
                           starts=2, profile=self.profile, retain_gripper=True)
        self.load.assert_called_once()
        self.assertEqual(self.simulate.call_count, 6)
        self.assertTrue(all(c.kwargs["retain_gripper"] for c in self.simulate.call_args_list))
        self.assertEqual([c.kwargs["plan_retention"] for c in self.simulate.call_args_list], [0., .75, 1.] * 2)
        self.assertTrue(torch.equal(self.base, self.policy[0].weight))
        self.assertEqual(report, blend.read_json(self.root / "original/summary.json"))
        self.assertEqual([row["successes"] for row in report["totals"]], [2, 2, 2])
        pilot = blend.run(self.tasks, self.root, self.root / "pilot", task_ids=["second"],
                          starts=2, profile=self.profile, retention=[.25])
        self.assertFalse(self.simulate.call_args.kwargs["retain_gripper"])
        self.assertEqual(pilot["results"][0]["seeds"], report["results"][1]["seeds"])
        trial = pilot["results"][0]["blends"][0]["records"][0]
        self.assertEqual(trial["metrics"]["close_alignment_m"], .003)
        self.assertEqual(trial["seed"], blend.SEED_BASE + 2 * blend.SEED_STRIDE)

    def test_reject_invalid_settings_held_out_tasks_and_corruption_before_loading(self):
        args = self.tasks, self.root, self.root / "bad"
        for options in (dict(starts=0), dict(starts=101), dict(retention=[]), dict(retention=[0, 0]),
                        dict(retention=[float("nan")]), dict(retention=[1.1]), dict(retention=[-.1])):
            with self.subTest(options=options), self.assertRaises(ValueError):
                blend.run(*args, task_ids=["first"], profile=self.profile, **options)
        for ids in (["held"], ["unknown"], ["first", "first"]):
            with self.assertRaisesRegex(ValueError, "training task"):
                blend.run(*args, task_ids=ids, profile=self.profile)
        self.adapters()
        (self.root / "adapters/first.safetensors").write_bytes(b"changed")
        for source in (self.root, self.accepted):
            with self.assertRaisesRegex(ValueError, "checksum"):
                blend.run(self.tasks, source, self.root / "bad", task_ids=["first"], profile=self.profile)
        self.load.assert_not_called()
