"""Compare observation intervals using real small exports and scripted policy outcomes."""

from collections import Counter
from contextlib import nullcontext
import json
from unittest.mock import patch

import torch

from weight_space_decoder import full_adapter, multilayer_convergence as convergence
from weight_space_decoder import multilayer_evaluate as evaluation
from weight_space_decoder import multilayer_generator as generator
from weight_space_decoder import multilayer_validation as validation
from weight_space_decoder.adapters import AdapterSchema, LayerSpec, save_adapter

if __package__:
    from .test_multilayer_reinforce import Scene, TrainingFixture
else:
    from test_multilayer_reinforce import Scene, TrainingFixture


class GraspValidationTests(TrainingFixture):
    def setUp(self):
        super().setUp()
        self.calls = []
        self.blends = []
        for module in (validation, evaluation):
            self.enterContext(patch.object(module, "SyntheticScene", side_effect=lambda t, s: nullcontext(Scene(t, s))))
            self.enterContext(patch.object(module, "SO101Policy"))
            self.enterContext(patch.object(module, "play", side_effect=self.simulated_trials))
        self.enterContext(patch.object(validation, "FullAdapterSwap"))
        self.enterContext(patch.object(full_adapter, "FullAdapterSwap"))

    def simulated_trials(self, runner, task, scenes, *, frames, actions_per_observation=50,
                         plan_retention=0.0, retain_gripper=False):
        self.assertEqual(frames, 150)
        self.calls.append((task["split"], actions_per_observation, [s.seed for s in scenes]))
        self.blends.append((actions_per_observation, plan_retention, retain_gripper))
        metrics = dict(frames=frames, success=actions_per_observation == 10, object_xyz_m=[0., 0., 0.],
                       start_xyz_m=[0., 0., 0.], goal_xy_m=[.1, .1], both_jaws_contact=False,
                       peak_lift_m=0., hold_seconds=0., settled_seconds=0., grasped_lift_3cm=False)
        return [dict(seed=s.seed, metrics=metrics, clipped_joint_values=0, targets_rad=[[0.] * 6] * frames,
                     states_rad=[[0.] * 6] * frames, object_xyz=[[0.] * 3] * frames) for s in scenes]

    def test_validation_observes_at_same_interval_in_both_stages(self):
        (self.root / "tasks.jsonl").write_bytes(self.capabilities.read_bytes())
        self.vectors.rename(self.root / "capabilities.pt")
        args = self.accepted, self.root, self.root / "runs", self.profile, "cpu", self.root
        with patch.object(convergence, "train") as train, patch.object(convergence, "reinforce") as reinforce:
            for stage, operation in (("supervised", train), ("reinforced", reinforce)):
                options = dict(actions_per_observation=10, plan_retention=.75, retain_gripper=True)
                summary = convergence.run(stage, *args, **options, grasp_focus=stage == "reinforced")
                validator = operation.call_args.kwargs["monitor"].validator
                for name, value in options.items():
                    self.assertEqual(summary[name], value)
                    if stage == "reinforced":
                        self.assertEqual(operation.call_args.kwargs[name], value)
                model = torch.nn.Identity()
                model.decode_plan = lambda x: x
                with patch.object(validation, "decode", return_value={
                    layer.name: (torch.eye(32), torch.eye(32)) for layer in self.schema.layers
                }):
                    result = validator.evaluate(model, self.schema, [])
                self.assertTrue(model.training)
                self.assertEqual(result["mean_reward"], 1.)
                self.assertEqual(result["successes"], 18)
        self.assertEqual(len(self.calls), 12)
        self.assertEqual(self.blends, [(10, .75, True)] * 12)
        self.assertEqual(self.calls[:6], self.calls[6:])
        self.assertTrue(all(split == "val" and interval == 10 for split, interval, _ in self.calls))

    def simulate(self, runner, task, scenes, *, frames, **options):
        self.assertEqual(options, self.training_options)
        return super().simulate(runner, task, scenes, frames=frames)

    def export_inputs(self, **training_options):
        generator.train(self.accepted, self.capabilities, self.vectors, self.parent.parent, [2], 3, "cpu", 17)
        self.training_options = dict(actions_per_observation=10, **training_options)
        self.train(1, **self.training_options)
        exports = self.root / "exports"
        for path in (self.parent, self.output):
            for split in ("val", "test"):
                generator.export(path, self.capabilities, self.vectors, exports / path.stem, split, "cpu")
        legacy = AdapterSchema(self.schema.base_model, self.schema.base_revision, (LayerSpec("block.0", 32, 32, 16),))
        self.enterContext(patch.object(evaluation, "smolvla_schema", return_value=legacy))
        (exports / "original_v3").mkdir()
        for task in self.tasks:
            if task["split"] == "test":
                save_adapter(exports / "original_v3" / f"{task['id']}.safetensors",
                             {"block.0": (torch.zeros(16, 32), torch.zeros(32, 16))}, schema=legacy)
        return self.capabilities, exports, self.root / "comparison", [self.parent.stem], "cpu", self.profile

    def test_fresh_pairs_use_matching_starts_and_native_controls(self):
        args = self.export_inputs()
        output = args[2]
        options = dict(reinforced=self.output, actions_per_observation=10, control_actions_per_observation=50,
                       test_seed_base=90_000_000)
        report = evaluation.evaluate(*args, **options)
        self.assertEqual(report["seed_base"], {"val": 17_000_000, "test": 90_000_000})
        self.assertEqual(report["wrist_frames"], list(range(0, 150, 10)))
        self.assertEqual(report["control_wrist_frames"], [0, 50, 100])
        self.assertEqual(self.calls[:6], self.calls[6:12])
        self.assertEqual(Counter((split, interval) for split, interval, _ in self.calls),
                         {("val", 10): 12, ("test", 10): 12, ("test", 50): 18})
        pairs = Counter((trial["id"], trial["seed"]) for trial in report["test"]["trials"])
        self.assertEqual(len(pairs), 30)
        self.assertTrue(all(seed >= 90_000_000 and n == 5 for (_, seed), n in pairs.items()))
        for method, stats in report["test"]["methods"].items():
            matched = method in {"correct", "reinforced"}
            self.assertEqual(stats["actions_per_observation"], 10 if matched else 50)
            self.assertEqual(stats["mean_reward"], 1. if matched else -1.)
        self.assertEqual(report, evaluation.evaluate(*args, **options))
        self.assertEqual(len(self.calls), 42)
        for change in ({"test_seed_base": 91_000_000}, {"actions_per_observation": 50},
                       {"control_actions_per_observation": 10}):
            with self.assertRaisesRegex(ValueError, "settings changed"):
                evaluation.evaluate(*args, **(options | change))
        trace = output / report["test"]["trials"][0]["trace"]
        saved = json.loads(trace.read_text())
        saved.pop("actions_per_observation")
        trace.write_text(json.dumps(saved))
        with self.assertRaisesRegex(ValueError, "inputs changed"):
            evaluation.evaluate(*args, **options)

    def test_blend_applies_to_paired_controls_and_rejects_stale_records(self):
        args = self.export_inputs(plan_retention=.75, retain_gripper=True)
        options = dict(reinforced=self.output, actions_per_observation=10, plan_retention=.75,
                       retain_gripper=True, v3_actions_per_observation=50, test_seed_base=91_000_000)
        report = evaluation.evaluate(*args, **options)
        self.assertEqual(Counter(self.blends), {(10, .75, True): 36, (50, 0., False): 6})
        self.assertEqual(report["v3_wrist_frames"], [0, 50, 100])
        for method, stats in report["test"]["methods"].items():
            self.assertEqual(stats["plan_retention"], 0. if method == "original_v3" else .75)
            self.assertEqual(stats["retain_gripper"], method != "original_v3")
        self.assertEqual(report, evaluation.evaluate(*args, **options))
        self.assertEqual(len(self.calls), 42)
        for change in (dict(plan_retention=.25), dict(retain_gripper=False), dict(v3_actions_per_observation=10)):
            with self.assertRaisesRegex(ValueError, "settings changed"):
                evaluation.evaluate(*args, **(options | change))
        trace = args[2] / report["validation"]["trials"][0]["trace"]
        saved = json.loads(trace.read_text())
        for key in ("plan_retention", "retain_gripper"):
            trace.write_text(json.dumps({k: v for k, v in saved.items() if k != key}))
            with self.assertRaisesRegex(ValueError, "inputs changed"):
                evaluation.evaluate(*args, **options)

    def test_reject_mixed_or_previously_used_settings(self):
        for value in (0, 25, 10., True):
            with self.assertRaisesRegex(ValueError, "10 or 50"):
                validation.Validation(None, None, None, None, None, None, actions_per_observation=value)
        for base in (17_000_000, 18_000_000, 18_000_001):
            with self.assertRaisesRegex(ValueError, "fresh test"):
                evaluation.evaluate(None, None, None, None, None, None, test_seed_base=base)
        for options in (dict(plan_retention=.5), dict(retain_gripper=True),
                        dict(actions_per_observation=10, plan_retention=-.1),
                        dict(actions_per_observation=10, plan_retention=1.1)):
            with self.assertRaisesRegex(ValueError, "Plan retention"):
                validation.Validation(None, None, None, None, None, None, **options)
