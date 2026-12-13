"""Check optional aligned refresh at validation, reinforcement and held-out selection."""

from contextlib import nullcontext
from unittest.mock import patch

from weight_space_decoder import multilayer_convergence as convergence
from weight_space_decoder import multilayer_evaluate as evaluation
from weight_space_decoder import multilayer_validation as validation

if __package__:
    from .test_multilayer_reinforce import TrainingFixture
else:
    from test_multilayer_reinforce import TrainingFixture


class AlignedSelectionTests(TrainingFixture):
    def test_selection_and_reward_updates_share_alignment_options(self):
        (self.root / "tasks.jsonl").write_bytes(self.capabilities.read_bytes())
        self.vectors.rename(self.root / "capabilities.pt")
        args = self.accepted, self.root, self.root / "output", self.profile, "cpu", self.root
        options = dict(actions_per_observation=10, aligned_refresh=True, plan_retention=.75, retain_gripper=True)
        with patch.object(convergence, "train") as train, patch.object(convergence, "reinforce") as reinforce:
            for stage, operation in (("supervised", train), ("reinforced", reinforce)):
                summary = convergence.run(stage, *args, **options)
                call = operation.call_args.kwargs
                self.assertEqual(call["monitor"].validator.observation_options, options)
                self.assertTrue(summary["aligned_refresh"])
                if stage == "reinforced":
                    self.assertTrue(call["aligned_refresh"])
        self.assertEqual(evaluation.observation_options(50), {})
        self.assertEqual(evaluation.observation_options(10), {"actions_per_observation": 10})
        with self.assertRaisesRegex(ValueError, "10-action"):
            validation.Validation(None, None, None, None, None, None, aligned_refresh=True)

    def test_controls_are_aligned_and_v3_participates_only_at_ten(self):
        exports = self.root / "exports"
        (exports / "original_v3").mkdir(parents=True)
        for task in self.tasks:
            if task["split"] == "test":
                (exports / "original_v3" / f"{task['id']}.safetensors").touch()

        def manifest(root, split, settings):
            hashes = {(method, t["id"]): "b" * 64 for _, t in settings for method in evaluation.CONTROLS}
            return {"checkpoint_sha256": "a" * 64}, hashes

        def run(adapter, task, scenes, seeds, **options):
            native = adapter.parent.name == "original_v3" and v3 is None
            self.assertEqual(options, {} if native else {"actions_per_observation": 10, "aligned_refresh": True})
            return [dict(seed=s, metrics=dict(frames=150, success=True), clipped_joint_values=0,
                         targets_rad=[0] * 150, states_rad=[0] * 150, object_xyz=[0] * 150) for s in seeds]

        self.enterContext(patch.object(evaluation, "read_candidate_schema", return_value=self.schema))
        self.enterContext(patch.object(evaluation, "verify_export", side_effect=manifest))
        self.enterContext(patch.object(evaluation, "validate_adapter_header"))
        self.enterContext(patch.object(evaluation, "SyntheticScene", side_effect=lambda t, s: nullcontext(s)))
        self.enterContext(patch.object(evaluation.Rollouts, "run", side_effect=run))
        for v3 in (None, 10):
            output = self.root / f"comparison-{v3}"
            args = self.capabilities, exports, output, ["trained"], "cpu", self.profile
            options = dict(actions_per_observation=10, aligned_refresh=True, v3_actions_per_observation=v3)
            result = evaluation.evaluate(*args, **options)
            for method, total in result["test"]["methods"].items():
                self.assertEqual(total["aligned_refresh"], method != "original_v3" or v3 == 10)
            with self.assertRaisesRegex(ValueError, "settings changed"):
                evaluation.evaluate(*args, **(options | {"aligned_refresh": False}))
            trace = output / result["test"]["trials"][0]["trace"]
            evidence = evaluation.read_json(trace)
            self.assertTrue(evidence.pop("aligned_refresh"))
            evaluation.write_json(trace, evidence)
            with self.assertRaisesRegex(ValueError, "inputs changed"):
                evaluation.evaluate(*args, **options)
