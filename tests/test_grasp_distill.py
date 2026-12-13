"""Exercise score provenance, compact fitting and validation checkpoint selection."""

from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from weight_space_decoder import grasp_distill as distill
from weight_space_decoder.adapters import AdapterSchema, LayerSpec
from weight_space_decoder.multilayer_generator import build_network, digest, network_from_checkpoint


class GraspDistillTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.manual_seed(17)
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.parent, self.probe = self.root / "parent.pt", self.root / "probe"
        self.probe.mkdir()
        self.profile = self.root / "profile.json"
        self.profile.write_text("{}")
        self.schema = AdapterSchema("fixture", "revision", (LayerSpec("action", 2, 2, 1),))
        self.config = dict(size="billion", hidden=16, text_width=8, condition_width=8,
                           output_width=96, layers=1, seed=17, depth=1, expansion=32, decoder_width=96)
        self.model = build_network(self.config).eval()
        training = ["selected-b", "kept", "selected-a"]
        self.saved = dict(size="billion", state=self.model.state_dict(), text_width=8, output_width=96,
                          network_config=self.config, train_ids=training, epoch=125)
        torch.save(self.saved, self.parent)
        self.hashes = dict(accepted="accepted", capabilities="capabilities", tasks="tasks", vectors="vectors")
        self.rows = [{"id": name, "split": "train", "group": "family"} for name in training] + [
            {"id": "never-selected", "split": "test", "group": "family"},
        ]
        self.text = torch.randn(4, 8)
        with torch.no_grad():
            plans = self.model(self.text[:3] * 8**.5)
            self.baseline = self.model.decode_plan(plans)
        self.report = dict(
            split="train", hashes=dict(self.hashes, checkpoint=digest(self.parent), profile=digest(self.profile)),
            selected_ids=["selected-a", "selected-b"], actions_per_observation=50, training={},
            starts=3, seed_base=72000000, seed_stride=100, trials=[],
        )
        for i in (2, 0):
            name = training[i]
            score = self.probe / f"{name}.pt"
            torch.save(dict(generated=self.baseline[i], optimized=self.baseline[i] + 0.1), score)
            self.report["training"][name] = {
                "scores_sha256": digest(score), "before_mse_rad2": .05, "after_mse_rad2": .02,
            }
            for method in ("generated", "optimized"):
                successes = (0 if i == 2 else 2) if method == "generated" else 1
                self.write_trace(i, method, successes)
        self.write_report()

    def write_trace(self, index, method, successes):
        task = self.rows[index]
        offset = self.report["seed_base"] + index * self.report["seed_stride"]
        seeds = list(range(offset, offset + self.report["starts"]))
        relative = f"traces/50/{method}/{task['id']}.json"
        path = self.probe / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        checksum = "fixture-adapter"
        records = [
            dict(seed=seed, initial_rad=[0.] * 6, states_rad=[[0.] * 6] * 150,
                 targets_rad=[[0.] * 6] * 150, object_xyz=[[0.] * 3] * 150, clipped_joint_values=0,
                 metrics=dict(frames=150, success=j < successes, goal_xy_m=[.1, .2]))
            for j, seed in enumerate(seeds)
        ]
        path.write_text(json.dumps(dict(
            task=task, seeds=seeds, adapter_sha256=checksum, actions_per_observation=50, records=records,
        )))
        trace_hash = digest(path)
        for j, seed in enumerate(seeds):
            self.report["trials"].append(dict(
                id=task["id"], method=method, seed=seed, trace=relative, trace_sha256=trace_hash,
                actions_per_observation=50, group="family", success=j < successes, adapter_sha256=checksum,
            ))

    def write_report(self):
        (self.probe / "summary.json").write_text(json.dumps(self.report))

    def load_targets(self):
        return distill.load_probe(
            self.probe, digest(self.parent), self.hashes, digest(self.profile),
            {"selected-a": 2, "selected-b": 0, "kept": 1}, self.rows, (1, 96),
        )

    def test_reject_cross_split_wrong_parent_and_modified_scores(self):
        self.report["split"] = "test"
        self.write_report()
        with self.assertRaisesRegex(ValueError, "does not match"):
            self.load_targets()
        self.report["split"] = "train"
        self.report["hashes"]["checkpoint"] = "wrong"
        self.write_report()
        with self.assertRaisesRegex(ValueError, "does not match"):
            self.load_targets()
        self.report["hashes"]["checkpoint"] = digest(self.parent)
        self.report["selected_ids"].append("never-selected")
        self.report["training"]["never-selected"] = {}
        self.write_report()
        with self.assertRaisesRegex(ValueError, "admitted training"):
            self.load_targets()
        self.report["selected_ids"].pop()
        self.report["training"].pop("never-selected")
        self.write_report()
        (self.probe / "selected-b.pt").write_bytes(b"tampered")
        with self.assertRaisesRegex(ValueError, "checksum differs"):
            self.load_targets()

    def test_probe_targets_require_lower_movement_error_and_no_lost_completion(self):
        _, _, _, outcomes, _, _ = self.load_targets()
        self.assertTrue(outcomes["selected-a"]["use_optimized"])
        self.assertFalse(outcomes["selected-b"]["use_optimized"])
        self.report["training"]["selected-a"]["after_mse_rad2"] = .05
        self.write_report()
        _, _, _, outcomes, _, _ = self.load_targets()
        self.assertFalse(outcomes["selected-a"]["use_optimized"])

    def test_probe_rejects_missing_trial_or_wrong_seed(self):
        method = self.report["trials"][0]
        actual = method["seed"]
        method["seed"] = -1
        self.write_report()
        with self.assertRaisesRegex(ValueError, "paired probe starts"):
            self.load_targets()
        method["seed"] = actual
        self.report["trials"].pop()
        self.write_report()
        with self.assertRaisesRegex(ValueError, "paired probe starts"):
            self.load_targets()

    def test_probe_rejects_changed_trace_and_unpaired_layout_even_with_updated_hash(self):
        relative = "traces/50/optimized/selected-a.json"
        path = self.probe / relative
        trace = json.loads(path.read_text())
        trace["records"][0]["object_xyz"][0][0] += .003
        path.write_text(json.dumps(trace))
        with self.assertRaisesRegex(ValueError, "trace checksum differs"):
            self.load_targets()
        for trial in self.report["trials"]:
            if trial["trace"] == relative:
                trial["trace_sha256"] = digest(path)
        self.write_report()
        with self.assertRaisesRegex(ValueError, "different starting layouts"):
            self.load_targets()

    def test_train_and_keep_only_compact_change_from_best_validation(self):
        output = self.root / "distilled.pt"
        input_data = (
            self.saved, self.schema, [], self.rows, self.text, {"family": [0, 1, 2]}, self.hashes,
        )
        initial = {k: v.clone() for k, v in self.saved["state"].items()}
        pairs = [(0, -.9), (0, -.895), (1, -.95), (0, -.5), (1, -.945)]
        observations = [
            dict(trials=18, successes=successes, mean_reward=reward, records=[])
            for successes, reward in pairs
        ]
        with (
            redirect_stdout(StringIO()),
            patch.object(distill, "frozen_inputs", return_value=input_data),
            patch.object(distill, "Validation") as validator,
        ):
            validator.return_value.evaluate.side_effect = observations
            report = distill.run(
                self.root / "accepted", self.root, self.parent, self.probe, output,
                profile=self.profile, scratch=self.root / "scratch", regularizer=.1,
                check_every=1, batch_size=1, patience=2,
            )
        self.assertEqual(report["stop_reason"], "plateau")
        self.assertEqual(report["best_step"], 2)
        self.assertEqual(report["selected_ids"], ["selected-a", "selected-b"])
        self.assertEqual(report["retention_ids"], ["kept"])
        self.assertEqual(report["optimized_target_ids"], ["selected-a"])
        self.assertEqual(report["original_target_ids"], ["selected-b"])
        self.assertAlmostEqual(report["checks"][0]["target_score_mse"], .005, places=6)
        self.assertLess(report["checks"][2]["target_score_mse"], report["checks"][0]["target_score_mse"])
        saved = torch.load(output, map_location="cpu", weights_only=True)
        self.assertEqual(saved["epoch"], 125)
        self.assertEqual(saved["distill_step"], 2)
        self.assertEqual(saved["network_config"], self.config)
        self.assertNotIn(str(self.root), json.dumps(saved["distill_config"]))
        for name, value in saved["state"].items():
            if name.startswith(("conditioner.", "planner.", "center")):
                torch.testing.assert_close(value, initial[name], rtol=0, atol=0)
        self.assertFalse(torch.equal(saved["state"]["score_weight"], initial["score_weight"]))
        restored = network_from_checkpoint(saved, "cpu")
        self.assertEqual(restored.decode_plan(restored(self.text[0])).shape, (1, 96))

    def test_deadline_preserves_the_paired_baseline(self):
        output = self.root / "deadline.pt"
        frozen = self.saved, self.schema, [], self.rows, self.text, {"family": [0, 1, 2]}, self.hashes
        clock = [1]

        def validate(*_args):
            clock[0] = 2
            return dict(trials=18, successes=0, mean_reward=-.9, records=[])

        with (
            redirect_stdout(StringIO()),
            patch.object(distill, "frozen_inputs", return_value=frozen),
            patch.object(distill, "Validation") as validator,
            patch.object(distill.time, "time", side_effect=lambda: clock[0]),
        ):
            validator.return_value.evaluate.side_effect = validate
            report = distill.run(
                self.root / "accepted", self.root, self.parent, self.probe, output,
                profile=self.profile, scratch=self.root / "scratch", deadline=2,
            )
        self.assertEqual(report["stop_reason"], "budget")
        self.assertEqual(report["best_step"], 0)
        self.assertEqual(len(report["checks"]), 1)
        saved = torch.load(output, map_location="cpu", weights_only=True)
        self.assertEqual(saved["distill_step"], 0)
        original = torch.load(self.parent, map_location="cpu", weights_only=True)
        for name, tensor in original["state"].items():
            torch.testing.assert_close(tensor, saved["state"][name], rtol=0, atol=0)

    def test_deadline_before_validation_explains_missing_checkpoint(self):
        output = self.root / "unfinished.pt"
        clock = [1]
        frozen = self.saved, self.schema, [], self.rows, self.text, {"family": [0, 1, 2]}, self.hashes

        def verify(*_args):
            clock[0] = 2
            return frozen

        with (
            redirect_stdout(StringIO()) as logs,
            patch.object(distill, "frozen_inputs", side_effect=verify),
            patch.object(distill, "Validation") as validator,
            patch.object(distill.time, "time", side_effect=lambda: clock[0]),
        ):
            report = distill.run(
                self.root / "accepted", self.root, self.parent, self.probe, output,
                profile=self.profile, scratch=self.root / "scratch", deadline=2,
            )
        self.assertEqual(report["stop_reason"], "budget")
        self.assertIn("before the first validation", report["message"])
        self.assertIn("No checkpoint was produced", logs.getvalue())
        self.assertFalse(output.exists())
        validator.assert_not_called()

    def test_batch_loss_uses_equal_weight_for_each_prompt(self):
        model = self.model
        plans = model(self.text).detach()
        targets = torch.zeros(4, 1, 96)
        parameters = distill.trainable_decoder(model)
        measured = distill.score_loss(model, plans, targets, 3, scale=.2)
        gradient = [p.grad.clone() for p in parameters]
        model.zero_grad(set_to_none=True)
        expected = (model.decode_plan(plans) - targets).square().mean()
        (.2 * expected).backward()
        self.assertAlmostEqual(measured, expected.item(), places=6)
        for observed, parameter in zip(gradient, parameters, strict=True):
            torch.testing.assert_close(observed, parameter.grad)


if __name__ == "__main__":
    unittest.main()
