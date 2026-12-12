"""Check adaptive stopping and checkpoint selection on CPU with scripted outcomes."""

from collections import Counter
from contextlib import nullcontext, redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import torch

from weight_space_decoder import multilayer_evaluate as evaluate
from weight_space_decoder import multilayer_generator as generator
from weight_space_decoder import multilayer_pretrain as pretrain
from weight_space_decoder import multilayer_validation as validation
from weight_space_decoder.adapters import AdapterSchema, LayerSpec, save_adapter
from weight_space_decoder.multilayer_convergence import Monitor, run

if __package__:
    from .test_multilayer_reinforce import Scene, TrainingFixture, checkpoint
else:
    from test_multilayer_reinforce import Scene, TrainingFixture, checkpoint


def read_summary(path):
    return json.loads(path.with_suffix(".json").read_text())


def outcome(successes, reward):
    return dict(successes=successes, trials=18, mean_reward=reward, records=[])


class MonitorTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(redirect_stdout(StringIO()))
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.output = self.root / "supervised.pt"
        self.validator = Mock()
        self.model = torch.nn.Linear(1, 1)
        self.schema = AdapterSchema("base", "revision", (LayerSpec("block", 1, 1, 1),))

    def monitor(self, **kwargs):
        monitor = Monitor("supervised", self.output, self.validator, **kwargs)
        monitor.setup(self.root, self.schema, "cpu", {})
        return monitor

    def update(self, monitor, epoch):
        with torch.no_grad():
            self.model.weight.fill_(epoch)
            payload = dict(epoch=epoch, state=self.model.state_dict(), train_reconstruction_loss=1 / epoch)
            return monitor.check(epoch, self.model, payload)

    def test_training_loss_gain_resets_stale_window_count(self):
        monitor = pretrain.RollingLoss(2, .01)
        losses = [1., .995, .994, .989, .988, .988, .989, .99]
        for index, loss in enumerate(losses):
            self.assertFalse(monitor.observe(2 * index + 1, loss))
            self.assertEqual(monitor.observe(2 * index + 2, loss), index == len(losses) - 1)
        self.assertEqual([r["waiting"] for r in monitor.history], [0, 1, 2, 0, 1, 2, 3, 4])

    def test_deadline_keeps_available_best_and_reports_budget_separately(self):
        monitor = self.monitor(deadline=0)
        self.validator.evaluate.return_value = outcome(3, -.2)
        self.assertTrue(self.update(monitor, 25))
        self.assertEqual(read_summary(self.output)["stop_reason"], "budget")
        self.assertEqual(checkpoint(self.output)["epoch"], 25)

    def test_completion_count_wins_and_reward_breaks_ties_only_at_minimum_gain(self):
        monitor = self.monitor()
        self.validator.evaluate.side_effect = [
            outcome(4, -.13), outcome(4, -.125), outcome(4, -.11), outcome(5, -.2),
            outcome(4, .1), outcome(5, -.195), outcome(5, -.3),
        ]
        for step in range(25, 175, 25):
            self.assertFalse(self.update(monitor, step))
        self.assertTrue(self.update(monitor, 175))
        summary = read_summary(self.output)
        self.assertEqual(summary["stop_reason"], "plateau")
        self.assertEqual(summary["best_step"], 100)
        self.assertEqual([r["stale"] for r in summary["checks"]], [0, 1, 0, 0, 1, 2, 3])
        best = checkpoint(self.output)
        self.assertEqual(best["epoch"], 100)
        self.assertEqual(best["state"]["weight"].item(), 100)

    def test_interrupted_better_save_preserves_previous_best(self):
        monitor = self.monitor()
        self.validator.evaluate.side_effect = [outcome(3, -.2), outcome(4, -.1)]
        self.assertFalse(self.update(monitor, 25))
        before = self.output.read_bytes()

        def partial_write(payload, destination, *args, **kwargs):
            if hasattr(destination, "write"):
                destination.write(b"interrupted")
            else:
                Path(destination).write_bytes(b"interrupted")
            raise OSError("interrupted")

        with patch.object(torch, "save", side_effect=partial_write):
            with self.assertRaisesRegex(OSError, "interrupted"):
                self.update(monitor, 50)
        self.assertEqual(self.output.read_bytes(), before)
        self.assertEqual(read_summary(self.output)["best_step"], 25)


class AdaptiveTrainingTests(TrainingFixture):
    def setUp(self):
        super().setUp()
        self.enterContext(patch.dict(generator.BILLION, hidden=32, expansion=64, depth=2, condition_width=16))
        self.parent = self.parent.with_name("supervised.pt")
        self.output = self.parent.with_name("rl.pt")
        self.vectors = self.vectors.rename(self.root / "capabilities.pt")
        self.original = self.root / "tasks.jsonl"
        self.hints = self.root / "text.pt"
        original = [dict(t, capability_description=f"Hint for {t['id']}.") for t in self.tasks]
        self.original.write_text("".join(json.dumps(t) + "\n" for t in original))
        torch.save({"keys": [(t["id"], t["capability_description"]) for t in original],
                    "vectors": checkpoint(self.vectors)["vectors"].roll(1, dims=1)}, self.hints)
        self.enterContext(patch.object(validation, "SO101Policy"))
        self.enterContext(patch.object(validation, "FullAdapterSwap"))
        self.enterContext(patch.object(validation, "SyntheticScene", side_effect=self.scene))
        self.enterContext(patch.object(validation, "play", side_effect=self.validate))
        self.checked = []

    @staticmethod
    def scene(task, seed):
        return nullcontext(Scene(task, seed))

    @staticmethod
    def record(seed, success):
        metrics = dict(frames=150, success=success, object_xyz_m=[0., 0., 0.], start_xyz_m=[0., 0., 0.],
                       goal_xy_m=[.1, .1], both_jaws_contact=False, peak_lift_m=0., hold_seconds=0.,
                       settled_seconds=0., grasped_lift_3cm=False)
        return dict(seed=seed, metrics=metrics, clipped_joint_values=0,
                    targets_rad=[[0.] * 6] * 150, states_rad=[[0.] * 6] * 150, object_xyz=[[0.] * 3] * 150)

    def validate(self, runner, task, scenes, *, frames):
        self.assertEqual(task["split"], "val")
        self.assertFalse(torch.is_grad_enabled())
        self.assertEqual(frames, 150)
        records = []
        for scene in scenes:
            check, trial = divmod(len(self.checked), 18)
            records.append(self.record(scene.seed, trial < self.wins[check]))
            self.checked.append((task["id"], scene.seed))
        return records

    def test_plateau_after_hints_then_validation_and_reinforcement_rollback(self):
        # Control only the loss values seen by the stopping rule. All updates
        # still use the actual gradients from the weight encoder and generator.
        observe = pretrain.RollingLoss.observe

        def flat(monitor, step, loss):
            self.assertLessEqual(step, 225)
            return observe(monitor, step, 1.)

        self.wins = [6, 9, 8, 7, 6, 9, 8, 7, 6, 5]
        args = (self.accepted, self.root, self.parent.parent, self.profile, "cpu", self.root)
        with patch.object(pretrain.RollingLoss, "observe", new=flat):
            run("supervised", *args)
        parent = checkpoint(self.parent)
        stats = parent["warm_stats"]
        self.assertEqual((parent["encoder_steps"], parent["warm"]), (100, 225))
        self.assertEqual((stats["hint_steps"], stats["plain_steps"]), (100, 125))
        self.assertEqual([r["step"] for r in stats["warm_history"]], [125, 150, 175, 200, 225])
        self.assertEqual([r["phase"] for r in stats["curve"]], ["hinted"] * 100 + ["plain"] * 125)
        self.assertEqual(parent["epoch"], 50)
        summary = read_summary(self.parent)
        self.assertEqual([r["step"] for r in summary["checks"]], [25, 50, 75, 100, 125])
        self.assertEqual(summary["best_step"], 50)
        self.assertEqual(summary["stop_reason"], "plateau")
        self.assertFalse(list(self.parent.parent.glob("epoch-*.pt")))

        # The supervised baseline is reported at step zero. Only checkpoints
        # after actual reward updates can represent the second stage.
        run("reinforced", *args)
        summary = read_summary(self.output)
        self.assertEqual([r["step"] for r in summary["checks"]], [0, 12, 24, 36, 48])
        self.assertEqual(summary["best_step"], 12)
        self.assertEqual(summary["stop_reason"], "plateau")
        saved = checkpoint(self.output)
        self.assertEqual(saved["rl_step"], 12)
        self.assertEqual(len(saved["rl_evidence_sha256"]), 12)
        self.assertEqual(saved["rl_provenance"]["parent_sha256"], generator.digest(self.parent))
        self.assertEqual(len(self.starts), 2 * 48)
        self.assertEqual(len(set(self.checked)), 18)
        self.assertEqual(self.checked, self.checked[:18] * len(self.wins))
        self.compare()

    def compare(self):
        root = self.root / "exports"
        for path in (self.parent, self.output):
            for split in ("val", "test"):
                generator.export(path, self.capabilities, self.vectors, root / path.stem, split, "cpu")
            summary = read_summary(path)
            best = next(c for c in summary["checks"] if c["step"] == summary["best_step"])
            self.assertEqual(len(best["records"]), 18)
            for trial in best["records"]:
                adapter = root / path.stem / "correct" / f"{trial['id']}.safetensors"
                self.assertEqual(generator.digest(adapter), trial["adapter_sha256"])

        legacy = AdapterSchema(self.schema.base_model, self.schema.base_revision,
                               (LayerSpec("block.0", 32, 32, 16),))
        original = root / "original_v3"
        original.mkdir()
        for t in self.tasks:
            if t["split"] == "test":
                save_adapter(original / f"{t['id']}.safetensors",
                             {"block.0": (torch.zeros(16, 32), torch.zeros(32, 16))}, schema=legacy)

        def play(adapter, task, scenes, seeds):
            return [self.record(seed, adapter.parent.parent.name == "rl") for seed in seeds]

        with (patch.object(evaluate, "smolvla_schema", return_value=legacy),
              patch.object(evaluate, "SyntheticScene", side_effect=self.scene),
              patch.object(evaluate.Rollouts, "run", side_effect=play)):
            result = evaluate.evaluate(self.original, root, self.root / "comparison",
                                       ["supervised"], "cpu", self.profile, reinforced=self.output)
        self.assertEqual(result["selected_candidate"], "supervised")
        self.assertEqual(result["reinforced"]["steps"], 12)
        pairs = Counter((r["id"], r["seed"]) for r in result["test"]["trials"])
        self.assertEqual(len(pairs), 30)
        self.assertEqual(set(pairs.values()), {5})
        self.assertEqual(result["test"]["methods"]["reinforced"]["successes"], 30)


if __name__ == "__main__":
    unittest.main()
