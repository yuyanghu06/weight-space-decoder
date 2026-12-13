"""Offline continuation checks using real compact files and tiny simulated receipts."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from weight_space_decoder import grasp_retry as retry, grasp_scale as scale
from weight_space_decoder.adapters import AdapterSchema, LayerSpec, save_adapter
from weight_space_decoder.policy import Profile


class Scene:
    def __init__(self, task, seed):
        self.reset_episode(seed)

    def reset_episode(self, seed):
        self.seed = seed

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass


def recording(scene, *, stride):
    return dict(seed=scene.seed, stride=stride), dict(success=True)


def weights(path, value):
    schema = AdapterSchema("tiny", "1", (
        LayerSpec("arm", 32, 32, 32), LayerSpec("model.action_out_proj", 32, 32, 32),
    ))
    save_adapter(path, {
        layer.name: (torch.ones(layer.a_shape), torch.full(layer.b_shape, float(value)))
        for layer in schema.layers
    }, schema=schema)


def train(_runner, task, normal, recovery, initial, adapter, **options):
    offset = options.get("epoch_offset", 0)
    weights(adapter, task["diversity_index"] + offset + 1)
    return dict({"learning_rate": scale.LEARNING_RATE, "seed": 17, "changed_layers": 300,
                 "optimizer_reset": bool(offset),
                 "normal_episodes": len(normal), "recovery_episodes": len(recovery),
                 "initial_mse_rad2": 0.01, "final_mse_rad2": 0.005}, **options)


def previous_screen(_runner, _swap, task, adapter, initial, starts, folder, stride):
    second = int(starts[0] >= scale.RETRY_SCREEN_START)
    # Item 2's second round is worse but is still the correct starting point.
    score = [(1, 3), (1, 3), (3, 2), (2, 1), (4, 4)][task["diversity_index"]][second]
    records = [dict(seed=seed, metrics={"success": i < score}) for i, seed in enumerate(starts)]
    checksum = scale.digest(adapter)
    scale.save_json(folder / "traces/run.json", dict(
        task=task, adapter_sha256=checksum, actions_per_observation=stride, records=records,
    ))
    return dict(adapter_sha256=checksum, successes=score, trials=5, trace="traces/run.json",
                merged_coverage={"initial_adapter_sha256": scale.digest(initial)})


class RetryTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.pool = self.root / "pool"
        self.pool.mkdir()
        self.prior = self.root / "set02"
        self.output = self.root / "retry"
        self.profile = self.root / "profile.json"
        self.scratch = self.root / "scratch"
        Profile(("wrist",), "radians", [0] * 6, [1] * 6, [0] * 6, [1] * 6).save(self.profile)
        tasks = [
            dict(id=f"task-{i}", split="train", group=group, diversity_index=i,
                 command="Lift the toy", capability_description=f"layout {i}")
            for i, group in enumerate(("A", "A", "B", "C", "D"))
        ]
        for name in ("tasks", "capabilities"):
            (self.pool / f"{name}.jsonl").write_text("".join(json.dumps(t) + "\n" for t in tasks))
        self.args = dict(pool=self.pool, prior=self.prior, profile=self.profile,
                         output=self.output, scratch=self.scratch, device="cpu")
        for key, value in (("SyntheticScene", Scene), ("RecoveryScene", Scene),
                           ("run_dense_episode", recording), ("run_recovery_episode", recording)):
            self.enterContext(patch.object(scale, key, value))
        self.enterContext(patch.object(retry, "GraspFocusScene", Scene))
        self.policy = self.enterContext(patch.object(retry, "SO101Policy"))
        self.swap = self.enterContext(patch.object(retry, "FullAdapterSwap")).return_value
        self.enterContext(patch.object(retry, "_merged_coverage",
                                       side_effect=lambda _, path: {"initial_adapter_sha256": scale.digest(path)}))
        self.enterContext(patch.object(retry, "play", side_effect=self.play))
        self.fits = []
        self.enterContext(patch.object(retry, "train", side_effect=self.fit))
        self.starts = {}
        self.misalign = False

    def prepare(self, stride=50, normal=2, recovery=1):
        source = self.root / "source.safetensors"
        weights(source, 11)
        with (patch.object(scale, "SO101Policy"), patch.object(scale, "FullAdapterSwap"),
              patch.object(scale, "initial_adapter", return_value=(source, {"adapter_sha256": scale.digest(source)})),
              patch.object(scale, "train", side_effect=train),
              patch.object(scale, "evaluate", side_effect=previous_screen)):
            scale.run(self.pool, None, self.prior, self.scratch, self.profile, 0, 5, normal, recovery, 2, 10, 2.0,
                      "cpu", 1_000_000_000, actions_per_observation=stride, retry_epochs=3, retry_lr=3e-6,
                      keep_pending=True)
        self.rows = scale.indexed(scale.read_rows(self.prior / "pending.jsonl"))
        self.assertNotIn("task-4", self.rows)
        self.stride = stride

    def fit(self, runner, task, normal, recovery, initial, adapter, **options):
        name = task["id"]
        self.assertEqual(scale.digest(initial), self.rows[name]["adapter_sha256"])
        self.assertEqual(options, dict(epochs=4, learning_rate=1e-6, epoch_offset=5, actions_per_observation=self.stride,
                                       batch_size=10, focus=2.0))
        self.assertEqual(len(list(self.scratch.rglob("*.safetensors"))), 1)
        self.fits.append(name)
        return train(runner, task, normal, recovery, initial, adapter, **options)

    def play(self, _runner, task, scenes, *, frames, actions_per_observation):
        self.assertEqual(actions_per_observation, self.stride)
        name, index = task["id"], task["diversity_index"]
        old = self.swap.load.call_args.args[0].name == "prior.safetensors"
        stage = 0 if old else 2 if scenes[0].seed >= 82_100_000 else 1
        self.starts[name, stage] = [scene.seed for scene in scenes]
        wins = [(1, 4, 5), (0, 5, 3), (3, 1, 2), (4, 5, 4)][index][stage]
        return [
            dict(seed=scene.seed, initial_rad=[float(stage == 1 and self.misalign)] * 6,
                 targets_rad=[[0] * 6] * frames, states_rad=[[0] * 6] * frames,
                 object_xyz=[[0, 0, 1]] * frames, clipped_joint_values=0,
                 metrics=dict(success=i < wins, frames=frames, goal_xy_m=[0, 0]))
            for i, scene in enumerate(scenes)
        ]

    def test_limited_then_resumed_latest_50_step_fit_and_independent_rescue(self):
        self.prepare(normal=32, recovery=18)
        original = {p: scale.digest(p) for p in self.prior.rglob("*") if p.is_file()}
        result = retry.run(**self.args, limit=2)
        self.assertEqual((self.fits, result["reason"]), (["task-0", "task-2"], "limit"))
        self.assertEqual(result["verified_rescues"], 1)
        self.assertEqual(result["possible_overfits"], 1)
        result = retry.run(**self.args)
        self.assertEqual(self.fits, ["task-0", "task-2", "task-3", "task-1"])
        self.assertEqual(result["accepted"], 2)
        self.assertEqual(result["pending"], 2)
        self.assertEqual(result["verified_rescues"], 1)
        self.assertEqual([r["id"] for r in result["results"] if r["verified_rescue"]], ["task-0"])
        self.assertEqual([r["id"] for r in result["results"] if r["possible_overfit"]], ["task-2"])
        self.assertEqual(retry.run(**self.args), result)
        self.assertEqual(len(self.fits), 4)
        self.assertEqual(original, {p: scale.digest(p) for p in self.prior.rglob("*") if p.is_file()})
        for name in self.fits:
            self.assertEqual(self.starts[name, 0], self.starts[name, 1])
            self.assertTrue(set(self.starts[name, 1]).isdisjoint(self.starts[name, 2]))
        self.assertEqual(len(set(sum(self.starts.values(), []))), 40)
        self.assertEqual(len(list((self.output / "traces").iterdir())), 12)
        self.assertEqual(list(self.scratch.iterdir()), [])
        for pending, expected in ((False, ["task-0", "task-3"]), (True, ["task-2", "task-1"])):
            destination = self.root / ("weak" if pending else "accepted")
            scale.restore(self.output, destination, pending=pending)
            rows = scale.read_rows(destination / ("pending.jsonl" if pending else "accepted.jsonl"))
            self.assertEqual([row["id"] for row in rows], expected)
            for row in rows:
                self.assertEqual(scale.digest(destination / row["adapter"]), row["adapter_sha256"])
                self.assertNotEqual(row["adapter_sha256"], self.rows[row["id"]]["adapter_sha256"])
                if pending:
                    self.assertEqual(row["pending_round"], 3)

    def test_changed_seeds_or_regenerated_recordings_stop_before_loading_policy(self):
        self.prepare()
        with patch.object(scale, "run_recovery_episode", return_value=({"seed": 1}, {"success": True})):
            with self.assertRaisesRegex(ValueError, "Regenerated recovery"):
                retry.run(**self.args, limit=1)
        self.assertEqual(list(self.scratch.iterdir()), [])
        path = self.prior / "tasks/task-0.json"
        receipt = json.loads(path.read_text())
        receipt["normal"]["first_seed"] += 1
        scale.save_json(path, receipt)
        with self.assertRaisesRegex(ValueError, "recording seeds"):
            retry.run(**self.args, limit=1)
        self.policy.assert_not_called()

    def test_corrupted_or_earlier_weights_are_rejected(self):
        self.prepare()
        (self.prior / self.rows["task-0"]["part"]).write_bytes(b"wrong weights")
        with self.assertRaisesRegex(ValueError, "Changed compact weights"):
            retry.run(**self.args, limit=1)
        prior = json.loads((self.prior / "tasks/task-2.json").read_text())
        self.rows["task-2"]["adapter_sha256"] = prior["multilayer"]["adapter_sha256"]
        (self.prior / "pending.jsonl").write_text("".join(json.dumps(r) + "\n" for r in self.rows.values()))
        with self.assertRaisesRegex(ValueError, "latest training receipt"):
            retry.run(**self.args)
        self.policy.assert_not_called()

    def test_matched_starts_and_10_action_mode(self):
        self.prepare(stride=10)
        self.misalign = True
        with self.assertRaisesRegex(ValueError, "Paired starting layouts differ"):
            retry.run(**self.args, limit=1)
        self.misalign = False
        self.assertEqual(retry.run(**self.args, limit=1)["verified_rescues"], 1)
        receipt = self.output / "tasks/task-0.json"
        saved = json.loads(receipt.read_text())
        saved["paired"]["after"]["successes"] += 1
        scale.save_json(receipt, saved)
        with self.assertRaisesRegex(ValueError, "Changed after trial"):
            retry.run(**self.args, limit=1)

    def test_reject_mismatched_profile_pool_rate_or_destination(self):
        self.prepare()
        with self.assertRaisesRegex(ValueError, "separate output"):
            retry.run(**dict(self.args, output=self.prior))
        with self.assertRaisesRegex(ValueError, "lower learning rate"):
            retry.run(**self.args, lr=3e-6)
        for path in (self.profile, self.pool / "tasks.jsonl"):
            contents = path.read_text()
            path.write_text(contents + "\n")
            with self.assertRaisesRegex(ValueError, "same training pool"):
                retry.run(**self.args)
            path.write_text(contents)
        self.policy.assert_not_called()

    def test_bad_resume_never_replaces_a_complete_manifest_with_a_partial_one(self):
        self.prepare()
        retry.run(**self.args, limit=2)
        saved = {name: (self.output / name).read_bytes()
                 for name in ("summary.json", "compact.jsonl", "pending.jsonl")}
        for changed in (dict(limit=1), dict(epochs=3), dict(lr=2e-6)):
            with self.assertRaisesRegex(ValueError, "Changed retry inputs"):
                retry.run(**self.args, **changed)
        receipt = self.output / "tasks/task-2.json"
        result = json.loads(receipt.read_text())
        result["initialization"]["pending_round"] = 1
        scale.save_json(receipt, result)
        with self.assertRaisesRegex(ValueError, "Changed retry settings"):
            retry.run(**self.args, limit=2)
        self.assertEqual(self.fits, ["task-0", "task-2"])
        for name, contents in saved.items():
            self.assertEqual((self.output / name).read_bytes(), contents)


if __name__ == "__main__":
    unittest.main()
