"""Check the corrective training data, optimization and admission without loading SmolVLA."""

from contextlib import nullcontext
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from weight_space_decoder import grasp_fit as fit
from weight_space_decoder.multilayer import BLOCKS, DISCONNECTED
from weight_space_decoder.policy import Profile


def save_record(path, seed, *, correction=False, success=True):
    frames = np.arange(0, 150, 10)
    wrist = np.broadcast_to(frames.astype(np.uint8)[:, None, None, None], (15, 256, 256, 3))
    angles = np.broadcast_to(np.arange(150, dtype=np.float32)[:, None], (150, 6))
    extra = {"recovery_frame": 50} if correction else {}
    np.savez_compressed(path, states_rad=angles, targets_rad=angles + 1, wrist=wrist[::5],
                        wrist_dense=wrist, wrist_dense_frames=frames, seed=seed, success=success, **extra)


def changes():
    updates = {f"{prefix}.{i}.layer": 1.0 for prefix, count in BLOCKS.values() for i in range(count)}
    updates.update(dict.fromkeys(DISCONNECTED, 0.0))
    updates.update({f"extra_{i}": 1.0 for i in range(305 - len(updates))})
    return updates


class GraspFitTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.normal = self.root / "normal.npz"
        self.recovery = self.root / "correction.npz"
        save_record(self.normal, 3_000_001)
        save_record(self.recovery, 2_000_001, correction=True)

    def test_wrist_state_and_action_prefix_use_the_same_clock(self):
        for stride in (10, 50):
            batch = fit.read_views([self.normal], [self.recovery], stride)
            steps = 150 // stride
            frames = torch.tensor([*range(0, 150, stride), *range(50, 150, stride)])
            self.assertEqual(batch.rows.tolist(), list(range(steps)) + list(range(steps + 50 // stride, 2 * steps)))
            self.assertTrue(torch.equal(batch.images[:, 0, 0, 0], frames))
            self.assertTrue(torch.equal(batch.states[:, 0], frames))
            self.assertTrue(torch.equal(batch.targets[:, :, 0], frames[:, None] + torch.arange(1, stride + 1)))
            self.assertEqual(batch.recovery.sum().item(), 100 // stride)
            self.assertEqual(batch.seeds, [3_000_001, 2_000_001])

    def test_no_failed_recovery_reversed_collections_or_repeated_seeds(self):
        with self.assertRaisesRegex(ValueError, "misclassified"):
            fit.read_views([self.recovery], [self.normal], 10)
        save_record(self.recovery, 3_000_001, correction=True)
        with self.assertRaisesRegex(ValueError, "distinct"):
            fit.read_views([self.normal], [self.recovery], 10)
        save_record(self.recovery, 2_000_001, correction=True, success=False)
        with self.assertRaisesRegex(ValueError, "Failed"):
            fit.read_views([self.normal], [self.recovery], 10)

    def test_optimization_uses_only_corrective_targets_and_executed_prefix(self):
        parameter = torch.nn.Parameter(torch.zeros(50, 6))
        layers = SimpleNamespace(
            parameters=lambda: [parameter], coverage=changes, save=lambda path: path.write_bytes(b"updated"),
        )
        cfg = SimpleNamespace(num_steps=1, device="cpu", max_action_dim=32)
        runner = SimpleNamespace(policy=SimpleNamespace(config=cfg), profile=SimpleNamespace(units="radians"))
        seen = []
        draws = []

        def predict(_runner, command, states, images, noise):
            self.assertEqual(command, "Pick it up")
            self.assertEqual(noise.shape, (len(states), 50, 32))
            if torch.is_grad_enabled():
                draws.append((states.clone(), noise.clone()))
            return parameter.expand(len(states), 50, 6)

        def loss(predicted, targets, rows, focus, **kwargs):
            seen.extend(zip(rows.tolist(), kwargs["recovery"].tolist()))
            self.assertEqual(focus, 2)
            return original_loss(predicted, targets, rows, focus, **kwargs)

        original_loss = fit.grasp_mse
        output = self.root / "adapter"
        with (patch.object(fit, "full_inject", return_value=nullcontext(layers)),
              patch.object(fit, "predict", side_effect=predict),
              patch.object(fit, "grasp_mse", side_effect=loss)):
            report = fit.train(runner, {"command": "Pick it up"}, [self.normal], [self.recovery],
                               self.root / "initial", output, epochs=1, batch_size=8, focus=2,
                               actions_per_observation=10)
        self.assertEqual(sorted(seen), [(i, False) for i in range(15)] + [(i, True) for i in range(20, 30)])
        self.assertEqual(report["changed_layers"], 300)
        self.assertEqual(report["steps"], 4)
        self.assertEqual(report["episodes"], 2)
        self.assertTrue((parameter[:10] > 0).all())
        self.assertEqual(torch.count_nonzero(parameter[10:]), 0)
        self.assertEqual(output.read_bytes(), b"updated")

        # Continuing must use the next epoch's shuffle and noise, not replay epoch one.
        args = (runner, {"command": "Pick it up"}, [self.normal], [self.recovery], output, output)
        draws.clear()
        with (patch.object(fit, "full_inject", return_value=nullcontext(layers)),
              patch.object(fit, "predict", side_effect=predict)):
            fit.train(*args, epochs=2, batch_size=8, focus=2, actions_per_observation=10)
            epoch_two = draws[4:]
            draws.clear()
            retry = fit.train(*args, epochs=1, batch_size=8, focus=2, actions_per_observation=10,
                              learning_rate=3e-6, epoch_offset=1)
            self.assertEqual(retry["learning_rate"], 3e-6)
            self.assertTrue(retry["optimizer_reset"])
            for (states, noise), (continued_states, continued_noise) in zip(epoch_two, draws, strict=True):
                self.assertTrue(torch.equal(states, continued_states))
                self.assertTrue(torch.equal(noise, continued_noise))

    def test_prior_adapter_requires_matching_description_success_and_digest(self):
        path = self.root / "previous"
        path.write_bytes(b"prior")
        capability = {"id": "toy", "split": "train", "capability_description": "a red toy"}
        prior = dict(capability, adapter="previous", adapter_sha256=fit.digest(path), trials=5, successes=4)

        def start(row):
            return fit.starting_adapter(capability, capability, {}, self.root, "profile",
                                        {"toy": row}, self.root / "accepted.jsonl")

        self.assertEqual(start(prior), (path, fit.digest(path)))
        for row in (dict(prior, successes=3), dict(prior, capability_description="another toy"),
                    dict(prior, adapter_sha256="bad")):
            with self.assertRaises(ValueError):
                start(row)

    def test_five_fresh_starts_publish_and_resume_with_both_recording_hashes(self):
        task = {"id": "toy", "command": "Lift it", "group": "grasp", "split": "train"}
        profile = self.root / "profile.json"
        Profile(("wrist",), "radians", [0] * 6, [1] * 6, [0] * 6, [1] * 6).save(profile)
        initial = self.root / "fit/adapters/toy.safetensors"
        initial.parent.mkdir(parents=True)
        initial.write_bytes(b"initial")
        prior = dict(task, adapter="adapters/toy.safetensors", adapter_sha256=fit.digest(initial),
                     profile_sha256=fit.digest(profile))
        for rel, row in (("tasks.jsonl", task), ("capabilities.jsonl", dict(task, capability_description="lift")),
                         ("fit/manifest.jsonl", prior)):
            (self.root / rel).write_text(json.dumps(row) + "\n")
        for name, path in (("normal", self.normal), ("fix", self.recovery)):
            dest = self.root / name / "toy"
            dest.mkdir(parents=True)
            path.rename(dest / "000.npz")
        output = self.root / "output"
        args = (self.root, self.root / "normal", self.root / "fix", output, profile, None,
                0, 1, "cpu", 2, 10, 2.0, 10)

        def train(_runner, _task, _normal, _fix, _initial, adapter, **_kwargs):
            adapter.write_bytes(b"updated")
            return {"steps": 5}

        def play(_runner, _task, seeds, *, frames, actions_per_observation):
            self.assertEqual(actions_per_observation, 10)
            self.assertEqual(seeds, list(range(fit.FRESH_START + 35, fit.FRESH_START + 40)))
            return [dict(seed=seed, metrics={"success": i < 4}, states_rad=[0] * frames,
                         targets_rad=[0] * frames, object_xyz=[0] * frames)
                    for i, seed in enumerate(seeds)]

        with (patch.object(fit, "select_tasks", return_value=[(7, task)]),
              patch.object(fit, "SO101Policy") as policy, patch.object(fit, "FullAdapterSwap") as swap,
              patch.object(fit, "GraspFocusScene", side_effect=lambda _task, seed: nullcontext(seed)),
              patch.object(fit, "train", side_effect=train), patch.object(fit, "play", side_effect=play)):
            swap.return_value.merged_changes.return_value = changes()
            summary = fit.run(*args)
            self.assertEqual(summary["accepted"], 1)
            self.assertEqual(fit.read_rows(output / "accepted.jsonl")[0]["successes"], 4)
            self.assertEqual(fit.run(*args), summary)
            policy.assert_called_once()
            swap.return_value.restore.assert_called_once()
            (self.root / "fix/toy/000.npz").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "Recorded inputs changed"):
                fit.run(*args)


class ContinuationTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.first = self.root / "first"
        self.retry = self.root / "retry"
        profile = self.root / "profile.json"
        Profile(("wrist",), "radians", [0] * 6, [1] * 6, [0] * 6, [1] * 6).save(profile)
        tasks = [dict(id=name, group="grasp", command="Lift it", split="train")
                 for name in ("weak", "other", "strong")]
        caps = [dict(task, capability_description="Lift a toy") for task in tasks]
        fits = []
        for task in tasks:
            name = task["id"]
            for folder in ("normal", "fix"):
                path = self.root / folder / name / "000.npz"
                path.parent.mkdir(parents=True)
                path.write_bytes(folder.encode())
            path = self.root / "fit" / "adapters" / f"{name}.safetensors"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(name.encode())
            fits.append(dict(task, adapter=f"adapters/{name}.safetensors", adapter_sha256=fit.digest(path),
                             profile_sha256=fit.digest(profile)))
        for path, rows in (("tasks.jsonl", tasks), ("capabilities.jsonl", caps), ("fit/manifest.jsonl", fits)):
            (self.root / path).write_text("".join(json.dumps(row) + "\n" for row in rows))
        self.options = dict(
            source_root=self.root, normal_root=self.root / "normal", recovery_root=self.root / "fix",
            profile=profile, initial_manifest=None, offset=0, limit=3, device="cpu", epochs=2,
            batch_size=10, focus=2.0, actions_per_observation=10,
        )

        def train(_runner, _task, _normal, _fix, previous, adapter, **kwargs):
            adapter.write_bytes(previous.read_bytes() + b" updated")
            return dict({"steps": 5, "changed_layers": 300, "learning_rate": fit.LEARNING_RATE}, **kwargs)

        def play(_runner, task, seeds, *, frames, **_kwargs):
            successes = {"weak": 1, "other": 3, "strong": 4}[task["id"]]
            return [dict(seed=seed, metrics={"success": i < successes}, states_rad=[0] * frames,
                         targets_rad=[0] * frames, object_xyz=[0] * frames)
                    for i, seed in enumerate(seeds)]

        self.enterContext(patch.object(fit, "select_tasks", return_value=list(enumerate(tasks, 7))))
        self.enterContext(patch.object(fit, "SO101Policy"))
        swap = self.enterContext(patch.object(fit, "FullAdapterSwap"))
        swap.return_value.merged_changes.return_value = changes()
        self.enterContext(patch.object(fit, "GraspFocusScene", side_effect=lambda _task, seed: nullcontext(seed)))
        self.train = self.enterContext(patch.object(fit, "train", side_effect=train))
        self.enterContext(patch.object(fit, "play", side_effect=play))
        fit.run(**self.options, output=self.first)
        self.train.reset_mock()
        self.options.update(output=self.retry, continue_from=self.first, epochs=1)

    def test_retry_all_weak_or_a_specific_subset_and_resume(self):
        original = {p: fit.digest(p) for p in self.first.rglob("*") if p.is_file()}
        summary = fit.run(**self.options, weak_only=True, learning_rate=3e-6)
        self.assertEqual(summary["selected_ids"], ["weak", "other"])
        self.assertEqual(summary["epoch_offset"], 2)
        self.assertEqual(summary["round"], 1)
        self.assertEqual(summary["learning_rate"], 3e-6)
        self.assertEqual(self.train.call_count, 2)
        self.assertEqual(fit.run(**self.options, weak_only=True, learning_rate=3e-6), summary)
        self.assertEqual(self.train.call_count, 2)
        self.assertEqual({p: fit.digest(p) for p in original}, original)
        result = json.loads((self.retry / "tasks/weak.json").read_text())
        inputs = result["inputs"]
        self.assertEqual(inputs["previous_successes"], 1)
        self.assertEqual(inputs["previous_result_sha256"], fit.digest(self.first / "tasks/weak.json"))
        self.assertEqual(inputs["original_adapter_sha256"], fit.digest(self.first / "adapters/weak.safetensors"))
        self.assertEqual(inputs["rollout_seeds"], fit.screen_seeds(7, 1))
        self.assertTrue(set(inputs["rollout_seeds"]).isdisjoint(fit.screen_seeds(7, 0)))
        self.assertEqual((self.retry / "adapters/weak.safetensors").read_bytes(), b"weak updated updated")
        second = dict(self.options, continue_from=self.retry, output=self.root / "second")
        resumed = fit.run(**second, weak_only=True, task_ids=["other"])
        self.assertEqual(resumed["selected_ids"], ["other"])
        self.assertEqual(resumed["epoch_offset"], 3)
        self.assertEqual(resumed["learning_rate"], 3e-6)
        self.assertEqual(resumed["round"], 2)

    def test_unfiltered_continuation_and_no_clobber(self):
        with self.assertRaisesRegex(ValueError, "separate output"):
            fit.run(**dict(self.options, output=self.first))
        summary = fit.run(**self.options)
        self.assertEqual(summary["completed"], 3)
        self.assertEqual(summary["learning_rate"], fit.LEARNING_RATE)
        original = fit.digest(self.retry / "summary.json")
        with self.assertRaises(FileExistsError):
            fit.run(**self.options, learning_rate=3e-6)
        self.assertEqual(fit.digest(self.retry / "summary.json"), original)

    def test_reject_changed_stride_settings_or_recordings_before_training(self):
        for kwargs in ({"actions_per_observation": 50}, {"batch_size": 8}, {"focus": 1.0},
                       {"learning_rate": 1.0}, {"learning_rate": 0}, {"task_ids": ["unknown"]}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                fit.run(**dict(self.options, **kwargs))
        (self.root / "fix/weak/000.npz").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "evidence differs"):
            fit.run(**self.options)
        self.train.assert_not_called()

    def test_corrupted_weak_adapter_is_never_loaded(self):
        (self.first / "adapters/weak.safetensors").write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError, "adapter changed"):
            fit.run(**self.options, weak_only=True)
        self.train.assert_not_called()


if __name__ == "__main__":
    unittest.main()
