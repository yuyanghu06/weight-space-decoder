"""Exercise the bounded-storage specialist loop using tiny CPU adapter files."""

from contextlib import nullcontext
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from weight_space_decoder import grasp_scale as scale
from weight_space_decoder.adapters import AdapterSchema, LayerSpec, load_adapter, save_adapter
from weight_space_decoder.policy import Profile
from weight_space_decoder.smolvla import smolvla_schema


def write_adapter(path, common=1.0, variable=2.0):
    layers = (LayerSpec("arm", 32, 32, 32), LayerSpec("model.action_out_proj", 32, 32, 32))
    schema = AdapterSchema("fixture", "rev", layers)
    factors = {
        layer.name: (torch.full(layer.a_shape, common if i == 0 else variable),
                     torch.full(layer.b_shape, variable))
        for i, layer in enumerate(layers)
    }
    save_adapter(path, factors, schema=schema)


def screening_receipt(task, adapter, initial, starts, folder, stride, successes):
    checksum = scale.digest(adapter)
    records = [dict(seed=seed, metrics={"success": i < successes}) for i, seed in enumerate(starts)]
    scale.save_json(folder / "traces/run.json", {
        "task": task, "adapter_sha256": checksum, "actions_per_observation": stride, "records": records,
    })
    return dict(successes=successes, trials=5, trace="traces/run.json", adapter_sha256=checksum,
                merged_coverage={"initial_adapter_sha256": scale.digest(initial)})


class ScaleTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.pool = self.root / "pool"
        self.pool.mkdir()
        self.tasks = [dict(id=f"item-{i}", split="train", group="grasp", anchor_id="original",
                           diversity_index=70 + i, capability_description="detailed") for i in range(3)]
        self.write_pool()
        self.profile = self.root / "profile.json"
        Profile(("wrist",), "radians", [0] * 6, [1] * 6, [0] * 6, [1] * 6).save(self.profile)
        self.output = self.root / "result"

    def write_pool(self):
        for path, rows in (("tasks", self.tasks), ("capabilities", [dict(t, capability_description="plain")
                                                                   for t in self.tasks])):
            (self.pool / f"{path}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))

    def test_only_training_anchors_or_exactly_zero_base_initialization(self):
        path, origin = scale.initial_adapter(self.tasks[0], {}, None, "", self.root)
        self.assertEqual(origin["type"], "base")
        for a, b in load_adapter(path, smolvla_schema(16, full=True)).values():
            self.assertFalse(a.any() or b.any())
        source = self.root / "fit/adapters/original.safetensors"
        source.parent.mkdir(parents=True)
        write_adapter(source)
        row = dict(id="original", group="grasp", split="train", adapter="adapters/original.safetensors",
                   profile_sha256="hash", adapter_sha256=scale.digest(source))
        args = (self.root, "hash", self.root)
        path, origin = scale.initial_adapter(self.tasks[0], {"original": row}, *args)
        self.assertEqual(path, source)
        self.assertEqual(origin["id"], "original")
        with self.assertRaisesRegex(ValueError, "training-only"):
            scale.initial_adapter(self.tasks[0], {"original": dict(row, split="val")}, *args)
        self.tasks[0]["split"] = "test"
        self.write_pool()
        with self.assertRaisesRegex(ValueError, "training-only"):
            scale.read_pool(self.pool)

    def test_rolling_cleanup_admission_resume_and_byte_identical_restore(self):
        installed = {}
        scratch = self.root / "scratch"
        args = (self.pool, None, self.output, scratch, self.profile, 0, 3, 1, 1, 1, 10, 2, "cpu")
        seeds = []

        def collect(scene, *, stride):
            self.assertEqual(stride, 10)
            seeds.append(scene.reset_episode.call_args.args[0])
            return {"seed": seeds[-1]}, {"success": True}

        def train(_runner, task, _normal, _fixes, _initial, adapter, **_kwargs):
            write_adapter(adapter, variable=float(task["diversity_index"]))
            installed[task["id"]] = adapter.read_bytes()
            return dict(changed_layers=300, learning_rate=scale.LEARNING_RATE, **_kwargs)

        def evaluate(_runner, _swap, task, adapter, _initial, starts, folder, stride):
            self.assertEqual(starts[0], scale.SCREEN_START + task["diversity_index"] * 5)
            self.assertEqual(stride, 10)
            return screening_receipt(task, adapter, _initial, starts, folder, stride,
                                     3 if task["id"] == "item-1" else 4)

        with (patch.object(scale, "SyntheticScene") as scene, patch.object(scale, "RecoveryScene") as recovery,
              patch.object(scale, "run_dense_episode", side_effect=collect),
              patch.object(scale, "run_recovery_episode", side_effect=collect),
              patch.object(scale, "SO101Policy") as policy, patch.object(scale, "FullAdapterSwap"),
              patch.object(scale, "train", side_effect=train), patch.object(scale, "evaluate", side_effect=evaluate)):
            scene.return_value.__enter__.return_value = scene
            recovery.return_value.__enter__.return_value = recovery
            stopped = scale.run(*args, max_bytes=1)
            self.assertEqual(stopped["reason"], "storage_limit")
            self.assertEqual(stopped["next_offset"], 0)
            policy.assert_not_called()
            result = scale.run(*args, max_bytes=1_000_000_000)
            self.assertEqual(result["completed"], 3)
            self.assertEqual(result["accepted"], 2)
            self.assertEqual(list(scratch.iterdir()), [])
            self.assertEqual(scale.run(*args, max_bytes=1_000_000_000)["accepted"], 2)
            policy.assert_called_once()
        self.assertEqual(seeds, [4_070_001, 4_070_501, 4_071_001, 4_071_501, 4_072_001, 4_072_501])
        parts = sorted((self.output / "parts").iterdir())
        self.assertEqual([p.name for p in parts], ["item-0.safetensors.gz", "item-2.safetensors.gz"])
        self.assertFalse((self.output / "pending.jsonl").exists())
        restored = self.root / "restored"
        scale.restore(self.output, restored)
        rows = scale.read_rows(restored / "accepted.jsonl")
        self.assertEqual([row["id"] for row in rows], ["item-0", "item-2"])
        for row in rows:
            self.assertEqual(row["capability_description"], "plain")
            self.assertEqual((restored / row["adapter"]).read_bytes(), installed[row["id"]])
        parts[0].write_bytes(b"corrupted")
        with self.assertRaisesRegex(ValueError, "Changed adapter part"):
            scale.restore(self.output, self.root / "corrupt")

    def test_50_step_retry_keeps_matching_round_weights_and_evidence(self):
        args = (self.pool, None, self.output, self.root / "scratch", self.profile,
                0, 3, 1, 1, 2, 10, 2, "cpu", 1_000_000_000)
        options = dict(actions_per_observation=50, retry_epochs=1, retry_lr=3e-6, keep_pending=True)
        scores = {"item-0": [4], "item-1": [1, 5], "item-2": [3, 1]}
        weights = {}
        starts_seen = set()

        def collect(scene, *, stride):
            self.assertEqual(stride, 50)
            return {"seed": scene.reset_episode.call_args.args[0]}, {"success": True}

        def train(_runner, task, _normal, _fixes, initial, adapter, **kwargs):
            name = task["id"]
            retry = "epoch_offset" in kwargs
            self.assertEqual(kwargs["actions_per_observation"], 50)
            self.assertEqual(kwargs["epochs"], 1 if retry else 2)
            if retry:
                self.assertEqual(kwargs["epoch_offset"], 2)
                self.assertEqual(kwargs["learning_rate"], 3e-6)
                self.assertEqual(initial.read_bytes(), weights[name, False])
            write_adapter(adapter, variable=float(task["diversity_index"] + 100 * retry))
            weights[name, retry] = adapter.read_bytes()
            return dict({"learning_rate": scale.LEARNING_RATE, "changed_layers": 300}, **kwargs)

        def evaluate(_runner, _swap, task, adapter, initial, starts, folder, stride):
            self.assertEqual(stride, 50)
            self.assertTrue(starts_seen.isdisjoint(starts))
            starts_seen.update(starts)
            retry = starts[0] >= scale.RETRY_SCREEN_START
            return screening_receipt(task, adapter, initial, starts, folder, stride,
                                     scores[task["id"]][int(retry)])

        with (patch.object(scale, "SyntheticScene") as scene, patch.object(scale, "RecoveryScene") as recovery,
              patch.object(scale, "run_dense_episode", side_effect=collect),
              patch.object(scale, "run_recovery_episode", side_effect=collect),
              patch.object(scale, "SO101Policy") as policy, patch.object(scale, "FullAdapterSwap"),
              patch.object(scale, "train", side_effect=train), patch.object(scale, "evaluate", side_effect=evaluate)):
            scene.return_value.__enter__.return_value = scene
            recovery.return_value.__enter__.return_value = recovery
            summary = scale.run(*args, **options)
            self.assertEqual(summary["accepted"], 2)
            self.assertEqual(summary["pending"], 1)
            self.assertEqual(scale.run(*args, **options), summary)
            policy.assert_called_once()
            self.assertEqual(len(starts_seen), 25)
            self.assertNotIn(("item-0", True), weights)
            for name, expected in scores.items():
                saved = json.loads((self.output / "tasks" / f"{name}.json").read_text())
                self.assertEqual([r["multilayer"]["successes"] for r in saved["rounds"]], expected)
                self.assertEqual(saved["selected_round"], expected.index(max(expected)) + 1)
                self.assertEqual(saved["multilayer"]["successes"], max(expected))
                self.assertEqual(saved["training"]["changed_layers"], 300)
                self.assertTrue(all((self.output / r["multilayer"]["trace"]).exists() for r in saved["rounds"]))
            restored = self.root / "restored"
            scale.restore(self.output, restored)
            for name, retry in (("item-0", False), ("item-1", True)):
                self.assertEqual((restored / "adapters" / f"{name}.safetensors").read_bytes(), weights[name, retry])
            self.assertFalse((restored / "adapters/item-2.safetensors").exists())
            self.assertFalse((restored / "pending.jsonl").exists())
            self.assertEqual([r["id"] for r in scale.read_rows(restored / "accepted.jsonl")], ["item-0", "item-1"])
            # Round two fell to 1/5. Keep those latest weights for further
            # optimization while retaining round one's 3/5 as the best score.
            saved = json.loads((self.output / "tasks/item-2.json").read_text())
            self.assertEqual(saved["status"], "pending")
            self.assertEqual(saved["multilayer"]["successes"], 3)
            weak = self.root / "weak"
            scale.restore(self.output, weak, pending=True)
            self.assertFalse((weak / "accepted.jsonl").exists())
            row, = scale.read_rows(weak / "pending.jsonl")
            self.assertEqual((row["id"], row["status"], row["pending_round"], row["successes"]),
                             ("item-2", "pending", 2, 1))
            self.assertEqual((weak / row["adapter"]).read_bytes(), weights["item-2", True])
            self.assertEqual(row["adapter_sha256"], saved["rounds"][1]["multilayer"]["adapter_sha256"])
            with self.assertRaises(FileExistsError):
                scale.restore(self.output, restored, pending=True)
            for change in (dict(actions_per_observation=10), dict(retry_epochs=2), dict(retry_lr=1e-6),
                           dict(keep_pending=False)):
                with self.assertRaisesRegex(ValueError, "Changed inputs"):
                    scale.run(*args, **(options | change))
            path = self.output / "tasks/item-1.json"
            saved = json.loads(path.read_text())
            saved["rounds"][0]["rollout_seeds"] = saved["rounds"][1]["rollout_seeds"]
            scale.save_json(path, saved)
            with self.assertRaisesRegex(ValueError, "evidence"):
                scale.run(*args, **options)

    def test_single_round_pending_cannot_be_restored_as_qualified(self):
        self.output.mkdir()
        (self.output / "parts").mkdir()
        path = self.root / "toy.safetensors"
        write_adapter(path)
        row = dict(id="toy", split="train", successes=3, trials=5, status="pending", pending_round=1,
                   **scale.compact(path, self.output))
        summary = scale.progress(self.output, [], 1, 0, "complete", [row])
        self.assertEqual((summary["accepted"], summary["pending"]), (0, 1))
        restored = self.root / "weak"
        scale.restore(self.output, restored, pending=True)
        self.assertEqual(path.read_bytes(), (restored / "adapters/toy.safetensors").read_bytes())
        with self.assertRaisesRegex(ValueError, "no passing"):
            scale.restore(self.output, self.root / "passing")
        forged = dict(row, successes=4)
        (self.output / "compact.jsonl").write_text(json.dumps(forged) + "\n")
        with self.assertRaisesRegex(ValueError, "Invalid compact admission"):
            scale.restore(self.output, self.root / "wrong")
        (self.output / row["part"]).write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError, "Changed adapter part"):
            scale.restore(self.output, self.root / "corrupt", pending=True)

    def test_inconsistent_retry_options_are_rejected(self):
        args = (self.pool, None, self.output, self.root / "scratch", self.profile,
                0, 3, 1, 1, 2, 10, 2, "cpu", 1_000_000_000)
        for options in (dict(actions_per_observation=15), dict(retry_epochs=-1),
                        dict(retry_lr=3e-6), dict(retry_epochs=1, retry_lr=0),
                        dict(retry_epochs=1, retry_lr=float("nan"))):
            with self.subTest(options=options), self.assertRaises(ValueError):
                scale.run(*args, **options)
        self.assertFalse(self.output.exists())

    def test_do_not_reuse_changed_shared_matrices(self):
        self.output.mkdir()
        (self.output / "parts").mkdir()
        for value in (1.0, 2.0):
            path = self.root / f"{value}.safetensors"
            write_adapter(path, common=value)
            with (nullcontext() if value == 1.0 else self.assertRaisesRegex(ValueError, "different shared")):
                scale.compact(path, self.output)


if __name__ == "__main__":
    unittest.main()
