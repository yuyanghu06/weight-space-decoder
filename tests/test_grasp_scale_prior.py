"""Verify that each new layout starts from its own screened training anchor."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from weight_space_decoder import grasp_scale as scale
from weight_space_decoder.adapters import AdapterSchema, LayerSpec, save_adapter
from weight_space_decoder.policy import Profile


def save_rows(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def adapter(path, value, rank=32):
    """Use small matrices with the production matrix count and schema metadata."""
    layers = tuple(LayerSpec(f"layer.{i}", 32, 32, rank) for i in range(304))
    schema = AdapterSchema(scale.BASE_MODEL, scale.BASE_REVISION,
                           layers + (LayerSpec("model.action_out_proj", 32, 32, rank),))
    save_adapter(path, {
        layer.name: (torch.full(layer.a_shape, value if layer.name == "model.action_out_proj" else 1.0),
                     torch.full(layer.b_shape, value))
        for layer in schema.layers
    }, schema=schema)


class QualifiedAnchorTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.pool = self.root / "new"
        self.source = self.root / "expanded"
        self.manifest = self.root / "full/accepted.jsonl"
        self.profile = self.root / "profile.json"
        Profile(("wrist",), "radians", [0] * 6, [1] * 6, [0] * 6, [1] * 6).save(self.profile)
        self.profile_hash = scale.digest(self.profile)
        self.pool.mkdir()
        (self.source / "fit/adapters").mkdir(parents=True)
        originals = [
            dict(id=name, task_id=name, command="Lift the " + name, split="train", object=name,
                 color="red", table="checker", group="grasp", destination="hold",
                 destination_color=None, start_pan=0.1, pan=0, capability_description="original " + name)
            for name in ["toy", "cube"]
        ]
        self.tasks = [dict(row, id="new-" + row["id"], task_id="new-" + row["id"], anchor_id=row["id"],
                           diversity_index=i, start_pan=0.13) for i, row in enumerate(originals)]
        for base, records in ((self.source, originals), (self.pool, self.tasks)):
            save_rows(base / "tasks.jsonl", records)
            save_rows(base / "capabilities.jsonl", [dict(r, capability_description="plain " + r["id"]) for r in records])
        self.sources = {}
        for row in originals:
            path = self.source / "fit/adapters" / (row["id"] + ".safetensors")
            path.write_bytes(row["id"].encode())
            self.sources[row["id"]] = dict(
                row, adapter="adapters/" + path.name, adapter_sha256=scale.digest(path),
                episodes=50, episode_sha256={"000.npz": "sha"}, profile_sha256=self.profile_hash,
            )
        fits = self.source / "fit/manifest.jsonl"
        save_rows(fits, self.sources.values())
        self.config = dict(profile_sha256=self.profile_hash, initial_manifest_sha256=scale.digest(fits))
        origin = self.manifest.parent / "study/retries/round-1"
        self.full = origin / "adapters/temporary-name/toy.safetensors"
        self.full.parent.mkdir(parents=True)
        adapter(self.full, 2.0)
        self.row = dict(originals[0], capability_description="plain toy", successes=4, trials=5,
                        adapter=str(self.full.relative_to(self.manifest.parent)), adapter_sha256=scale.digest(self.full))
        save_rows(self.manifest, [self.row])
        fit_hash = self.sources["toy"]["adapter_sha256"]
        self.receipt = origin / "tasks/toy.json"
        self.receipt.parent.mkdir()
        self.evidence = dict(
            id="toy", adapter=str(self.full.relative_to(origin)),
            training={"changed_layers": 300},
            inputs=dict(
                profile_sha256=self.profile_hash, fit_manifest_sha256=scale.digest(fits),
                tasks_sha256=scale.digest(self.source / "tasks.jsonl"),
                capabilities_sha256=scale.digest(self.source / "capabilities.jsonl"),
                original_adapter_sha256=fit_hash, episode_sha256=self.sources["toy"]["episode_sha256"],
            ),
            multilayer=dict(successes=4, trials=5, adapter_sha256=self.row["adapter_sha256"],
                            merged_coverage={"initial_adapter_sha256": fit_hash}),
        )
        scale.save_json(self.receipt, self.evidence)

    def priors(self):
        return scale.qualified_anchors(self.tasks, self.sources, self.source, self.manifest, self.config)

    def test_checks_identity_gate_command_and_provenance(self):
        with self.assertRaisesRegex(ValueError, "requires --source-root"):
            scale.qualified_anchors(self.tasks, {}, None, self.manifest, self.config)
        for changes in (dict(split="test"), dict(command="move it"), dict(task_id="cube"),
                        dict(successes=3), dict(successes=5, trials=6), dict(color="blue"),
                        dict(adapter="study/adapters/cube.safetensors")):
            save_rows(self.manifest, [dict(self.row, **changes)])
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.priors()
        save_rows(self.manifest, [self.row])
        for key in ("profile_sha256", "fit_manifest_sha256", "original_adapter_sha256", "episode_sha256"):
            scale.save_json(self.receipt, dict(self.evidence, inputs=self.evidence["inputs"] | {key: "changed"}))
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "training evidence"):
                self.priors()
        scale.save_json(self.receipt, self.evidence)
        self.tasks[0]["anchor_id"] = "cube"
        with self.assertRaisesRegex(ValueError, "command or skill"):
            self.priors()

    def test_direct_and_retry_paths_require_their_own_receipts(self):
        self.assertEqual(self.priors()["toy"][1]["result_sha256"], scale.digest(self.receipt))
        direct = self.manifest.parent / "set0"
        save_rows(self.manifest, [dict(self.row, adapter="set0/adapters/toy.safetensors")])
        with self.assertRaisesRegex(ValueError, "Missing accepted training evidence"):
            self.priors()
        receipt = direct / "tasks/toy.json"
        receipt.parent.mkdir(parents=True)
        scale.save_json(receipt, dict(self.evidence, adapter="adapters/toy.safetensors"))
        path, origin = self.priors()["toy"]
        self.assertEqual(path, direct / "adapters/toy.safetensors")
        self.assertEqual(origin["result_sha256"], scale.digest(receipt))

    def test_nested_round_two_manifest_uses_its_own_study_receipt(self):
        root = self.manifest.parent
        for name in ("study", "set0"):
            study = root / name
            self.manifest = study / "retries/round-2/accepted.jsonl"
            self.manifest.parent.mkdir(parents=True)
            path = study / "adapters/toy.safetensors"
            path.parent.mkdir()
            path.write_bytes(self.full.read_bytes())
            save_rows(self.manifest, [dict(self.row, adapter="../../adapters/toy.safetensors")])
            with self.assertRaisesRegex(ValueError, "Missing accepted training evidence"):
                self.priors()
            receipt = study / "tasks/toy.json"
            receipt.parent.mkdir()
            scale.save_json(receipt, dict(self.evidence, adapter="adapters/toy.safetensors"))
            loaded, origin = scale.initial_adapter(
                self.tasks[0], self.sources, self.source, self.profile_hash, self.root, self.priors(),
            )
            self.assertEqual(loaded, path)
            self.assertEqual(origin["result_sha256"], scale.digest(receipt))

    def test_round_two_manifest_carries_forward_study_and_first_round(self):
        root = self.manifest.parent
        self.manifest = root / "retries/round-2/accepted.jsonl"
        self.manifest.parent.mkdir(parents=True)
        caps = scale.indexed(scale.read_rows(self.source / "capabilities.jsonl"))
        entries = [
            ("toy", root / "study", "adapters/toy.safetensors", "../../study/"),
            ("cube", root / "retries/round-1", "adapters/cube-suffix/cube.safetensors", "../round-1/"),
        ]
        rows = []
        for name, folder, local, prefix in entries:
            path = folder / local
            path.parent.mkdir(parents=True)
            adapter(path, 3.0)
            fit = self.sources[name]["adapter_sha256"]
            receipt = folder / f"tasks/{name}.json"
            receipt.parent.mkdir()
            scale.save_json(receipt, dict(
                self.evidence, id=name, adapter=local,
                inputs=dict(self.evidence["inputs"], original_adapter_sha256=fit),
                multilayer=dict(self.evidence["multilayer"], adapter_sha256=scale.digest(path),
                                merged_coverage={"initial_adapter_sha256": fit}),
            ))
            rows.append(dict(caps[name], adapter=prefix + local, adapter_sha256=scale.digest(path),
                             trials=5, successes=4))
        save_rows(self.manifest, rows)
        prior = self.priors()
        for task, (name, folder, local, _) in zip(self.tasks, entries, strict=True):
            path, origin = scale.initial_adapter(task, self.sources, self.source, self.profile_hash, self.root, prior)
            self.assertEqual(path, folder / local)
            self.assertEqual(origin["result_sha256"], scale.digest(folder / f"tasks/{name}.json"))
        (root / "retries/round-1/tasks/cube.json").unlink()
        with self.assertRaisesRegex(ValueError, "Missing accepted training evidence"):
            self.priors()

    def test_parent_references_are_limited_to_the_same_study_and_earlier_rounds(self):
        save_rows(self.manifest, [dict(self.row, adapter="../../study/adapters/toy.safetensors")])
        with self.assertRaisesRegex(ValueError, "Invalid retry manifest"):
            self.priors()
        self.manifest = self.manifest.parent / "retries/round-2/accepted.jsonl"
        self.manifest.parent.mkdir(parents=True)
        for prefix in ("../../other", "../../../study", "../round-2", "../round-3", "../round-0",
                       "../round-1/../round-1", "../round-1/adapters/../../other"):
            local = "adapters/toy.safetensors" if "study" in prefix else "adapters/toy-suffix/toy.safetensors"
            save_rows(self.manifest, [dict(self.row, adapter=prefix + "/" + local)])
            with self.subTest(prefix=prefix), self.assertRaisesRegex(ValueError, "Invalid earlier specialist path"):
                self.priors()

    def test_invalid_weights_never_fall_back(self):
        prior = self.priors()
        args = (self.tasks[0], self.sources, self.source, self.profile_hash, self.root, prior)
        self.full.write_bytes(b"wrong adapter")
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            scale.initial_adapter(*args)
        adapter(self.full, 3.0, rank=16)
        prior["toy"][1]["adapter_sha256"] = scale.digest(self.full)
        with self.assertRaisesRegex(ValueError, "rank-32"):
            scale.initial_adapter(*args)
        (self.source / "fit/adapters/toy.safetensors").write_bytes(b"changed original fit")
        with self.assertRaisesRegex(ValueError, "training-only initialization"):
            scale.initial_adapter(*args)

    def test_mixed_batch_restores_the_trained_bytes_and_binds_the_source(self):
        output = self.root / "out"
        options = dict(pool=self.pool, source_root=self.source, output=output, scratch=self.root / "scratch",
                       profile=self.profile, offset=0, limit=2, normal=1, recovery=1, epochs=1, batch_size=10,
                       focus=2.0, device="cpu", max_bytes=1_000_000_000, initial_manifest=self.manifest)
        updated = {}
        inputs = []

        def record(_task, index, folder, count, recovery, _stride):
            return [folder] * count, {"first_seed": scale.recording_seed(index, recovery)}

        def train(_runner, task, _normal, _fixes, initial, dest, **kwargs):
            inputs.append(initial)
            adapter(dest, 5.0 + task["diversity_index"])
            updated[task["id"]] = dest.read_bytes()
            return dict(changed_layers=300, learning_rate=scale.LEARNING_RATE, **kwargs)

        def evaluate(_runner, _swap, task, weights, initial, starts, folder, stride):
            checksum = scale.digest(weights)
            records = [dict(seed=seed, metrics={"success": True}) for seed in starts]
            scale.save_json(folder / "traces/test.json", dict(
                task=task, adapter_sha256=checksum, records=records, actions_per_observation=stride,
            ))
            return dict(successes=5, trials=5, adapter_sha256=checksum, trace="traces/test.json",
                        merged_coverage={"initial_adapter_sha256": scale.digest(initial)})

        with (patch.object(scale, "record", side_effect=record), patch.object(scale, "SO101Policy"),
              patch.object(scale, "FullAdapterSwap"), patch.object(scale, "train", side_effect=train),
              patch.object(scale, "evaluate", side_effect=evaluate)):
            result = scale.run(**options)
            self.assertEqual(result["accepted"], 2)
            self.assertEqual(scale.run(**options), result)
            self.assertEqual(inputs, [self.full, self.source / "fit/adapters/cube.safetensors"])
            receipt = json.loads((output / "tasks/new-toy.json").read_text())
            origin = receipt["initialization"]
            self.assertEqual(origin["id"], "toy")
            self.assertEqual(origin["adapter_sha256"], scale.digest(self.full))
            self.assertEqual(origin["fit_adapter_sha256"], self.sources["toy"]["adapter_sha256"])
            self.assertEqual(origin["result_sha256"], scale.digest(self.receipt))
            self.assertNotEqual(receipt["compact"]["adapter_sha256"], origin["adapter_sha256"])
            restored = self.root / "restored"
            scale.restore(output, restored)
            for row in scale.read_rows(restored / "accepted.jsonl"):
                self.assertEqual((restored / row["adapter"]).read_bytes(), updated[row["id"]])
            save_rows(self.manifest, [])
            with self.assertRaisesRegex(ValueError, "Changed inputs"):
                scale.run(**options)


if __name__ == "__main__":
    unittest.main()
