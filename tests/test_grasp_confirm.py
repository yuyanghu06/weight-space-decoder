import json
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import weakref

import torch

from weight_space_decoder import grasp_confirm as confirm, multilayer_validation as validation
from weight_space_decoder.adapters import AdapterSchema, LayerSpec
from weight_space_decoder.policy import Profile
from weight_space_decoder.smolvla import BASE_MODEL, BASE_REVISION


class FakeModel(torch.nn.Module):
    def __init__(self, value):
        super().__init__()
        self.value = value

    def forward(self, prompts):
        return torch.full((len(prompts),), self.value)

    def decode_plan(self, plan):
        return plan


class ConfirmationTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.source = self.root / "sources"
        self.source.mkdir()
        self.output = self.root / "report"
        folder = self.root / "generator"
        folder.mkdir()
        self.paths = [folder / "parent.pt", folder / "branch.pt"]
        self.profile = self.root / "profile.json"
        Profile(("wrist",), "radians", [0] * 6, [1] * 6, [0] * 6, [1] * 6).save(self.profile)
        rows = [
            dict(id=f"{split}-{family}", split=split, group=f"family-{family}",
                 command=f"Move the object {family}.", capability_description=f"Plain prompt {family}.")
            for split in ("train", "val", "test") for family in range(6)
        ]
        for filename in ("tasks.jsonl", "capabilities.jsonl"):
            (self.source / filename).write_text("".join(json.dumps(row) + "\n" for row in rows))
        torch.save({"keys": [(row["id"], row["capability_description"]) for row in rows],
                    "vectors": torch.ones(len(rows), 4)}, self.source / "capabilities.pt")
        (self.source / "text.pt").write_bytes(b"fixed hints")
        schema = AdapterSchema(BASE_MODEL, BASE_REVISION, tuple(
            LayerSpec(f"block{i}.projection", 32, 32, 32) for i in range(305)
        ))
        space = folder / "space"
        space.mkdir()
        basis_hashes = []
        for i in range(305):
            path = space / f"{i:04d}.safetensors"
            path.write_text(str(i))
            basis_hashes.append(confirm.digest(path))
        hashes = {key: confirm.digest(self.source / filename) for key, filename in
                  (("tasks", "tasks.jsonl"), ("capabilities", "capabilities.jsonl"),
                   ("vectors", "capabilities.pt"), ("hints", "text.pt"))}
        self.meta = dict(schema=schema.to_dict(), size="billion", output_width=96,
                         network_config=dict(output_width=96, layers=305),
                         hashes={**hashes, "accepted": "same-manifest"},
                         train_ids=["train-0"], teacher_sha256={"train-0": "same-specialist"},
                         space_sha256=basis_hashes)
        for i, link in enumerate(self.paths):
            backing = self.root / f"weights-{i}.pt"
            torch.save(dict(self.meta, marker=i), backing)
            link.symlink_to(backing)

    def call(self, **options):
        return confirm.run(self.source, self.output, checkpoint=self.paths,
                           profile=self.profile, scratch=self.root / "scratch", **options)

    def test_confirmation_excludes_training_validation_seeds(self):
        self.assertEqual(confirm.SEED_BASE, 85_000_000)
        with self.assertRaisesRegex(ValueError, "fresh confirmation"):
            self.call(seed_base=17_000_000)
        self.assertFalse(self.output.exists())

    def test_paired_validation_only_batches_and_incremental_evidence(self):
        calls, models = [], []
        evaluator = torch.nn.Module()
        swap = unittest.mock.Mock()

        def open_model(saved, device):
            self.assertEqual(device, "cpu")
            self.assertTrue(all(item() is None for item in models))
            summary = json.loads((self.output / "summary.json").read_text())
            self.assertFalse(summary["complete"])
            self.assertEqual(len(summary["results"]), saved["marker"])
            model = FakeModel(saved["marker"])
            models.append(weakref.ref(model))
            return model

        def play(runner, task, scenes, *, frames):
            self.assertEqual(task["split"], "val")
            seeds = [scene for scene in scenes]
            self.assertEqual(len(seeds), 5)
            self.assertEqual(frames, 150)
            label = len(models) - 1
            calls.append((task["id"], seeds, label))
            return [dict(seed=seed, clipped_joint_values=0, states_rad=[None] * frames,
                         targets_rad=[None] * frames, object_xyz=[None] * frames,
                         metrics=dict(frames=frames, success=bool(label), start_xyz_m=[seed, 0, 0],
                                      goal_xy_m=[0, 0])) for seed in seeds]

        def save_adapter(path, factors, *, schema):
            path.write_text(str(factors.item()))

        with (patch.object(confirm, "network_from_checkpoint", side_effect=open_model),
              patch.object(validation, "SO101Policy", return_value=unittest.mock.Mock(policy=evaluator)) as policy,
              patch.object(validation, "FullAdapterSwap", return_value=swap),
              patch.object(validation, "decode", side_effect=lambda score, *_: score),
              patch.object(validation, "save_adapter", side_effect=save_adapter),
              patch.object(validation, "SyntheticScene", side_effect=lambda task, seed: nullcontext(seed)),
              patch.object(validation, "play", side_effect=play),
              patch.object(validation, "reward", side_effect=lambda task, metrics: float(metrics["success"]))):
            result = self.call(seed_base=86_000_000)
        policy.assert_called_once()
        self.assertEqual(swap.load.call_count, 12)
        self.assertTrue(all(item() is None for item in models))
        self.assertTrue(result["complete"])
        self.assertEqual([(name, data["successes"], data["trials"]) for name, data in result["results"].items()],
                         [("parent.pt", 0, 60), ("branch.pt", 60, 60)])
        self.assertEqual([row[:2] for row in calls[:12]], [row[:2] for row in calls[12:]])
        self.assertEqual(result["seed_base"], 86_000_000)
        self.assertEqual(calls[0], ("val-0", list(range(86_000_600, 86_000_605)), 0))
        self.assertEqual(calls[-1], ("val-5", list(range(86_001_105, 86_001_110)), 1))
        self.assertEqual(result, json.loads((self.output / "summary.json").read_text()))
        self.assertEqual(result["checkpoints"]["parent.pt"]["resolved_file"], str(self.paths[0].resolve()))

    def test_rejects_wrong_sources_or_basis_before_loading_policy(self):
        with patch.object(confirm, "Validation") as validator:
            torch.save(dict(self.meta, hashes={**self.meta["hashes"], "tasks": "wrong"}),
                       self.paths[1].resolve())
            with self.assertRaisesRegex(ValueError, "does not match source"):
                self.call()
            torch.save(self.meta, self.paths[1].resolve())
            (self.paths[0].parent / "space" / "0000.safetensors").write_text("changed")
            with self.assertRaisesRegex(ValueError, "Shared basis files"):
                self.call()
        validator.assert_not_called()
        self.assertFalse(self.output.exists())

    def test_original_validator_keeps_default_seed_and_batch_sizes(self):
        validator = validation.Validation(
            self.source / "tasks.jsonl", self.source / "capabilities.jsonl", self.source / "capabilities.pt",
            self.profile, "cpu", self.root / "scratch",
        )
        self.assertEqual((validator.first_seed_base, validator.starts, validator.starts_per_batch),
                         (17_000_000, 3, 3))
        self.assertEqual(validator.observation_options, {})


if __name__ == "__main__":
    unittest.main()
