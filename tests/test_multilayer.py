"""Exercise multilayer training gates and held-out selection without loading SmolVLA."""

from collections import Counter
from contextlib import nullcontext, redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from weight_space_decoder import (
    multilayer, multilayer_evaluate, multilayer_generator, multilayer_retry, multilayer_study,
)
from weight_space_decoder.adapters import AdapterSchema, LayerSpec, save_adapter
from weight_space_decoder.policy import Profile


class MultilayerTests(unittest.TestCase):
    def test_keep_weak_skills_for_more_training_unless_overfit_repeats(self):
        errors = {
            "initial_mse_rad2": .2, "final_mse_rad2": .1,
            "initial_validation_mse_rad2": .2, "final_validation_mse_rad2": .3,
        }
        self.assertEqual(multilayer_retry.decision(errors, 1, 0), ("pending", 1))
        self.assertEqual(multilayer_retry.decision(errors, 3, 1), ("retired", 2))
        self.assertEqual(multilayer_retry.decision(errors, 4, 1), ("accepted", 0))
        errors["final_validation_mse_rad2"] = .15
        self.assertEqual(multilayer_retry.decision(errors, 0, 1), ("pending", 0))

    def test_coverage_needs_effective_changes_in_all_44_blocks(self):
        changes = {
            f"{name}.{i}.matrix": 1.0
            for name, count in multilayer.BLOCKS.values()
            for i in range(count)
        }
        self.assertEqual(len(changes), 44)
        changes.update(dict.fromkeys(multilayer.DISCONNECTED, 0.0))
        changes.update({f"otherwise_changed_{i}": 1.0 for i in range(305 - len(changes))})
        report = multilayer.coverage(changes)
        self.assertEqual(report["changed_blocks"], {"vision": 12, "language": 16, "expert": 16})
        self.assertEqual(report["changed_layers"], 300)
        self.assertEqual(set(report["unchanged_layers"]), multilayer.DISCONNECTED)

        # Keep the total and unchanged counts intact, but remove the only
        # effective update from one active vision block.
        vision, _ = multilayer.BLOCKS["vision"]
        changes["replacement_outside_vision"] = changes.pop(f"{vision}.1.matrix")
        with self.assertRaisesRegex(RuntimeError, "Incomplete updates to SmolVLA vision"):
            multilayer.coverage(changes)

    def test_admission_keeps_four_of_five_and_records_failed_specialists(self):
        with TemporaryDirectory() as temp:
            output = Path(temp)
            (output / "tasks").mkdir()
            capabilities = {
                name: {"id": name, "group": "grasp", "split": "train", "capability_description": name}
                for name in ("failed", "accepted")
            }
            completed = {}
            for name, successes in (("failed", 3), ("accepted", 4)):
                row = {
                    "id": name,
                    "adapter": f"adapters/{name}.safetensors",
                    "multilayer": {
                        "adapter_sha256": "fixture-adapter", "successes": successes, "trials": 5,
                        "trace": f"traces/{name}.json", "trace_sha256": "fixture-trace",
                    },
                }
                multilayer_study.save_json(output / "tasks" / f"{name}.json", row)
                completed[name] = row
            selected = list(enumerate(capabilities.values()))
            result = multilayer_study.publish(output, {}, selected, completed, capabilities)
            accepted = multilayer_study.read_rows(output / "accepted.jsonl")
            self.assertEqual(result, json.loads((output / "summary.json").read_text()))
            self.assertEqual(result["completed"], 2)
            self.assertEqual(result["accepted"], 1)
            self.assertEqual([r["successes"] for r in result["results"]], [3, 4])
            self.assertEqual([(r["id"], r["successes"], r["trials"]) for r in accepted], [("accepted", 4, 5)])

    def test_generator_rejects_failed_or_held_out_admission(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "accepted.jsonl"
            first = {"id": "a", "split": "train", "capability_description": "Move it."}
            second = {"id": "b", "split": "train", "capability_description": "Hold it."}
            path.write_text(json.dumps(dict(first, successes=3, trials=5)) + "\n"
                            + json.dumps(dict(second, successes=4, trials=5)) + "\n")
            with self.assertRaisesRegex(ValueError, "80% rollout gate"):
                multilayer_generator.read_accepted(path, [first, second])

            held_out = dict(first, split="val")
            path.write_text(json.dumps(dict(held_out, successes=5, trials=5)) + "\n"
                            + json.dumps(dict(second, successes=4, trials=5)) + "\n")
            with self.assertRaisesRegex(ValueError, "not a matching training task"):
                multilayer_generator.read_accepted(path, [held_out, second])

    def test_selection_uses_validation_and_final_controls_share_test_seeds(self):
        evaluator = multilayer_evaluate
        legacy = AdapterSchema("fixture", "revision", (LayerSpec("weight", 32, 32, 16),))
        broad = AdapterSchema(
            "fixture", "revision", (LayerSpec("weight", 32, 32, 32), LayerSpec("extra", 32, 32, 32))
        )

        def fake_rollout(_runner, adapter, task, scenes, seeds):
            self.assertTrue(all(scene[0] == task and scene[1] == seed for scene, seed in zip(scenes, seeds, strict=True)))
            completed = adapter.parent.name in {"correct", "original_v3"}
            return [
                {
                    "seed": seed, "metrics": {"frames": 150, "success": completed},
                    "states_rad": [[0] * 6] * 150, "targets_rad": [[0] * 6] * 150,
                    "object_xyz": [[0] * 3] * 150, "clipped_joint_values": 0,
                }
                for seed in seeds
            ]

        with TemporaryDirectory() as temp:
            root = Path(temp)
            rows = [
                {"id": f"{split}-{i}", "split": split, "group": f"group-{i}", "command": f"Move {i}."}
                for split in ("train", "val", "test") for i in range(6)
            ]
            tasks = root / "tasks.jsonl"
            tasks.write_text("".join(json.dumps(row) + "\n" for row in rows))
            profile = root / "profile.json"
            Profile(("wrist",), "radians", [0] * 6, [1] * 6, [0] * 6, [1] * 6).save(profile)
            adapters = root / "adapters"

            def save_fixture(folder, task_id, schema, value):
                folder.mkdir(parents=True, exist_ok=True)
                factors = {
                    layer.name: (torch.ones(layer.a_shape), torch.full(layer.b_shape, float(value)))
                    for layer in schema.layers
                }
                path = folder / f"{task_id}.safetensors"
                save_adapter(path, factors, schema=schema)
                return path

            def save_export(folder, split, checksum="a" * 64):
                manifest = folder / f"export-{split}.jsonl"
                entries = []
                for method in ("correct", "mean", "wrong_description"):
                    for index in range(6):
                        task_id = f"{split}-{index}"
                        description = f"{split}-{(index + 3) % 6}" if method == "wrong_description" else task_id
                        if method == "wrong_description":
                            path = folder / method / f"{task_id}.safetensors"
                            path.parent.mkdir(exist_ok=True)
                            path.write_bytes((folder / "correct" / f"{description}.safetensors").read_bytes())
                        else:
                            path = save_fixture(folder / method, task_id, broad, index + 1 if method == "correct" else 0)
                        entries.append({
                            "id": task_id, "split": split, "method": method,
                            "description_id": description if method != "mean" else None,
                            "checkpoint_sha256": checksum, "adapter_sha256": evaluator.digest(path),
                            "adapter": path.relative_to(folder).as_posix(),
                        })
                manifest.write_text("".join(json.dumps(row) + "\n" for row in entries))
                return manifest, entries

            save_export(adapters / "z-first", "val")
            save_export(adapters / "a-second", "val")
            args = (tasks, adapters, root / "output", ["z-first", "a-second"], "cpu", profile)
            with (
                patch.object(evaluator, "smolvla_schema", return_value=legacy),
                patch.object(evaluator, "SyntheticScene", side_effect=lambda task, seed: nullcontext((task, seed))),
                patch.object(evaluator.Rollouts, "run", autospec=True, side_effect=fake_rollout) as rollout,
                redirect_stdout(StringIO()),
            ):
                validation = evaluator.evaluate(*args, validation_only=True)
                self.assertEqual(validation["selected_candidate"], "z-first")
                self.assertEqual(rollout.call_count, 12)
                self.assertIsNone(validation["test"])
                # Test adapters exist only for the validation winner.
                manifest, entries = save_export(adapters / "z-first", "test")
                for row in rows[12:]:
                    save_fixture(adapters / "original_v3", row["id"], legacy, 1)
                final = evaluator.evaluate(*args)
                self.assertEqual(evaluator.evaluate(*args), final)
                paired = (*args[:2], root / "paired", *args[3:])
                evaluator.evaluate(*paired, validation_only=True)
                checkpoint = root / "rl.pt"
                torch.save({"rl_provenance": {"parent_sha256": "b" * 64}, "rl_step": 3}, checkpoint)
                with self.assertRaisesRegex(ValueError, "supervised validation winner"):
                    evaluator.evaluate(*paired, reinforced=checkpoint)
                torch.save({"rl_provenance": {"parent_sha256": "a" * 64}, "rl_step": 3}, checkpoint)
                for split in ("val", "test"):
                    save_export(adapters / "rl", split, evaluator.digest(checkpoint))
                comparison = evaluator.evaluate(*paired, reinforced=checkpoint)
                self.assertEqual(comparison["reinforced"]["validation"]["methods"]["reinforced"]["trials"], 18)
                self.assertEqual(comparison["test"]["methods"]["reinforced"]["trials"], 30)
                self.assertEqual(comparison["selected_candidate"], "z-first")
                pairs = Counter((r["id"], r["seed"]) for r in comparison["test"]["trials"])
                self.assertEqual(set(pairs.values()), {5})
                self.assertEqual(evaluator.evaluate(*paired, reinforced=checkpoint), comparison)
                original_manifest = manifest.read_bytes()
                wrong = next(entry for entry in entries if entry["method"] == "wrong_description")
                wrong["description_id"] = wrong["id"]
                manifest.write_text("".join(json.dumps(row) + "\n" for row in entries))
                with self.assertRaisesRegex(ValueError, "Unexpected test task or description"):
                    evaluator.evaluate(*args)
                verified_entries = [json.loads(row) for row in original_manifest.splitlines()]
                manifest.write_text("".join(
                    json.dumps(dict(entry, checkpoint_sha256="b" * 64)) + "\n"
                    for entry in verified_entries
                ))
                with self.assertRaisesRegex(ValueError, "different checkpoints"):
                    evaluator.evaluate(*args)
                manifest.write_bytes(original_manifest)
                correct = adapters / "z-first" / "correct"
                (correct / "test-0.safetensors").write_bytes((correct / "test-1.safetensors").read_bytes())
                with self.assertRaisesRegex(ValueError, "Export adapter checksum disagrees"):
                    evaluator.evaluate(*args)
            self.assertEqual(final["validation"], validation["validation"])
            self.assertEqual(final["selected_candidate"], "z-first")
            self.assertEqual(rollout.call_count, 36 + 12 + 6 + 30)
            self.assertEqual(
                {name: data["successes"] for name, data in final["test"]["methods"].items()},
                {"correct": 30, "mean": 0, "wrong_description": 0, "original_v3": 30},
            )
            test_pairs = Counter((record["id"], record["seed"]) for record in final["test"]["trials"])
            validation_seeds = {record["seed"] for record in final["validation"]["trials"]}
            self.assertEqual(len(test_pairs), 30)
            self.assertEqual(set(test_pairs.values()), {4})
            self.assertTrue(validation_seeds.isdisjoint({seed for _, seed in test_pairs}))


if __name__ == "__main__":
    unittest.main()
