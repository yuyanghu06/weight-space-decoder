"""The generator needs real validation evidence tied to the exact saved weights."""

import json
import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from weight_space_decoder import vla_recovery
from weight_space_decoder import vla_validate as validate
from weight_space_decoder.general_layouts import seed_for


class ValidationTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(TemporaryDirectory()))
        (self.folder / "simulation").mkdir()
        self.path = self.folder / "hold.safetensors"
        self.path.write_bytes(b"test policy")
        self.digest = sha256(self.path.read_bytes()).hexdigest()
        self.fit = {"group": "hold", "sha256": self.digest, "converged": True,
                        "guard": [{"file": "hold-guard-15000.pt"}]}
        self.report = {"group": "hold", "sha256": self.digest, "split": "guard", "trials": [
            {"index": 230000+i, "seed": seed_for("hold", "guard", 230000+i),
                 "condition": "normal", "success": i<4, "sha256": self.digest}
            for i in range(5)
        ]}
        self.write()

    def write(self):
        self.path.with_suffix(".json").write_text(json.dumps(self.fit))
        (self.folder / "simulation" / "hold.json").write_text(json.dumps(self.report))

    def test_no_incomplete_manifest_or_mismatched_evidence(self):
        self.assertEqual(validate.accepted(self.folder, "hold"), self.digest)
        self.assertEqual(len(validate.verify(self.folder)), 15)
        self.assertFalse((self.folder / "verified.json").exists())
        self.report["trials"][3]["success"] = False
        self.write()
        self.assertIsNone(validate.accepted(self.folder, "hold"))
        self.report["trials"][3]["success"] = True
        trial = self.report["trials"][0]
        trial["seed"] = self.report["trials"][1]["seed"]
        self.write()
        self.assertIsNone(validate.accepted(self.folder, "hold"))
        trial["seed"] = seed_for("hold", "guard", trial["index"])
        self.write()
        self.path.write_bytes(b"changed")
        self.assertIsNone(validate.accepted(self.folder, "hold"))

    def test_report_cannot_relabel_training_or_reuse_joint_validation(self):
        trial = self.report["trials"][0]
        trial["seed"] = seed_for("hold", "train", trial["index"])
        self.write()
        self.assertIsNone(validate.accepted(self.folder, "hold"))
        trial.update(index=15000, seed=seed_for("hold", "guard", 15000))
        self.write()
        self.assertIsNone(validate.accepted(self.folder, "hold"))

    def test_two_passing_fits_keep_first_file_and_both_sources(self):
        target = self.folder / "selected"
        self.path.with_suffix(".jsonl").write_text("first")
        validate.assemble([self.folder], target)
        self.path.write_bytes(b"another fit")
        digest = sha256(self.path.read_bytes()).hexdigest()
        self.fit["sha256"] = self.report["sha256"] = digest
        for trial in self.report["trials"]:
            trial["sha256"] = digest
        self.write()
        validate.assemble([self.folder], target)
        self.assertEqual(validate.accepted(target, "hold"), self.digest)
        self.assertEqual(validate.accepted(self.folder, "hold"), digest)

    def test_no_simulation_credit_for_joint_validation_or_an_interruption(self):
        with patch.object(validate.vla_evaluate, "evaluate") as run:
            with self.assertRaisesRegex(ValueError, "different layouts"):
                validate.check(self.folder, "hold", start=15000)
            self.fit["converged"] = False
            self.write()
            self.assertIsNone(validate.accepted(self.folder, "hold"))
            with self.assertRaisesRegex(ValueError, "plateau"):
                validate.check(self.folder, "hold")
            run.assert_not_called()

    def test_training_disturbance_changes_the_approach_but_preserves_labels(self):
        commands = np.zeros((150, 6))
        a = vla_recovery.disturb(commands, 123, 1)
        b = vla_recovery.disturb(commands, 123, -1)
        self.assertGreater(abs(a[12, 0]), .055)
        np.testing.assert_allclose(a, -b)
        np.testing.assert_equal(a[24:], commands[24:])
        self.assertFalse(commands.any())


class IsolationTests(unittest.TestCase):
    def test_assisted_commands_stay_out_of_policy_inputs(self):
        from contextlib import nullcontext
        from types import SimpleNamespace

        import torch

        from weight_space_decoder import vla_rollin

        desired = np.full((150, 6), .45)
        observed, applied, saved = [], [], []
        channels = torch.zeros(256, 32)
        sim = SimpleNamespace(step=applied.append, metrics=lambda: {"success": True})

        def capture(scene):
            observed.append(len(applied))
            frame = np.full((128, 128, 3), len(applied), np.uint8)
            return frame, frame

        encoder = SimpleNamespace(
            text=lambda sentences: torch.ones(len(sentences), 512),
            images=lambda front, wrist: torch.zeros(len(front), 2, 64, 256),
        )
        root = Path(self.enterContext(TemporaryDirectory()))
        file = root / "model.safetensors"
        file.write_bytes(b"policy")
        model = SimpleNamespace(step=lambda vision: torch.full((len(vision), 6), .25))
        with (
            patch.object(vla_rollin, "_labels", return_value=desired[None]),
            patch.object(vla_rollin, "_setup", return_value=(encoder, channels, "fixed")),
            patch.object(vla_rollin.vla_policy, "load", return_value={"channels":channels}),
            patch.object(vla_rollin.vla_policy, "Policy", return_value=model),
            patch.object(vla_rollin, "demonstration", return_value=(sim, 1, desired, (), 300)),
            patch.object(vla_rollin, "Cameras", return_value=nullcontext(SimpleNamespace(read=capture))),
            patch.object(vla_rollin, "_save", side_effect=lambda path, data: saved.append(data)),
        ):
            vla_rollin.collect(file, "hold", 0, 1, 3, 7, root)
        self.assertEqual(observed, list(range(7)))
        self.assertEqual(len(applied), 450)
        np.testing.assert_allclose(applied[:3], .25)
        np.testing.assert_allclose(applied[3:], .45)
        np.testing.assert_allclose(saved[0]["actions"], desired[:7])
        self.assertEqual(saved[0]["images"].shape, (7, 2, 64, 32))
        self.assertNotIn("state", saved[0])

    def test_scene_selection_is_an_independent_count(self):
        from weight_space_decoder import vla_selection
        with patch.object(vla_selection, "select_scene", side_effect=[
            {"id": "one", "task": {"group": "grasp"}}, {"id": "two", "task": {"behavior": "sort"}}
        ]) as select:
            result = vla_selection.measure({"hold": "hold it", "ball": "roll a ball"})
        self.assertEqual(result["correct"], 1)
        self.assertEqual(result["total"], 2)
        self.assertEqual([c.args for c in select.call_args_list], [("hold it",), ("roll a ball",)])


class StageTests(unittest.TestCase):
    def test_collect_paired_layouts_without_duplicate_generic_indices(self):
        from weight_space_decoder import vla_stage1
        with patch.object(vla_stage1.vla_cache, "prepare_dense") as collect:
            vla_stage1.prepare("sort", Path(".runs/vla"))
        self.assertEqual(
            [(c.args[2:5], c.kwargs.get("paired", False)) for c in collect.call_args_list],
            [(("train",16,8),True), (("train",0,16),False),
             (("guard",15004,2),True), (("guard",15000,4),False)],
        )

    def test_named_color_order_is_checked_separately_from_policy_execution(self):
        from weight_space_decoder.vla_runtime import requested_order
        metrics = {"objects":[{"color":"blue"},{"color":"yellow"},{"color":"red"}]}
        self.assertEqual(requested_order("sort_three",metrics,"Move red first, then blue."),
                         ("red", "blue", "yellow"))
        self.assertEqual(requested_order("sort_three",metrics,"Match the cubes by color."), ())

    def test_later_corrections_use_better_physical_trials(self):
        from weight_space_decoder import vla_stage1
        root = Path(self.enterContext(TemporaryDirectory()))
        for name, wins, reward in (("motion",3,0.3),("balanced",0,-0.8),("expanded",0,-0.7)):
            folder = root / name / "simulation"
            folder.mkdir(parents=True)
            (folder / "ball.json").write_text(json.dumps({
                "summary":{"normal":{"successes":wins,"trials":5,"mean_reward":reward}}}))
        with (
            patch.object(vla_stage1.vla_validate, "assemble") as assemble,
            patch.object(vla_stage1, "fit_and_check", return_value=None) as fit,
            patch.object(vla_stage1.vla_corrections, "collect") as collect,
        ):
            vla_stage1.refine("ball", root)
        self.assertEqual(collect.call_args.args, (root / "motion" / "ball.safetensors","ball",160,32))
        self.assertTrue(all(call.kwargs["frame_balanced"] for call in fit.call_args_list))
        self.assertEqual(assemble.call_args.args[0][-1], root / "assisted")
