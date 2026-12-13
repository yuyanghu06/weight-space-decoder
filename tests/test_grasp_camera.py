"""Exercise the offline wrist and reach probes without MuJoCo or downloaded policies."""

from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from weight_space_decoder import grasp_camera as camera


class CameraTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.accepted = self.root / "accepted.jsonl"
        self.rows = [
            dict(group=str(f), id=f"{f}-{i:02}", split="train")
            for f in range(6) for i in range(32)
        ]
        self.write_rows(self.rows)

    def write_rows(self, rows):
        self.accepted.write_text("".join(json.dumps(row) + "\n" for row in rows))

    def test_partition_is_by_whole_training_skill_and_independent_of_file_order(self):
        groups = camera.partition(self.accepted)
        self.assertEqual(groups["diagnostic"]["0"], ["0-16", "0-23", "0-19", "0-14"])
        self.assertEqual(groups["tune"]["0"], ["0-28", "0-27", "0-01", "0-18"])
        seen = set()
        for split, count in (("fit", 24), ("tune", 4), ("diagnostic", 4)):
            for names in groups[split].values():
                self.assertEqual(len(names), count)
                self.assertTrue(seen.isdisjoint(names))
                seen.update(names)
        self.assertEqual(len(seen), 192)
        self.write_rows(reversed(self.rows))
        self.assertEqual(camera.partition(self.accepted), groups)
        for bad in ({"split": "test"}, {"split": "val"}, {"id": "0-01"}, {"task_id": "unrelated"}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.write_rows([dict(self.rows[0], **bad), *self.rows[1:]])
                camera.partition(self.accepted)

    def test_modified_saved_split_or_manifest_is_rejected_before_reading_images(self):
        checkpoint = self.root / "bad.pt"
        groups = camera.partition(self.accepted)
        fingerprint = sha256(self.accepted.read_bytes()).hexdigest()
        for expected in ("wrong", fingerprint):
            if expected == fingerprint:
                groups["tune"]["0"][0] = groups["diagnostic"]["0"][0]
            torch.save(dict(groups=groups, seed=17, manifest_sha256=expected), checkpoint)
            with self.assertRaisesRegex(ValueError, "manifest and disjoint"):
                camera.evaluate("reach", self.accepted, self.root, self.root / "report.json", checkpoint)

    def test_image_features_ignore_bottom_gripper_and_neutral_pixels(self):
        states = torch.arange(12).reshape(2, 6).float()
        images = torch.zeros(2, 256, 256, 3, dtype=torch.uint8)
        images[:, 172:, :, 0] = 255
        images[:, 10, 3, 0] = 24
        images[0, 10, 20, 1] = 25
        images[0, 12, 24, 2] = 255
        x = camera.camera_inputs(states, images)
        torch.testing.assert_close(x[:, :6], states)
        expected = torch.tensor([22., 11., 2., 2., 1., 2., 0., 0., 0., 0., 0., 0.])
        torch.testing.assert_close(x[0, 6:], expected)
        torch.testing.assert_close(x[1, 6:], torch.zeros(12))
        with self.assertRaises(ValueError):
            camera.camera_inputs(states, images[:1])
        with self.assertRaises(ValueError):
            camera.camera_inputs(states, images.float())

    @patch.object(camera, "RECORDINGS", 1)
    def test_first_view_inputs_only_and_correct_units_and_frame(self):
        path = self.root / "skill" / "000.npz"
        path.parent.mkdir()
        states = np.arange(900, dtype=np.float32).reshape(150, 6)
        wrist = np.zeros((3, 256, 256, 3), dtype=np.uint8)
        wrist[0, 24, 57, 0] = 255
        wrist[1:, :, :, 1] = 255
        demo = dict(wrist=wrist, states_rad=states, targets_rad=states / 1000,
                    object_xyz=np.array([[1., -.012, 3.]]), seed=1, success=True)
        np.savez(path, **demo)
        groups = {"family": ["skill"]}
        position = camera.observations(self.root, groups, "wrist")
        angles = camera.observations(self.root, groups, "reach")
        expected = camera.camera_inputs(states[:1], wrist[:1])
        torch.testing.assert_close(position.inputs, expected)
        torch.testing.assert_close(angles.inputs, expected)
        torch.testing.assert_close(position.targets, torch.tensor([-12.]))
        torch.testing.assert_close(angles.targets, torch.from_numpy(states[32:33, :4] / 1000))
        for bad in ({"seed": 9_000_000}, {"success": False}, {"recovery_frame": 50}):
            np.savez(path, **dict(demo, **bad))
            with self.assertRaisesRegex(ValueError, "training demonstration"):
                camera.observations(self.root, groups, "wrist")

    @patch.object(camera, "RECORDINGS", 2)
    def test_cli_trains_and_loads_both_targets_with_unseen_diagnostic_ids(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)
        groups = camera.partition(self.accepted)
        calls = []

        def observations(episodes, names, target):
            calls.append(names)
            labels = [(f, skill, str(i)) for f, ids in names.items() for skill in ids for i in range(2)]
            generator = torch.Generator().manual_seed(len(labels))
            x = torch.randn(len(labels), 18, generator=generator)
            y = x[:, :4] / 10 if target == "reach" else x[:, 6] * 20
            return camera.Samples(x, y, labels, "fingerprint")

        for target, loader, shape in (("reach", camera.load_reach, (2, 4)), ("wrist", camera.load_wrist, (2,))):
            calls.clear()
            args = [target, str(self.accepted), str(self.root)]
            checkpoint, report = self.root / f"{target}.pt", self.root / f"{target}.json"
            with patch.object(camera, "observations", side_effect=observations), redirect_stdout(StringIO()):
                camera.main(["train", *args, str(checkpoint)])
                self.assertEqual(calls, [groups["fit"], groups["tune"]])
                camera.main(["evaluate", *args, str(report), "--checkpoint", str(checkpoint)])
            self.assertEqual(calls[-1], groups["diagnostic"])
            saved = torch.load(checkpoint, weights_only=True, map_location="cpu")
            measured = json.loads(report.read_text())
            self.assertEqual(measured["overall"]["skills"], 24)
            self.assertEqual(measured["checkpoint_sha256"], sha256(checkpoint.read_bytes()).hexdigest())
            rng = torch.random.get_rng_state()
            model = loader(checkpoint)
            self.assertTrue(torch.equal(torch.random.get_rng_state(), rng))
            self.assertFalse(model.training)
            self.assertFalse(any(p.requires_grad for p in model.parameters()))
            self.assertEqual(model(torch.zeros(2, 18)).shape, shape)
            train = observations(self.root, groups["fit"], target)
            if target == "reach":
                torch.testing.assert_close(model.x_mean, train.inputs.mean(0))
                torch.testing.assert_close(model.y_scale, train.targets.std(0))
                curve = [s["normalized_mae"] for s in saved["tune"]]
                self.assertEqual(saved["best_epoch"], 1 + np.argmin(curve))
            else:
                torch.testing.assert_close(model.scale, train.inputs.std(0))
                self.assertEqual(len((self.root / "wrist-predictions.csv").read_text().splitlines()), 49)
                for item in saved["models"].values():
                    self.assertEqual(item["best_epoch"], 1 + np.argmin(item["tune_mae_mm"]))
