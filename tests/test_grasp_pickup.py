"""Verify whole-pickup inputs, checkpoint loading and training partition wiring."""

import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from weight_space_decoder import grasp_pickup
from weight_space_decoder.grasp_camera import Reach, FRAME, JOINTS, SEED


class GraspPickupTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def recording(self, name, filename, seed, *, recovery=False):
        folder = self.root / name
        folder.mkdir(exist_ok=True)
        first_state = np.array([seed / 1000, -.55, .45, 1.15, .05, .6], dtype=np.float32)
        states = np.repeat(first_state[None], 150, axis=0)
        commands = states + np.arange(150, dtype=np.float32)[:, None] / 1000
        images = np.zeros((3, 256, 256, 3), dtype=np.uint8)
        images[0, 5:10, 7:12, 2] = 200
        extras = {"recovery_frame": np.array(50)} if recovery else {}
        path = folder / filename
        np.savez_compressed(path, success=True, seed=seed, states_rad=states,
                            targets_rad=commands, wrist=images, **extras)
        return path

    def test_samples_use_sorted_first_views_balanced_families_and_exact_fingerprints(self):
        groups = {"box": ["second", "first"], "grasp": ["other"]}
        expected_paths = []
        for marker, name in enumerate(("second", "first", "other"), start=1):
            late = self.recording(name, "001.npz", marker * 10 + 1)
            early = self.recording(name, "000.npz", marker * 10)
            expected_paths += [(name, early), (name, late)]
        with patch.object(grasp_pickup, "RECORDINGS", 2):
            x, y, weights, hashes = grasp_pickup.samples(self.root, groups)
        self.assertEqual(x.shape, (6, 18))
        self.assertEqual(y.shape, (6, 62, 6))
        torch.testing.assert_close(x[:, 0], torch.tensor([.010, .011, .020, .021, .030, .031]))
        torch.testing.assert_close(weights, torch.tensor([.75] * 4 + [1.5] * 2))
        for frames, fingerprint in hashes.items():
            expected = hashlib.sha256()
            for i, (name, path) in enumerate(expected_paths):
                with np.load(path, allow_pickle=False) as data:
                    expected.update(f"{name}/{path.name}".encode())
                    for array in (data["states_rad"][0], data["wrist"][0], data["targets_rad"][:frames]):
                        expected.update(array.tobytes())
                    torch.testing.assert_close(y[i], torch.from_numpy(data["targets_rad"][:62]))
            self.assertEqual(fingerprint, expected.hexdigest())

    def test_samples_reject_recovery_and_reused_seeds(self):
        self.recording("held", "000.npz", 17)
        self.recording("held", "001.npz", 17)
        with patch.object(grasp_pickup, "RECORDINGS", 2):
            with self.assertRaisesRegex(ValueError, "ordinary successful training demonstration"):
                grasp_pickup.samples(self.root, {"hold": ["held"]})
            self.recording("held", "001.npz", 18, recovery=True)
            with self.assertRaisesRegex(ValueError, "ordinary successful training demonstration"):
                grasp_pickup.samples(self.root, {"hold": ["held"]})

    def test_loader_restores_both_lengths_on_cpu_without_consuming_rng(self):
        path = self.root / "pickup.pt"
        features = torch.ones(3, 18)
        for frames in grasp_pickup.LENGTHS:
            with self.subTest(frames=frames):
                original = grasp_pickup.Pickup(frames)
                original.basis.copy_(torch.randn_like(original.basis))
                torch.save(dict(frames=frames, width=grasp_pickup.WIDTH, state=original.state_dict()), path)
                rng = torch.random.get_rng_state()
                model = grasp_pickup.load_pickup(path)
                self.assertTrue(torch.equal(rng, torch.random.get_rng_state()))
                self.assertEqual(model.frames, frames)
                self.assertFalse(model.training)
                self.assertTrue(all(p.device.type == "cpu" and not p.requires_grad for p in model.parameters()))
                torch.testing.assert_close(model(features), original(features), rtol=0, atol=0)
                self.assertEqual(model(features).shape, (3, frames, 6))

    def test_train_wiring_uses_only_fit_and_tune_and_records_provenance(self):
        accepted = self.root / "accepted.jsonl"
        accepted.write_text('{"id":"fixture"}\n')
        digest = hashlib.sha256(accepted.read_bytes()).hexdigest()
        groups = dict(fit={"hold": ["a"]}, tune={"hold": ["b"]}, diagnostic={"hold": ["c"]})
        reach = self.root / "reach.pt"
        torch.save(dict(groups=groups, seed=SEED, manifest_sha256=digest, joints=JOINTS,
                        frame=FRAME, state=Reach().state_dict()), reach)
        output = self.root / "checkpoints"

        def stub_fit(frames, training, tuning):
            self.assertEqual((training, tuning), ("fit sample", "tuning sample"))
            return dict(frames=frames, best_epoch=1, tune=[{}])

        with (
            patch.object(grasp_pickup, "partition", return_value=groups),
            patch.object(grasp_pickup, "samples", side_effect=("fit sample", "tuning sample")) as samples,
            patch.object(grasp_pickup, "fit", side_effect=stub_fit),
            patch("builtins.print"),
        ):
            grasp_pickup.train(accepted, self.root, reach, output)
            self.assertEqual([call.args[1] for call in samples.call_args_list], [groups["fit"], groups["tune"]])
        for frames in grasp_pickup.LENGTHS:
            saved = torch.load(grasp_pickup.checkpoint(output, frames), weights_only=True)
            self.assertEqual(saved["accepted_sha256"], digest)
            self.assertEqual(saved["reach_sha256"], hashlib.sha256(reach.read_bytes()).hexdigest())
            self.assertEqual(saved["groups"], groups)
        with self.assertRaises(FileExistsError):
            grasp_pickup.train(accepted, self.root, reach, output)

    def test_endpoint_summary_compares_only_curves_reaching_each_endpoint(self):
        def endpoint(both, raised):
            return dict(both_now=both, both_ever=True, raised_3cm_now=raised,
                        raised_3cm_ever=raised, clipped=0, height_mm=31. if raised else 12.,
                        mae_rad=.002)

        records = [
            {"outcomes": {"curve50": {"50": endpoint(True, False)},
                          "curve62": {"50": endpoint(True, False), "62": endpoint(True, True)}}},
            {"outcomes": {"curve50": {"50": endpoint(False, False)},
                          "curve62": {"50": endpoint(True, True), "62": endpoint(False, False)}}},
        ]
        result = grasp_pickup.summarize(records)
        self.assertEqual(result["50"]["curve50"]["both_now"], 1)
        self.assertEqual(result["50"]["curve62"]["both_now"], 2)
        self.assertNotIn("curve50", result["62"])
        self.assertEqual(result["62"]["curve62"]["raised_3cm_now"], 1)
        self.assertEqual(result["62"]["curve62"]["median_height_mm"], 21.5)


if __name__ == "__main__":
    unittest.main()
