"""Check text ordering and training-only movement targets on CPU."""

from pathlib import Path
import unittest
from unittest.mock import patch

import torch
from torch.nn.functional import pad

from weight_space_decoder.generated_movement import flat_size, unpack
from weight_space_decoder.hybrid_inputs import _feedback, _project, _prompts, _statistics, inputs


class HybridInputTests(unittest.TestCase):
    def test_only_description_vectors_enter_the_variations_in_fit_order(self):
        data = dict(ids=["b", "a"], texts=["lift", "carry"], tasks=[
            dict(id="b", capability_description="lift", command="ignored"),
            dict(id="a", capability_description="carry", command="ignored"),
        ])
        extra = [[f"{key}{i}" for i in range(8)] for key in data["ids"]]
        catalog = {"a": "a scene", "b": "b scene"}
        phrases = data["texts"] + extra[0] + extra[1] + list(catalog.values())
        cache = {s: torch.full((384,), float(i)) for i, s in enumerate(phrases)}
        _prompts(data, cache, catalog, extra)
        self.assertEqual(data["variations"].shape, (2, 10, 384))
        for i, key in enumerate(data["ids"]):
            expected = [data["texts"][i], *extra[i], catalog[key]]
            torch.testing.assert_close(data["variations"][i], torch.stack([cache[s] for s in expected]))
        _prompts(data, cache, catalog)
        self.assertEqual(data["variations"].shape, (2, 2, 384))
        torch.testing.assert_close(data["embedding"], data["variations"][:, 0])
        data["texts"].reverse()
        with self.assertRaisesRegex(ValueError, "task order"):
            _prompts(data, cache, catalog)

    def test_feedback_repeats_each_prompt_for_its_own_six_camera_views(self):
        rng = torch.Generator().manual_seed(17)
        data = dict(x=torch.randn(4, 6, 3, generator=rng), y=torch.randn(4, 6, generator=rng))
        codes = torch.randn(4, 5, generator=rng)
        matrix = torch.randn(4, 6, generator=rng)
        with patch("weight_space_decoder.hybrid_inputs.solve", return_value=matrix) as solve:
            targets = _feedback(data, codes)
        x, z, y, modulation, penalty = solve.call_args.args
        self.assertEqual((modulation, penalty), (.1, 100.))
        torch.testing.assert_close(x.reshape_as(data["x"]), data["x"])
        torch.testing.assert_close(y.reshape_as(data["y"]), data["y"])
        torch.testing.assert_close(z, codes.repeat_interleave(6, dim=0))
        torch.testing.assert_close(targets, pad(codes, (0, 1), value=1.) @ matrix.T)

    def test_projection_matches_centered_svd_and_keeps_dominant_mode(self):
        x = torch.randn(15, 45, generator=torch.Generator().manual_seed(3), dtype=torch.double)
        x[:, 0] *= 8
        scores = _project(x + 27., 8)
        u, s, _ = torch.linalg.svd(x - x.mean(0), full_matrices=False)
        reference = u[:, :8] * s[:8]
        reference /= reference.square().sum(1).mean().sqrt()
        torch.testing.assert_close(scores @ scores.T, (reference @ reference.T).float())
        self.assertTrue((scores.gather(0, scores.abs().argmax(0, keepdim=True)) > 0).all())
        variance = scores.var(0, correction=0)
        self.assertAlmostEqual(variance.sum().item(), 1., places=6)
        self.assertGreater(variance[0].item(), variance[1].item())
        torch.testing.assert_close(scores, _project(x, 8))

    def test_shared_buffer_scales_and_minimum_units(self):
        weights = torch.zeros(3, flat_size(True))
        tensors = unpack(weights)
        for name in ("transfer.scale", "pickup.x_scale", "pickup.y_scale"):
            tensors[name].fill_(2.)
        tensors["feedback.bias"][:, 0] = torch.tensor([1., 2., 3.])
        mean, units = _statistics(weights)
        self.assertTrue((units >= 1e-4).all())
        self.assertEqual(mean[-1].item(), 2.)
        self.assertEqual(units[-1].item(), 1.)
        group = unpack(units[None])
        for key, value in (("pickup.x_mean", .04), ("transfer.center", .04),
                           ("pickup.y_scale", .02), ("pickup.basis", .006)):
            torch.testing.assert_close(group[key], torch.full_like(group[key], value))

    @unittest.skipUnless(Path(".runs/hybrid/text.pt").is_file(), "Requires prepared hybrid inputs")
    def test_complete_training_table_without_tuning_targets(self):
        train, tune = inputs()
        self.assertEqual(train["variations"].shape, (144, 10, 384))
        self.assertEqual(tune["variations"].shape, (24, 2, 384))
        self.assertFalse(set(tune) & {"weights", "plan", "mean", "units"})
        self.assertEqual(train["weights"].shape, (144, 25576))
        self.assertEqual(train["plan"].shape, (144, 32))
        for block in train["plan"].split((8, 8, 12, 4), dim=1):
            self.assertLess(block.mean(0).abs().max().item(), 1e-6)
            self.assertAlmostEqual(block.var(0, correction=0).sum().item(), 1., places=5)
