import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from weight_space_decoder.adapters import AdapterSchema, LayerSpec
from weight_space_decoder.calibration import (apply_gain, calibrate_output, calibrated_error, fit_gain,
                                              fit_prior, mix_prior, products, statistics)
from weight_space_decoder.catalog import prepare
from weight_space_decoder.layer_generator import EmpiricalPlanDiffusion, Generator
from weight_space_decoder.study import generate, fixed_noise
from weight_space_decoder.text import TextConfig


class CalibrationTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(88)
        self.schema = AdapterSchema("test", "one", (LayerSpec("example", 8, 7, 2),))
        self.targets = [torch.randn(5, 2, 15)]

    def test_dense_scores_and_layer_gain(self):
        prediction = [self.targets[0] * 2]
        stats = statistics(prediction, self.targets, self.schema)
        self.assertAlmostEqual(stats[..., 0].mean().item(), 9.)
        gain = fit_gain(stats, "layer")
        self.assertAlmostEqual(gain.item(), .25)
        direct = apply_gain(prediction, self.schema, gain, "layer")
        torch.testing.assert_close(direct, self.targets)
        for mode in ["global", "layer", "norm"]:
            g = fit_gain(stats, mode)
            corrected = apply_gain(prediction, self.schema, g, mode)
            observed = statistics(corrected, self.targets, self.schema)[:, 0, 0]
            torch.testing.assert_close(calibrated_error(stats, mode, g), observed, atol=1e-6, rtol=1e-6)
        mean = statistics([prediction[0][:1]], self.targets, self.schema)
        self.assertEqual(mean.shape, (5, 1, 4))

    def test_known_skip_and_rank_limited_sum(self):
        layer = self.schema.layers[0]
        x = self.targets[0]
        x[:, 1] = 0
        prior = torch.randn(1, 2, 15)
        prior[:, 1] = 0
        target = torch.cat((x[:, :1] * 2, prior.expand_as(x)[:, :1] * .5), dim=1)
        gains = fit_prior([x], [prior], [target], self.schema)
        torch.testing.assert_close(gains, torch.tensor([[4., .25]]))
        result = mix_prior([x], self.schema, [prior], gains)
        torch.testing.assert_close(products(result[0], layer), products(target, layer), rtol=1e-5, atol=1e-5)
        saved = {"calibration": {"mode": "layer", "train_text": torch.eye(2)[:1], "gain": torch.tensor([.25])}}
        torch.testing.assert_close(calibrate_output([x], torch.tensor([1., 0]), saved, self.schema), [x])
        torch.testing.assert_close(calibrate_output([x], torch.tensor([0., 1]), saved, self.schema), [x * .5])

    def test_matching_uses_a_known_embedding_before_diffusion(self):
        from safetensors.torch import load_file
        net = Generator(3, 2, 1)
        basis = [torch.randn(2, 30)]
        saved = {"known": {"embeddings": torch.eye(3)[:2], "descriptions": ["one", "two"]}, "train": ["a", "b"]}
        loaded = net, basis, self.schema, TextConfig(), saved
        with TemporaryDirectory() as folder, patch("weight_space_decoder.study.load", return_value=loaded), \
                patch("weight_space_decoder.study.embed", return_value=torch.tensor([[.2, .9, .1]])):
            generate(None, [{"id": "request"}], Path(folder), match_known=True)
            actual = load_file(Path(folder) / "request.safetensors")
            expected = net(torch.eye(3)[1:2], fixed_noise(net, 1, 17))[:, 0] @ basis[0]
            torch.testing.assert_close(actual["example.lora_A.weight"], expected.view(2, 15)[:, :8])

            generate(None, [{"id": "small"}], Path(folder), match_known=True, fp16=True)
            compact = load_file(Path(folder) / "small.safetensors")
            self.assertEqual(set(compact), set(actual))
            for name in compact:
                torch.testing.assert_close(compact[name], actual[name].half(), rtol=0, atol=0)

    def test_empirical_prior_and_gradients(self):
        planner = EmpiricalPlanDiffusion(4, 3)
        planner.plans.copy_(torch.eye(3))
        features = torch.randn(3, 4)
        objective = planner.objective(planner.plans, features)
        objective.backward()
        self.assertTrue(torch.isfinite(objective))
        self.assertGreater(planner.out[-1].weight.grad.norm().item(), 0.)
        samples = planner.sample(features, torch.randn(3, 3))
        self.assertTrue((samples >= 0).all())
        torch.testing.assert_close(samples.sum(dim=1), torch.ones(3))

    def test_catalog_keeps_original_membership(self):
        with TemporaryDirectory() as folder:
            primary, extra, sim, out = [Path(folder) / s for s in ("p", "e", "s", "o")]
            for root, split, name in [(primary, "train", "a"), (primary, "test", "b"),
                                      (extra, "test", "c"), (sim, "train", "d")]:
                root.mkdir(exist_ok=True)
                row = dict(id=name, task_id=name, adapter=name, capability_description=name, split=split,
                           group="simulation" if root == sim else "public")
                (root / name).write_text(name)
                (root / ("test.jsonl" if split == "test" else "manifest.jsonl")).write_text(json.dumps(row))
            (primary / "schema.json").write_text("{}")
            prepare(primary, extra, sim, out)
            records = [json.loads(r) for r in (out / "manifest.jsonl").read_text().splitlines()]
            self.assertEqual([r["original_split"] for r in records], ["train", "test", "test", "train"])
            self.assertTrue(all(r["split"] == "train" for r in records))
            self.assertEqual(json.loads((extra / "test.jsonl").read_text())["split"], "test")
