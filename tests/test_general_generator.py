"""The generator receives only text. Regression checks protect each physical start."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

from weight_space_decoder import desktop, general_climb
from weight_space_decoder import general_generator as generator
from weight_space_decoder.general_motor import DIM
from weight_space_decoder.general_policy import KIND, load
from weight_space_decoder.hybrid_decoder import LayerWeightDecoder


class _Movement:
    def __init__(self):
        self.decoder = LayerWeightDecoder(plan=32, hidden=64)

    def encode(self, text):
        return text[:, :32]


class GeneralGeneratorTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(77)
        self.movement = _Movement()
        self.writer = {
            "sensor": torch.zeros(385),
            "in_weight": torch.randn(24, 448) * 0.04,
            "in_bias": torch.zeros(24),
            "out_weight": torch.randn(generator.WIDTH, 24) * 0.06,
            "out_bias": torch.zeros(generator.WIDTH),
            **{
                k: torch.randn(generator.WIDTH, n) * 0.01
                for k, n in zip(
                    generator.LAYERS, (8, 4, DIM * 384, DIM * 516), strict=True
                )
            },
        }
        self.text = torch.randn(1, 384)

    def test_writes_all_parameters_and_reuses_predictions(self):
        kind, first = generator.generate(self.movement, self.text, self.writer)
        self.assertEqual(kind, KIND)
        self.assertEqual(first["motor"].shape, (DIM, 900))
        _, second = generator.generate(self.movement, self.text, self.writer)
        np.testing.assert_array_equal(first["motor"], second["motor"])
        modified = dict(self.writer, pickup=self.writer["pickup"] + 1)
        _, edited = generator.generate(self.movement, self.text, modified)
        self.assertFalse(
            np.array_equal(first["motor"][:, 384:], edited["motor"][:, 384:])
        )
        _, other = generator.generate(self.movement, -self.text, self.writer)
        self.assertFalse(np.array_equal(first["motor"], other["motor"]))

    def test_desktop_finishes_saving_before_receiving_the_scene(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "adapter.safetensors"

            def select(prompt, overhead):
                self.assertFalse(overhead)
                self.assertEqual(prompt, "push the ball")
                self.assertEqual(load(path)["motor"].shape, (DIM, 900))
                return {"id": "sample"}

            with (
                patch.object(generator, "load", return_value=self.writer),
                patch(
                    "weight_space_decoder.expanded_generator.load_generator",
                    return_value=self.movement,
                ),
                patch(
                    "weight_space_decoder.hybrid_text.embed_prompts",
                    return_value=self.text,
                ),
                patch(
                    "weight_space_decoder.desktop_research_scenes.select_scene",
                    side_effect=select,
                ),
            ):
                meta, scene = desktop._generate_beta("push the ball", path)
            self.assertEqual(meta["model_kind"], KIND)
            self.assertIsNone(meta["planned_steps"])
            self.assertEqual(scene["id"], "sample")

    def test_a_gain_cannot_cancel_a_regression_on_another_layout(self):
        before = {"ball": np.array([[[1, 1.1]], [[0, -0.5]]])}
        after = {"ball": np.array([[[0, -0.1]], [[1, 1.9]]])}
        losses, gain = general_climb.compare(before, after)
        self.assertGreater(gain, 0)
        self.assertEqual(losses, {"ball": 1})
        self.assertTrue(all(len(stage) == 3 for stage in general_climb.STAGES))
