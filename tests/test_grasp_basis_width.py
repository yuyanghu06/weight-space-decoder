"""Check widened grasp bases, reconstruction, and checkpoint restoration on CPU."""

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from weight_space_decoder import multilayer_convergence as convergence
from weight_space_decoder import multilayer_generator as generator
from weight_space_decoder.adapters import AdapterSchema, LayerSpec, save_adapter
from weight_space_decoder.grasp_decode import GraspDecoder
from weight_space_decoder.multilayer_pretrain import warmup


class GraspBasisWidthTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)
        self.arguments = dict(
            accepted=Path("accepted"), source=Path("source"), output=Path("output"),
            profile=Path("profile"), device="cpu", scratch=Path("scratch"),
        )

    def test_cli_driver_keeps_defaults_and_pairs_wide_basis_with_wide_decoder(self):
        with patch.object(convergence, "Validation"), patch.object(convergence, "train") as train:
            for requested, explicit, effective in ((32, None, None), (64, None, 64), (96, 128, 128)):
                with self.subTest(requested=requested, explicit=explicit):
                    report = convergence.run(
                        "supervised", **self.arguments, basis_width=requested, decoder_width=explicit,
                    )
                    self.assertEqual(train.call_args.kwargs["width"], requested)
                    self.assertEqual(train.call_args.kwargs["decoder_width"], effective)
                    self.assertEqual(report["basis_width_requested"], requested)

        with self.assertRaisesRegex(ValueError, "at least as wide"):
            convergence.run("supervised", **self.arguments, basis_width=96, decoder_width=64)
        with self.assertRaisesRegex(ValueError, "during supervised"):
            convergence.run("reinforced", **self.arguments, basis_width=64)
        with self.assertRaisesRegex(ValueError, "32, 64 or 96"):
            convergence.run("supervised", **self.arguments, basis_width=48)

    def test_monitor_records_actual_rank_when_lower_than_requested(self):
        monitor = convergence.Monitor("supervised", Path("output/supervised.pt"), None)
        monitor.summary["basis_width_requested"] = 96
        schema = AdapterSchema("fixture", "rev", (LayerSpec("weights", 2, 2, 1),))
        monitor.setup(Path("output"), schema, "cpu", {
            "network_config": {"output_width": 55, "decoder_width": 96},
        })
        self.assertEqual(monitor.summary["basis_width_requested"], 96)
        self.assertEqual(monitor.summary["basis_width"], 55)
        self.assertEqual(monitor.summary["decoder_width"], 96)

    def test_wide_bases_fit_warmup_loss_and_restore(self):
        schema = AdapterSchema("fixture", "rev", (
            LayerSpec("layer", 4, 64, 2), LayerSpec(generator.HEAD, 4, 3, 2),
        ))
        rng = torch.Generator().manual_seed(7)

        def draw(shape):
            return torch.randn(shape, generator=rng)

        with TemporaryDirectory() as directory:
            root = Path(directory)
            original_a, head_a = (draw(spec.a_shape) for spec in schema.layers)
            paths = []
            for i in range(100):
                path = root / f"teacher-{i:03d}.safetensors"
                save_adapter(path, {
                    "layer": (original_a, draw(schema.layers[0].b_shape)),
                    generator.HEAD: (head_a, draw(schema.layers[1].b_shape)),
                }, schema=schema)
                paths.append(path)
            text, hints = draw((len(paths), 5)), draw((len(paths), 5))
            prior_loss = None
            for width in (64, 96):
                with self.subTest(width=width), redirect_stdout(StringIO()):
                    output = root / f"width-{width}"
                    labels, _, _, objective = generator.make_space(
                        paths, schema, output, width, return_loss=True, per_layer=True,
                    )
                    self.assertEqual(labels.shape, (len(paths), width))
                    self.assertEqual(objective.coordinates.shape, (len(paths), 2, width))
                    projected_loss = objective(objective.coordinates).item()
                    if prior_loss is not None:
                        self.assertLess(projected_loss, prior_loss)
                    prior_loss = projected_loss
                    config = dict(size="billion", text_width=5, output_width=width, layers=2, seed=17,
                                  hidden=16, expansion=32, depth=2, condition_width=8, decoder_width=width)
                    model = generator.build_network(config)
                    warmup(
                        model, labels, objective.coordinates, text, hints, encoder_steps=1, warm=2,
                        teacher_grams=objective.teacher_grams, action_index=objective.head_index,
                    )
                    scores = model.decode_plan(model(text))
                    loss = objective(scores)
                    loss.backward()
                    self.assertTrue(loss.isfinite())
                    self.assertGreater(model.score_weight.grad.abs().sum().item(), 0)
                    restored = generator.network_from_checkpoint(
                        {"state": model.state_dict(), "network_config": config}, "cpu",
                    )
                    recovered = restored.decode_plan(restored(text))
                    torch.testing.assert_close(recovered, scores)
                    shards = [output / "space" / f"{i:04d}.safetensors" for i in range(2)]
                    decoder = GraspDecoder(schema, shards)
                    self.assertEqual(decoder.width, width)
                    for name, factors in generator.decode(scores[0], schema, shards).items():
                        for actual, expected in zip(decoder(recovered[0])[name], factors, strict=True):
                            torch.testing.assert_close(actual, expected)


if __name__ == "__main__":
    unittest.main()
