"""Verify that widening the decoder exposes the full coefficient rank."""

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import unittest
from unittest.mock import patch

import torch
from torch import nn

from weight_space_decoder import multilayer_convergence as convergence
from weight_space_decoder.multilayer_generator import BILLION, build_network, network_from_checkpoint
from weight_space_decoder.multilayer_pretrain import CODE_WIDTH, PLAN_WIDTH, PretrainedGenerator, warmup


def model(**kwargs):
    return PretrainedGenerator(nn.Linear(5, 8), 8, PLAN_WIDTH, 3, 17, **kwargs)


class WideOutputTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.manual_seed(17)

    def test_wider_decoder_removes_the_rank_limit(self):
        plan = torch.randn(PLAN_WIDTH)

        def output_rank(net):
            jacobian = torch.autograd.functional.jacobian(lambda z: net.decode_plan(z)[0], plan)
            return torch.linalg.matrix_rank(jacobian.double(), atol=1e-7).item()

        original = model()
        wider = model(decoder_width=64)
        self.assertLessEqual(output_rank(original), CODE_WIDTH)
        self.assertEqual(output_rank(wider), PLAN_WIDTH)
        self.assertEqual(wider.decode_codes(plan).shape, (3, 64))
        self.assertEqual(wider.decode_plan(plan).shape, (3, PLAN_WIDTH))

    def test_warmup_trains_the_extra_channels_without_changing_plan_width(self):
        wider = model(decoder_width=64)
        text = torch.randn(3, 5)
        hints = torch.randn_like(text)
        teacher_updates = torch.randn(3, 3, 4)
        teacher_grams = teacher_updates @ teacher_updates.mT
        coords = torch.randn(3, 3, PLAN_WIDTH)
        projection = wider.plan_projection.weight.detach().clone()
        writer = wider.score_weight.detach().clone()
        with redirect_stdout(StringIO()):
            stats = warmup(
                wider, None, coords, text, hints, teacher_grams=teacher_grams,
                action_index=2, warm=2, encoder_steps=2,
            )
        self.assertEqual([row["phase"] for row in stats["curve"]], ["hinted", "plain"])
        self.assertEqual(wider(text).shape, (3, PLAN_WIDTH))
        self.assertEqual(wider.decode_plan(wider(text)).shape, (3, 3, PLAN_WIDTH))
        self.assertFalse(torch.equal(wider.plan_projection.weight[CODE_WIDTH:], projection[CODE_WIDTH:]))
        self.assertFalse(torch.equal(wider.score_weight[:, CODE_WIDTH:], writer[:, CODE_WIDTH:]))

    def test_default_keeps_old_checkpoint_shapes_and_initialization(self):
        torch.manual_seed(23)
        original = model().eval()
        torch.manual_seed(23)
        compatible = model(decoder_width=CODE_WIDTH).eval()
        for name, tensor in original.state_dict().items():
            torch.testing.assert_close(compatible.state_dict()[name], tensor, rtol=0, atol=0)
        self.assertEqual(original.score_weight.shape, (3, 21, PLAN_WIDTH))
        compatible.load_state_dict(original.state_dict(), strict=True)
        text = torch.ones(5)
        torch.testing.assert_close(compatible.decode_plan(compatible(text)),
                                   original.decode_plan(original(text)), rtol=0, atol=0)

    def test_checkpoint_config_rebuilds_old_and_wide_models(self):
        config = dict(size="billion", text_width=5, output_width=32, layers=3, seed=17,
                      hidden=16, expansion=32, depth=2, condition_width=8)
        text = torch.randn(5)
        for options in ({}, {"decoder_width": 64}):
            with self.subTest(options=options):
                architecture = dict(config, **options)
                trained = build_network(architecture).eval()
                saved = {"network_config": architecture, "state": trained.state_dict()}
                restored = network_from_checkpoint(saved, "cpu").eval()
                expected = trained.decode_plan(trained(text))
                actual = restored.decode_plan(restored(text))
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_widening_leaves_the_billion_conditioner_unchanged(self):
        config = dict(size="billion", text_width=768, output_width=32, layers=305, seed=17, **BILLION)
        with torch.device("meta"):
            original = build_network(config)
            wider = build_network(dict(config, decoder_width=64))
        self.assertEqual(
            {name: tensor.shape for name, tensor in original.conditioner.state_dict().items()},
            {name: tensor.shape for name, tensor in wider.conditioner.state_dict().items()},
        )
        earlier = sum(p.numel() for p in original.parameters())
        widened = sum(p.numel() for p in wider.parameters())
        self.assertGreater(earlier, 1_000_000_000)
        self.assertGreater(widened, earlier)
        self.assertLess(widened / earlier, 1.01)

    def test_convergence_driver_passes_stage_options(self):
        arguments = dict(
            accepted=Path("accepted"), source=Path("source"), output=Path("outputs"),
            profile=Path("profile"), device="cpu", scratch=Path("scratch"),
        )
        with patch.object(convergence, "Validation"):
            with patch.object(convergence, "train") as train:
                convergence.run("supervised", **arguments, decoder_width=64)
                self.assertEqual(train.call_args.kwargs["decoder_width"], 64)
                self.assertIsNone(train.call_args.kwargs["epochs"])
            with patch.object(convergence, "reinforce") as reinforce:
                report = convergence.run(
                    "reinforced", **arguments, grasp_focus=True, actions_per_observation=10,
                )
                self.assertTrue(reinforce.call_args.kwargs["grasp_focus"])
                self.assertEqual(reinforce.call_args.kwargs["actions_per_observation"], 10)
                self.assertEqual(report["actions_per_observation"], 10)

    def test_rejects_widening_that_still_bottlenecks_the_scores(self):
        with self.assertRaisesRegex(ValueError, "plan and all output scores"):
            model(decoder_width=24)


if __name__ == "__main__":
    unittest.main()
