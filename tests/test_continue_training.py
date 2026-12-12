import unittest
from types import SimpleNamespace

import torch
from torch.nn import functional as F

from weight_space_decoder.continue_training import (
    Plateau,
    comparison,
    inner,
    preserve_motion,
    public_weights,
    training_text,
)


class ContinueTrainingTests(unittest.TestCase):
    def test_repeated_tasks_share_one_vote(self):
        rows = [{"task_id": k, "group": "public"} for k in ["a", "a", "b"]]
        rows.append({"task_id": "sim-hold", "group": "simulation"})
        self.assertEqual(public_weights(rows).tolist(), [0.25, 0.25, 0.5, 0.0])

    def test_masking_preserves_sim_and_inference_inputs(self):
        text = torch.arange(16.0).view(4, 4)
        center = text.mean(0, keepdim=True)
        original = text.clone()
        result = training_text(text, center, [0, 2], 1.0)
        torch.testing.assert_close(result[[0, 2]], original[[0, 2]])
        torch.testing.assert_close(result[[1, 3]], center.expand(2, -1))
        torch.testing.assert_close(training_text(text, center, [0, 2], 0.0), original)
        torch.testing.assert_close(text, original)

    def test_scores_match_dense_weight_updates(self):
        layer = SimpleNamespace(in_features=4, out_features=3)
        x, y = torch.randn(
            2, 5, 2, 7, generator=torch.Generator().manual_seed(7), dtype=torch.double
        )
        a, b = [(v[:, :, 4:].mT @ v[:, :, :4]).flatten(1) for v in (x, y)]
        torch.testing.assert_close(inner(x, y, layer), (a * b).sum(1))
        expected = torch.stack(
            [
                (a - b).square().sum(1) / b.square().sum(1),
                a.norm(dim=1),
                b.norm(dim=1),
                F.cosine_similarity(a, b),
            ],
            dim=1,
        )
        torch.testing.assert_close(comparison(x, y, layer), expected)

    def test_motion_correction_preserves_unrelated_directions(self):
        writer = torch.nn.Linear(3, 4, bias=False)
        net = SimpleNamespace(writers=[writer], scales=torch.tensor([0.25]))
        codes = torch.tensor([[[2.0, 0.0, 0.0, 0.5]], [[1.0, 1.0, 0.0, -0.25]]])
        target = torch.tensor([[[1.0, 2.0], [-0.5, 0.3]], [[0.0, 0.5], [0.3, -0.9]]])
        untouched = writer.weight[:, 2].detach().clone()
        preserve_motion(net, codes, [target])
        raw = writer(F.normalize(codes[:, 0, :-1], dim=1))
        actual = (raw + 0.1 * raw.tanh()) * (codes[:, 0, -1:] + net.scales).exp()
        torch.testing.assert_close(actual, target.flatten(1))
        torch.testing.assert_close(writer.weight[:, 2], untouched)

    def test_progress_resets_patience_and_three_reductions_precede_stop(self):
        tracker = Plateau()
        self.assertEqual(tracker.observe(1.0), "progress")
        self.assertEqual(tracker.observe(0.9999), "wait")
        self.assertEqual(tracker.observe(0.9997), "progress")
        for event in ("reduce", "reduce", "reduce", "plateau"):
            self.assertEqual(
                [tracker.observe(1.0) for _ in range(4)], ["wait"] * 3 + [event]
            )
        self.assertEqual(tracker.drops, 3)
