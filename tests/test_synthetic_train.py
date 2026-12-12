"""Check continuation, export scaling and split separation without downloading weights."""

import json
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
from torch.nn import functional as F

from weight_space_decoder import synthetic_train as st
from weight_space_decoder.adapters import AdapterSchema, LayerSpec
from weight_space_decoder.direct import DirectGenerator
from weight_space_decoder.synthetic_fit import angle_mse


class ContinuationTests(unittest.TestCase):
    def test_expanded_training_skips_middle_holdouts_and_rotates_families(self):
        def settings(split, count, offset):
            return [
                {
                    "id": f"{split}-{family}-{offset + i}",
                    "split": split,
                    "group": family,
                    "capability_description": f"Task {split} {family} {offset + i}",
                }
                for family in range(6)
                for i in range(count)
            ]

        tasks = (
            settings("train", 8, 0)
            + settings("val", 1, 0)
            + settings("test", 1, 0)
            + settings("train", 32, 8)
        )
        cache = {
            "keys": [(r["id"], r["capability_description"]) for r in tasks],
            "vectors": torch.arange(252),
        }
        fitted = [
            dict(
                r,
                episodes=50,
                draws=8,
                source_sha256=st.SOURCE,
                profile_sha256=st.PROFILE,
            )
            for r in reversed(tasks)
        ]
        records = st.verify(fitted, tasks, cache, tasks, st.EXPANDED.episodes)
        self.assertEqual(
            st.training_hints(cache, tasks).tolist(), [*range(48), *range(60, 252)]
        )
        for split, n in (("train", 240), ("val", 6), ("test", 6)):
            group = [r for r in records if r["split"] == split]
            wrong = st.wrong_indices(group)
            self.assertEqual(sorted(wrong), list(range(n)))
            for i, j in enumerate(wrong):
                self.assertNotEqual(group[i]["group"], group[j]["group"])
        fitted[0]["episodes"] = 16
        with self.assertRaisesRegex(ValueError, "Unexpected fit"):
            st.verify(fitted, tasks, cache, tasks, st.EXPANDED.episodes)

    def test_fit_order_does_not_change_task_splits_or_description_keys(self):
        original = [
            {
                "id": name,
                "split": split,
                "command": "Move it",
                "capability_description": name + " description",
            }
            for name, split in (("a", "train"), ("b", "val"), ("c", "test"))
        ]
        tasks = [
            dict(row, capability_description=f"A model that can do {row['id']}.")
            for row in original
        ]
        cache = {"keys": [(r["id"], r["capability_description"]) for r in tasks]}
        rows = [
            dict(
                row,
                episodes=16,
                draws=8,
                source_sha256=st.SOURCE,
                profile_sha256=st.PROFILE,
            )
            for row in original
        ]
        ordered = st.verify(rows[::-1], tasks, cache, original)
        self.assertEqual([r["id"] for r in ordered], ["a", "b", "c"])
        self.assertEqual(ordered[0]["capability_description"], "A model that can do a.")
        self.assertEqual(ordered[0]["command"], original[0]["command"])
        self.assertEqual(rows[0]["capability_description"], "a description")
        hints = {
            "keys": [(r["id"], r["capability_description"]) for r in original],
            "vectors": torch.randn(3, 8),
        }
        torch.testing.assert_close(
            st.training_hints(hints, original), hints["vectors"][:1]
        )
        with self.assertRaisesRegex(ValueError, "Hints do not match"):
            st.training_hints(hints, tasks)
        with self.assertRaisesRegex(ValueError, "one fitted"):
            st.verify(rows + [rows[0]], tasks, cache, original)
        with self.assertRaisesRegex(ValueError, "description order"):
            st.verify(rows, tasks[::-1], cache, original)
        with self.assertRaisesRegex(ValueError, "description order"):
            st.verify(rows, original, cache, original)
        for field in ("command", "split", "pan"):
            changed = [dict(tasks[0], **{field: "changed"}), *tasks[1:]]
            with self.assertRaisesRegex(ValueError, "Only capability descriptions"):
                st.verify(rows, changed, cache, original)
        with self.assertRaisesRegex(ValueError, "Unexpected fit"):
            st.verify([{**rows[0], **tasks[0]}, *rows[1:]], tasks, cache, original)
        rows[-1]["split"] = "train"
        with self.assertRaisesRegex(ValueError, "Unexpected fit"):
            st.verify(rows, tasks, cache, original)

    def test_changed_parent_stops_before_loading_or_writing(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            parent = root / "weights.pt"
            parent.write_bytes(b"not the original checkpoint")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                st.train(
                    parent,
                    None,
                    None,
                    None,
                    root / "output",
                    None,
                    None,
                    "cpu",
                    1,
                    1,
                    None,
                    None,
                )
            self.assertFalse((root / "output").exists())

    def test_only_training_uses_hints_then_clean_selection(self):
        torch.manual_seed(12)
        schema = AdapterSchema("test", "revision", (LayerSpec("head", 720, 32, 2),))
        net = DirectGenerator(schema)
        clean, hints, validation = torch.randn(3, 2, 768)
        heads = torch.randn(2, 2, 752) * 0.01
        stats = {
            "gram": torch.zeros(2, 720, 720, dtype=torch.double),
            "cross": torch.zeros(2, 720, 6, dtype=torch.double),
            "yty": torch.ones(2, 6, dtype=torch.double),
            "count": torch.ones(2),
        }
        saved = {"seed": 17, "calibration": {"gain": torch.ones(1)}}
        seen = []
        decode = net.codes

        def trace(text, noise):
            seen.append((text, torch.is_grad_enabled()))
            return decode(text, noise)

        # Run the same transition with two warmup steps and two final steps.
        with (
            TemporaryDirectory() as temp,
            patch.object(st, "HINT_STEPS", 2),
            patch.object(net, "codes", trace),
        ):
            root = Path(temp)
            best, _ = st.optimize(
                net,
                saved,
                (clean, heads, stats),
                (validation, heads, stats),
                hints,
                [],
                torch.zeros(32, 720),
                torch.ones(6),
                root,
                4,
                1,
            )
            curve = [
                json.loads(line)
                for line in (root / "curve.jsonl").read_text().splitlines()
            ]
        self.assertEqual(best, 3)
        self.assertEqual(
            [row["eligible"] for row in curve], [False, False, False, True, True]
        )
        self.assertEqual(curve[-1]["step"], 4)
        self.assertEqual(curve[-1]["stop_reason"], "max_steps")
        self.assertTrue(all(x is hints for x, _ in seen[:2]))
        self.assertEqual(
            [x is hints for x, grad in seen if grad], [True, True, False, False]
        )
        self.assertEqual(sum(x is validation for x, grad in seen if not grad), 5)
        self.assertEqual(sum(x is clean for x, grad in seen if not grad), 5)

    def test_vectorized_loss_and_gradient_equal_individual_six_joint_errors(self):
        rng = torch.Generator().manual_seed(231)
        x = torch.randn(3, 12, 10, generator=rng, dtype=torch.double)
        residual = torch.randn(3, 12, 6, generator=rng, dtype=torch.double)
        stats = {
            "gram": x.mT @ x,
            "cross": x.mT @ residual,
            "yty": residual.square().sum(1),
            "count": torch.full((3,), 12),
        }
        source = torch.randn(9, 10, generator=rng)
        updates = torch.randn(3, 9, 10, generator=rng, requires_grad=True)
        std = torch.linspace(0.025, 0.4, 6, dtype=torch.double)
        batch = st.movement(stats, updates, source, std)
        single = torch.stack(
            [
                angle_mse({k: v[i] for k, v in stats.items()}, row, source, std)
                for i, row in enumerate(updates)
            ]
        )
        torch.testing.assert_close(single, batch)
        torch.testing.assert_close(
            torch.autograd.grad(single.mean(), updates)[0],
            torch.autograd.grad(batch.mean(), updates)[0],
        )

    def test_continued_model_reloads_and_exports_common_updates_at_true_scale(self):
        torch.manual_seed(42)
        schema = AdapterSchema(
            "test",
            "revision",
            (
                LayerSpec("first", 4, 5, 2),
                LayerSpec("second", 6, 4, 2),
                LayerSpec("last", 8, 7, 2),
            ),
        )
        net = DirectGenerator(schema)
        net.center.normal_()
        net.scales.copy_(torch.tensor([-0.6, -0.8, -1.5]))
        scales = net.scales.clone()
        center = net.center.clone()
        vectors = torch.randn(9, 768)
        source = [torch.randn(1, 2, n) for n in (9, 10)]
        heads = torch.randn(8, 2, 15)
        gain = torch.tensor([0.13, 0.8, 1.2], dtype=torch.double)
        st.fit_writers(
            net,
            vectors[:8],
            st.fixed_noise(net, 8, 17),
            source,
            heads,
            gain.sqrt().float(),
        )
        saved = {
            "seed": 17,
            "state": net.state_dict(),
            "schema": schema.to_dict(),
            "calibration": {
                "gain": gain,
                "train_text": F.normalize(torch.randn(3, 768)),
                "mode": "layer",
            },
        }
        with TemporaryDirectory() as temp:
            path = Path(temp) / "saved.pt"
            torch.save(saved, path)
            model = st.load(path)
        self.assertTrue(torch.equal(model[0].center, center))
        self.assertTrue(torch.equal(model[0].scales, scales))
        for vector in (vectors[0], vectors[-1]):
            layers = st.direct(model, vector)
            for x, y, spec in zip(layers[:-1], source, schema.layers[:-1], strict=True):
                self.assertLess(st.comparison(x, y, spec)[0, 0].item(), 1e-8)
        # Only the final layer should vary with the query after calibration.
        self.assertFalse(torch.allclose(st.direct(model, vectors[0])[-1], layers[-1]))


class EarlyStoppingTests(unittest.TestCase):
    def test_training_rejects_more_than_3600_epochs_before_reading_inputs(self):
        with (
            patch.object(st, "digest", side_effect=AssertionError("read inputs")),
            self.assertRaisesRegex(ValueError, "3600 epochs"),
        ):
            st.train(None, None, None, None, None, None, None, "cpu", 3601, 10, None, None)

    def test_only_sufficient_cumulative_improvement_resets_patience(self):
        stopping = st.EarlyStopping()
        self.assertFalse(stopping.observe(1.0))
        for score in (0.9998, 0.9996, 0.9994, 0.9992):
            self.assertFalse(stopping.observe(score))
        # Less than 0.1% since the previous check, but enough since the baseline.
        self.assertFalse(stopping.observe(0.9989))
        for _ in range(7):
            self.assertFalse(stopping.observe(0.9988))
        self.assertTrue(stopping.observe(0.9988))

    def test_optimizer_keeps_absolute_best_and_records_actual_stop(self):
        torch.manual_seed(17)
        schema = AdapterSchema("test", "revision", (LayerSpec("head", 720, 32, 2),))
        net = DirectGenerator(schema)
        clean, hints, validation = torch.randn(3, 2, 768)
        heads = torch.randn(2, 2, 752) * 0.01
        saved = {"seed": 17, "calibration": {"gain": torch.ones(1)}}
        training_stats, validation_stats = {}, {}
        scores = iter(
            [0.01, 0.01, 1.0] + [1.0 - i * 0.00005 for i in range(1, 8)] + [1.01]
        )

        def movement(stats, updates, source, std):
            if stats is validation_stats:
                return torch.tensor(next(scores), dtype=torch.double)
            return updates.square().mean(dim=(1, 2))

        with (
            TemporaryDirectory() as temp,
            patch.object(st, "HINT_STEPS", 2),
            patch.object(st, "fit_writers"),
            patch.object(st, "movement", side_effect=movement),
            redirect_stdout(StringIO()),
        ):
            root = Path(temp)
            result = st.optimize(
                net,
                saved,
                (clean, heads, training_stats),
                (validation, heads, validation_stats),
                hints,
                [],
                torch.zeros(32, 720),
                torch.ones(6),
                root,
                3600,
                2,
            )
            curve = [
                json.loads(line)
                for line in (root / "curve.jsonl").read_text().splitlines()
            ]
            best = torch.load(root / "best.pt", weights_only=True)
            last = torch.load(root / "last.pt", weights_only=True)
        self.assertEqual([row["step"] for row in curve], list(range(0, 21, 2)))
        self.assertEqual([row["eligible"] for row in curve], [False, False] + [True] * 9)
        self.assertEqual([row["waiting"] for row in curve[2:]], list(range(9)))
        self.assertEqual([row["stop_reason"] for row in curve], [None] * 10 + ["patience"])
        self.assertEqual(best["step"], 18)
        self.assertEqual(last["step"], 20)
        self.assertEqual(curve[-1]["step"], last["step"])
        self.assertEqual(result[0], best["step"])
        self.assertAlmostEqual(result[1], 0.99965)


if __name__ == "__main__":
    unittest.main()
