"""Offline checks of complete-episode VLA fitting and checkpoint selection."""

import hashlib
import json
import unittest
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from weight_space_decoder import vla_language, vla_policy, vla_train
from weight_space_decoder.vla_encoder import SCHEMA, TEXT_WIDTH, VISION_WIDTH


class TeacherTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.cache = self.root / "features"
        self.cache.mkdir()
        matrix = torch.eye(VISION_WIDTH, 32)
        self.digest = vla_policy.channels_sha256(matrix)
        self.options = {"root": self.root, "output": self.root}
        torch.save({"channels": matrix, "encoder": SCHEMA}, self.root / "channels.pt")
        self.rng = torch.Generator().manual_seed(12)

    def episode(self, name, length=4, **updates):
        row = {
            "images": torch.randn(length, 2, 64, 32, generator=self.rng),
            "actions": torch.zeros(length, 6),
            "steps": torch.arange(length),
            "success": True,
            "channels_sha256": self.digest,
            "encoder": SCHEMA,
            "command": "leaked position",
            "description": "leaked angle",
            "state": torch.full((length, 6), 99),
        }
        row.update(updates)
        torch.save(row, self.cache / f"{name}.pt")
        return row

    def test_opposite_goals_pair_the_same_views_with_different_commands(self):
        original = self.episode("box-train-00000")
        self.episode(
            "box-train-00000-hold", hold_instead=True, images=original["images"]
        )
        examples, _ = vla_train._read(self.root, "box", "train", self.digest)
        self.assertEqual(
            {r.commands for r in examples},
            {vla_language.commands("box"), vla_language.commands("hold")},
        )
        self.assertTrue(torch.equal(examples[0].images, examples[1].images))

    def test_extra_lift_demonstrations_never_change_the_validation_set(self):
        self.episode("box-train-00000")
        self.episode("box-guard-00000")
        self.episode("hold-train-00032")
        self.episode("hold-guard-00000")
        with patch.object(
            vla_train.vla_encoder,
            "embed_prompts",
            side_effect=lambda strings: torch.eye(len(strings), TEXT_WIDTH),
        ):
            fit = vla_train.train(
                "box", **self.options, epochs=1, hold_examples=self.root
            )
        self.assertEqual([r["file"] for r in fit["guard"]], ["box-guard-00000.pt"])
        self.assertEqual(
            [r["commands"] for r in fit["train"]],
            [vla_language.commands("box"), vla_language.commands("hold")],
        )

    def test_varied_live_words_keep_both_goals_and_reserve_unseen_instructions(self):
        for split in ("train", "guard"):
            for i in range(3):
                self.episode(f"box-{split}-{i:05d}")
                self.episode(f"box-{split}-{i:05d}-hold", hold_instead=True)
        rows, _ = vla_train._read(self.root, "box", "train", self.digest, vary_live=True)
        guard, _ = vla_train._read(self.root, "box", "guard", self.digest, vary_live=True)
        training = {r.commands for r in rows}
        self.assertEqual(training, {vla_language.live_variants(g, "train") for g in ("box", "hold")})
        words = {s for options in training for s in options}
        self.assertEqual(len(words), 60)
        reserved = {r.commands[0] for r in guard}
        self.assertEqual(len(reserved), 6)
        self.assertEqual(words & reserved, {vla_language.commands(g)[0] for g in ("box", "hold")})
        for g in ("box", "hold"):
            for split in ("tune", "test"):
                self.assertTrue(words.isdisjoint(vla_language.prompts(g, split)))

    def test_continuation_retains_a_stronger_previous_epoch(self):
        self.episode("ball-train-00000")
        self.episode("ball-guard-00000")
        with (
            patch.object(
                vla_train.vla_encoder,
                "embed_prompts",
                side_effect=lambda strings: torch.eye(len(strings), TEXT_WIDTH),
            ),
            patch.object(vla_train, "_epoch", return_value=(1.0, 0.7)) as epoch,
        ):
            first = vla_train.train("ball", **self.options, patience=1)
            self.episode("ball-train-00001")
            epoch.side_effect = [(0.5, 0.2)] + [(1.0, 0.7)] * 6
            result = vla_train.train(
                "ball",
                root=self.root,
                output=self.root / "second",
                resume_from=self.root,
                patience=1,
            )
        self.assertTrue(result["converged"])
        self.assertEqual(result["best_epoch"], 0)
        self.assertEqual(result["previous_sha256"], first["sha256"])
        self.assertEqual(result["sha256"], first["sha256"])
        self.assertEqual(len(result["train"]), 2)

    def test_instruction_tuning_preserves_every_other_weight(self):
        self.episode("box-train-00000")
        self.episode("box-guard-00001")
        tuned = self.root / "tuned"
        original_epoch = vla_train._epoch
        guard = iter([(1.0, 0.5), (0.9, 0.4)])

        def step(*args, **kwargs):
            if len(args) == 5:
                return next(guard)
            return original_epoch(*args, **kwargs)

        with patch.object(
            vla_train.vla_encoder, "embed_prompts",
            side_effect=lambda strings: torch.eye(len(strings), TEXT_WIDTH),
        ):
            with patch.object(vla_train, "_epoch", return_value=(1.0, 0.5)):
                vla_train.train("box", **self.options, patience=1)
            with patch.object(vla_train, "_epoch", side_effect=step):
                vla_train.train(
                    "box", root=self.root, output=tuned, epochs=1, resume_from=self.root,
                    instruction_only=True, vary_live=True,
                )
        before, after = [vla_policy.load(p / "box.safetensors") for p in (self.root, tuned)]
        changed = {k for k in before if not torch.equal(before[k], after[k])}
        self.assertEqual(changed, {"instruction.weight", "instruction.bias"})

    def test_related_examples_keep_their_commands_and_never_supply_validation(self):
        for group in ("bowl", "box", "food"):
            for split in ("train", "guard"):
                self.episode(f"{group}-{split}-00001")
        with patch.object(
            vla_train.vla_encoder,
            "embed_prompts",
            side_effect=lambda strings: torch.eye(len(strings), TEXT_WIDTH),
        ):
            fit = vla_train.train(
                "bowl", **self.options, extra_groups=("box", "food"), epochs=1,
            )
        self.assertEqual([s["file"] for s in fit["guard"]], ["bowl-guard-00001.pt"])
        self.assertEqual(
            [s["commands"] for s in fit["train"]],
            [vla_language.commands(g) for g in ("bowl", "box", "food")],
        )
        self.assertEqual(fit["teacher_id"], "bowl")

    def test_instruction_switches_only_during_a_shared_prefix(self):
        place = self.episode("box-train-00000")
        hold = place["actions"].clone()
        hold[3:] = 1
        self.episode(
            "box-train-00000-hold",
            hold_instead=True,
            images=place["images"],
            actions=hold,
        )
        rows, sources = vla_train._read(self.root, "box", "train", self.digest)
        vla_train._pair_commands(rows, sources)
        self.assertTrue(all(r.shared_turns == 3 for r in rows))
        text = {
            phrase: torch.tensor([i])
            for i, row in enumerate(rows)
            for phrase in row.commands
        }
        tasks = [r.commands[0] for r in rows]
        rng = Random(21)
        seen = set()
        for _ in range(20):
            values = vla_train._instructions(rows, tasks, text, rng)
            for i in range(2):
                seen.add((i, int(values[i, 0, 0])))
                self.assertTrue(values[i, 2:].eq(i).all())
        self.assertEqual(seen, {(0, 0), (0, 1), (1, 0), (1, 1)})
        rows[0].images[0] += 1
        with self.assertRaisesRegex(ValueError, "identical pickup"):
            vla_train._pair_commands(rows, sources)

    def test_disallows_sparse_views_and_different_projection(self):
        def read():
            return vla_train._read(self.root, "ball", "train", self.digest)

        self.episode("ball-train-00000", steps=torch.tensor([0, 10]))
        with self.assertRaisesRegex(ValueError, "contiguous"):
            read()
        self.episode("ball-train-00000", channels_sha256="other")
        with self.assertRaisesRegex(ValueError, "projection"):
            read()

    def test_mixed_update_matches_frame_and_transition_means_without_padding(self):
        class Scale(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.scale = torch.nn.Parameter(torch.tensor(1.0))
                self.seen = []

            def forward(self, images, system, task):
                self.seen.append(tuple(images.shape[:2]))
                return self.scale * images, None

        text = {s: torch.zeros(TEXT_WIDTH) for s in (*vla_language.systems(), "go")}
        for clips in (
            [[0.1], [0.2, 0.1], [0.05, 0.2], [0.01, 0.3, 0.2, 0.15]],
            [[0.1], [0.2]],
        ):
            inputs = [torch.tensor(c)[:, None].expand(-1, 6) for c in clips]
            rows = [vla_train.Episode(x, torch.zeros_like(x), ("go",)) for x in inputs]
            model = Scale()
            optimizer = torch.optim.SGD(model.parameters(), lr=0.5)
            with patch.object(optimizer, "step", wraps=optimizer.step) as step:
                mse, mae = vla_train._epoch(
                    model,
                    rows,
                    text,
                    len(rows),
                    "cpu",
                    optimizer,
                    Random(971),
                    motion_weight=0.25,
                    frame_balanced=True,
                )
            step.assert_called_once()
            self.assertEqual(
                sorted(model.seen),
                [(1, 1), (1, 4), (2, 2)] if len(rows) == 4 else [(2, 1)],
            )
            expected = torch.cat(inputs).square().mean()
            changes = torch.cat([x.diff(dim=0) for x in inputs])
            motion = changes.square().mean() if len(changes) else 0
            self.assertAlmostEqual(mse, expected.item())
            self.assertAlmostEqual(mae, torch.cat(inputs).abs().mean().item())
            # An SGD step of 0.5 cancels the factor of two in d(scale**2)/d(scale).
            torch.testing.assert_close(model.scale, 1 - expected - 0.25 * motion)

    def test_default_batch_order_is_unchanged_and_mixing_shuffles_across_lengths(self):
        rows = [
            vla_train.Episode(torch.empty(n), torch.empty(n), (str(i),))
            for i, n in enumerate([1, 1, 2, 2, 3, 3])
        ]
        original = vla_train._batches(rows, 2, Random(971))
        regular = list(vla_train._updates(rows, 2, Random(971), False))
        self.assertEqual(regular, [[examples] for examples in original])
        shuffled = rows.copy()
        Random(971).shuffle(shuffled)
        mixed = list(vla_train._updates(rows, 2, Random(971), True))
        self.assertEqual(
            [r for step in mixed for group in step for r in group], shuffled
        )

    def test_pairs_keep_distinct_commands_and_failed_examples_are_audited(self):
        self.episode("sort-train-00000", order=["red", "blue"])
        self.episode("sort-train-00000-reverse", order=["blue", "red"])
        self.episode("sort-train-00001", success=False)
        self.episode("sort-guard-00000")
        self.episode("sort-test-00000")
        rows, sources = vla_train._read(self.root, "sort", "train", self.digest)
        self.assertEqual(len(rows), 2)
        self.assertEqual(len(sources), 3)
        self.assertEqual(
            {r.commands[0] for r in rows},
            {
                vla_language.commands("sort", order)[0]
                for order in (("red", "blue"), ("blue", "red"))
            },
        )
        self.assertNotIn("leaked", json.dumps(sources))

    def test_pad_labels_preserve_all_actions_and_leave_guard_unchanged(self):
        original = torch.zeros(300, 6)
        original[32, 0], original[182, 0] = -0.22, 0.22
        reverse = original.roll(150, 0)
        for split in ("train", "guard"):
            self.episode(f"sort-{split}-00001", length=300, actions=original)
        self.episode("sort-train-00001-reverse", length=300, actions=reverse,
                     order=["blue", "red"])
        with patch("weight_space_decoder.general_layouts.task_for",
                   return_value={"colors": ["red", "blue"]}) as task:
            rows, _ = vla_train._read(self.root, "sort", "train", self.digest, True)
            guard, _ = vla_train._read(self.root, "sort", "guard", self.digest, True)
        task.assert_called_once_with("sort", "train", 1)
        self.assertEqual(guard[0].commands, vla_language.commands("sort")[:1])
        by_first = {r.commands[0]: r for r in rows}
        a = by_first[vla_language.commands("sort", ("red", "blue"))[0]]
        b = by_first[vla_language.commands("sort", ("blue", "red"))[0]]
        self.assertTrue(torch.equal(a.actions, original))
        self.assertTrue(torch.equal(b.actions, reverse))
        self.assertIn(vla_language.commands("sort")[0], a.commands)
        self.assertNotIn(vla_language.commands("sort")[0], b.commands)

    def test_saved_teacher_reproduces_best_guard_error_without_test_data(self):
        self.episode("ball-train-00000")
        self.episode("ball-train-00001", length=6)
        guard = self.episode("ball-guard-00004")
        self.episode("ball-test-00000", steps=torch.tensor([0]))
        vectors = {}

        def embed(strings):
            self.assertFalse(any("leaked" in s for s in strings))
            vectors.update(
                zip(strings, torch.eye(len(strings), TEXT_WIDTH), strict=True)
            )
            return torch.stack([vectors[s] for s in strings])

        with patch.object(
            vla_train.vla_encoder, "embed_prompts", side_effect=embed
        ) as encoder:
            report = vla_train.train("ball", **self.options, epochs=2)
        encoder.assert_called_once()
        self.assertFalse(report["converged"])
        self.assertFalse(report["frame_balanced"])
        self.assertEqual(report["teacher_id"], "ball")
        self.assertNotIn("seed", report["train"][0])
        self.assertNotIn("archive_id", report["train"][0])
        self.assertEqual([r["file"] for r in report["guard"]], ["ball-guard-00004.pt"])
        path = self.root / "ball.safetensors"
        self.assertEqual(
            report["sha256"], hashlib.sha256(path.read_bytes()).hexdigest()
        )
        model = vla_policy.VLA()
        state, _ = vla_policy.unpack(vla_policy.load(path))
        self.assertFalse(torch.equal(state["action.weight"], model.action.weight))
        model.load_state_dict(state)
        with torch.no_grad():
            predicted, _ = model(
                guard["images"][None],
                vectors[vla_language.systems()[0]][None],
                vectors[vla_language.commands("ball")[0]][None],
            )
        epochs = [
            json.loads(s) for s in path.with_suffix(".jsonl").read_text().splitlines()
        ]
        self.assertEqual(report["best_mse"], min(r["guard_mse"] for r in epochs))
        self.assertAlmostEqual(report["best_mse"], predicted.square().mean().item())
        self.assertAlmostEqual(report["best_mae"], predicted.abs().mean().item())

    def test_specialist_identity_names_exports_without_changing_instruction(self):
        self.episode("hold-train-00000", seed=1901, archive_id="original-a")
        self.episode("hold-guard-00000", seed=1902, archive_id="original-b")
        teacher_id = "hold-specialist-017"
        with patch.object(
            vla_train.vla_encoder,
            "embed_prompts",
            side_effect=lambda s: torch.eye(len(s), TEXT_WIDTH),
        ) as encoder:
            vla_train.train(
                "hold",
                **self.options,
                teacher_id=teacher_id,
                epochs=1,
                frame_balanced=True,
            )
        self.assertEqual(
            set(encoder.call_args.args[0]),
            set(vla_language.systems() + vla_language.commands("hold")),
        )
        self.assertFalse((self.root / "hold.safetensors").exists())
        path = self.root / f"{teacher_id}.safetensors"
        self.assertTrue(path.is_file())
        self.assertTrue(path.with_suffix(".jsonl").is_file())
        report = json.loads(path.with_suffix(".json").read_text())
        self.assertEqual(report["group"], "hold")
        self.assertEqual(report["teacher_id"], teacher_id)
        self.assertTrue(report["frame_balanced"])
        self.assertEqual(report["train"][0]["archive_id"], "original-a")
        self.assertEqual(report["guard"][0]["archive_id"], "original-b")
        self.assertEqual(report["train"][0]["seed"], 1901)
        self.assertEqual(report["guard"][0]["seed"], 1902)

    def test_plateau_reduces_learning_rate_twice_and_keeps_small_gains(self):
        self.episode("ball-train-00000")
        self.episode("ball-guard-00001")
        scores = [
            (score, score) for score in (1, 0.9999, 0.9998, 0.9997) for _ in range(2)
        ]
        with (
            patch.object(
                vla_train.vla_encoder,
                "embed_prompts",
                side_effect=lambda s: torch.eye(len(s), TEXT_WIDTH),
            ),
            patch.object(vla_train, "_epoch", side_effect=scores),
        ):
            report = vla_train.train("ball", **self.options, patience=1)
        self.assertTrue(report["converged"])
        self.assertEqual(report["reductions"], 2)
        self.assertEqual(report["best_epoch"], 4)
        self.assertEqual(report["best_mse"], 0.9997)
