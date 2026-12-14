"""Exercise the shared-generator search with tiny weights and explicit synthetic scores."""

import json
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
from safetensors.torch import load_file

from weight_space_decoder import vla_climb as climb


class Writer(torch.nn.Module):
    """A frozen tensor and one shared scalar. No actual training or physics."""

    def __init__(self, level=0, converged=True):
        super().__init__()
        self.register_buffer("unchanged", torch.ones(3))
        self.register_buffer("level", torch.tensor([float(level)]))
        self.converged = converged


class Backend:
    @staticmethod
    def load(path):
        return Writer(**json.loads(path.read_text()))

    @staticmethod
    def save(writer, path):
        path.write_text(json.dumps({"level": writer.level.item(), "converged": writer.converged}))

    @staticmethod
    def generate(writer, prompts):
        return [
            {"level": writer.level.clone(), "words": torch.tensor(list(text.encode()))}
            for text in prompts
        ]

    @staticmethod
    def propose(writer, prompts, seed, scale):
        return Writer(writer.level.item() + 1)


def read(path):
    return json.loads(path.read_text())


class ClimbTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(redirect_stdout(StringIO()))
        self.enterContext(patch.object(climb, "vla_generator", Backend))
        self.enterContext(patch.object(climb.vla_runtime, "evaluate", self.evaluate))
        self.folder = Path(self.enterContext(TemporaryDirectory()))
        self.output = self.folder / "run"
        self.source = self.folder / "supervised.pt"
        Backend.save(Writer(), self.source)
        self.calls = []

    def fit(self, **options):
        return climb.climb(
            self.source,
            self.output,
            rounds=1,
            batch=2,
            guard=1,
            confirm=2,
            patience=2,
            system="Use both cameras.",
            **options,
        )

    def evaluate(self, jobs, system):
        self.assertEqual(system, "Use both cameras.")
        rows = []
        for group, split, index, weights, instruction in jobs:
            level = weights["level"].item()
            self.calls.append((group, split, index, level))
            success, reward = self.outcome(group, split, index, level)
            rows.append(
                {
                    "success": success,
                    "reward": reward,
                    "metrics": {"final_distance_m": 0.01 / (1 + level)},
                }
            )
        return rows

    def outcome(self, group, split, index, level):
        # The first six proposals improve all behaviors, then progress saturates.
        return True, 1.0 + 0.01 * min(6, level)

    def test_all_groups_resume_until_plateau_and_only_then_use_unseen_descriptions(self):
        history = self.fit(max_sweeps=1)
        self.assertFalse(history["converged"])
        self.assertTrue(history["sweeps"][0]["accepted"])
        self.assertFalse((self.output / "best.pt").exists())
        self.assertEqual([len(s["groups"]) for s in history["stages"]], [3, 3, 3, 3, 3, 1])
        self.assertEqual(
            [g for stage in history["stages"] for g in stage["groups"]], list(climb.FAMILIES)
        )
        for i, stage in enumerate(history["stages"], 1):
            delta = load_file(self.output / "updates" / (stage["candidate"] + ".safetensors"))
            self.assertEqual(list(delta), ["level"])
            self.assertEqual(delta["level"].item(), i)
        with self.assertRaisesRegex(ValueError, "convergence"):
            climb.test(self.output)
        history = self.fit()
        self.assertTrue(history["converged"])
        self.assertEqual([s["stalled"] for s in history["sweeps"]], [0, 1, 2])
        self.assertEqual(Backend.load(self.output / "best.pt").level.item(), 6)
        self.assertEqual(Backend.load(self.source).level.item(), 0)
        self.assertFalse(any(split == "test" for _, split, _, _ in self.calls))
        # Every stage rechecks the complete guard, including rejected proposals.
        for group in climb.FAMILIES:
            self.assertEqual(
                sum((g, s, i) == (group, "guard", climb.START["guard"]) for g, s, i, _ in self.calls),
                1 + 3 * 6,
            )
        rounds = [read(self.output / f"sweep-00{i}/group-1/round-001/decision.json") for i in (1, 2, 3)]
        self.assertEqual(len({r["prompts"]["ball"] for r in rounds}), 3)
        self.assertEqual(rounds[2]["scale"], rounds[1]["scale"] / 2)
        report = climb.test(self.output, count=2)
        self.assertEqual(len(report["results"]), 7)
        for name, result in report["results"].items():
            split = "train" if name == "familiar" else "test"
            for group, text in result["prompts"].items():
                self.assertIn(text, climb.vla_language.prompts(group, split))
            self.assertEqual(result["comparison"]["count"], 32)
            self.assertLess(result["comparison"]["groups"]["ball"]["after_distance_m"], 0.01)
        rows = read(self.output / "test-220000-2/unseen-1/after/00000.json")
        self.assertEqual(rows[0]["sha256"], rows[1]["sha256"])
        self.assertNotEqual(rows[0]["seed"], rows[1]["seed"])
        self.assertNotEqual(rows[0]["instruction"], rows[0]["prompt"])
        digest = rows[0]["sha256"]
        self.assertEqual(climb._digest(self.output / f"policies/{digest}.safetensors"), digest)
        with patch.object(climb.vla_runtime, "evaluate", side_effect=AssertionError):
            self.assertEqual(self.fit(), history)
            self.assertEqual(climb.test(self.output, count=2), report)

    def test_positive_mean_cannot_hide_lost_success_or_another_behavior_decline(self):
        def score(group, split, index, level):
            if split == "train" and group == "ball" and index == climb.START["train"]:
                return (False, -0.5) if level else (True, 1.0)
            if split == "guard" and group == "sort_boxes" and level:
                return True, 1.0
            return True, 1.1 + level * 0.5

        self.outcome = score
        history = self.fit(max_sweeps=1)
        first = read(self.output / "sweep-001/group-1/round-001/decision.json")
        self.assertGreater(first["comparison"]["gain"], 0)
        self.assertFalse(first["accepted"])
        for stage in history["stages"][1:]:
            self.assertTrue(stage["rounds"][0])
            self.assertGreater(stage["comparison"]["gain"], 0)
            self.assertLess(stage["comparison"]["groups"]["sort_boxes"]["gain"], 0)
            self.assertFalse(stage["accepted"])
            self.assertIsNone(stage["selected"]["checkpoint"])

    def test_larger_validation_rolls_back_a_false_improvement(self):
        def score(group, split, index, level):
            if split == "guard" and index > climb.START["guard"] and group == "hold" and level:
                return False, -0.1
            return True, 1.0 + 0.05 * level

        self.outcome = score
        history = self.fit()
        self.assertTrue(all(s["accepted"] for s in history["stages"]))
        self.assertTrue(all(not s["accepted"] for s in history["sweeps"]))
        for sweep in history["sweeps"]:
            self.assertEqual(sweep["original"]["losses"], 2)
            self.assertIsNone(sweep["selected"]["checkpoint"])
        self.assertEqual(Backend.load(self.output / "best.pt").level.item(), 0)

    def test_interruption_preserves_complete_batches_and_checks_identities(self):
        interrupted = False

        def stop_once(jobs, system):
            nonlocal interrupted
            if jobs[0][1] == "train" and jobs[0][0] == "push" and not interrupted:
                interrupted = True
                raise InterruptedError
            return self.evaluate(jobs, system)

        with (
            patch.object(climb.vla_runtime, "evaluate", stop_once),
            self.assertRaises(InterruptedError),
        ):
            self.fit()
        history = self.fit(max_sweeps=1)
        self.assertEqual(sum(g == "ball" and s == "train" for g, s, _, _ in self.calls), 4)
        self.assertTrue(history["sweeps"][0]["accepted"])
        with self.assertRaisesRegex(ValueError, "settings"):
            self.fit(seed=7)
        digest = history["sweeps"][0]["selected"]["checkpoint"]
        (self.output / f"updates/{digest}.safetensors").write_bytes(b"altered")
        with self.assertRaisesRegex(ValueError, "Changed generator update"):
            self.fit()

    def test_incomplete_supervision_cannot_start_climbing(self):
        Backend.save(Writer(converged=False), self.source)
        with self.assertRaisesRegex(ValueError, "supervised"):
            self.fit()
        self.assertFalse(self.calls)

    def test_individual_policies_run_once_after_all_generated_descriptions(self):
        from safetensors.torch import save_file

        self.fit()
        hashes = {}
        for g in climb.FAMILIES:
            file = self.folder / f"{g}.safetensors"
            save_file({"level": torch.tensor([2.0])}, file)
            hashes[g] = climb._digest(file)
        fit = self.source.with_suffix(".json")
        fit.write_text(json.dumps({"teachers": hashes, "sha256": climb._digest(self.source)}))
        self.calls.clear()
        with patch("weight_space_decoder.vla_fit.verified_teachers", return_value=(None, None, hashes)):
            climb.test(self.output, count=2, teachers=self.folder, fit_report=fit)
            comparisons = read(self.output / "test-220000-2/individual-comparison.json")
            self.assertEqual(len(comparisons["results"]), 7)
            self.assertEqual(len(self.calls), 32 * (2 * 7 + 1))
            self.assertTrue(all(level == 2 for _, _, _, level in self.calls[-32:]))
            for row in comparisons["results"].values():
                for name, expected in (("supervised", 1.0), ("hill_climbed", 1.06)):
                    self.assertEqual(row[name]["count"], 32)
                    self.assertAlmostEqual(row[name]["before_reward"], 1.02)
                    self.assertAlmostEqual(row[name]["after_reward"], expected)
            (self.folder / "ball.safetensors").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "Changed individual policy"):
                climb.test(self.output, count=2, teachers=self.folder, fit_report=fit)

    def test_refuse_invalid_rewards_and_unpaired_starts(self):
        self.outcome = lambda *args: (False, 0.0)
        with self.assertRaisesRegex(ValueError, "negative failures"):
            self.fit()
        with self.assertRaisesRegex(ValueError, "Mismatched"):
            climb.compare([{"group": "ball"}], [{"group": "sort"}])


class GeneratorCheckpointTests(unittest.TestCase):
    def test_exact_generator_checkpoint_on_tiny_random_fixture(self):
        from weight_space_decoder import vla_encoder, vla_generator, vla_policy

        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.manual_seed(721)
        folder = Path(self.enterContext(TemporaryDirectory()))
        vectors = torch.randn(1, vla_encoder.TEXT_WIDTH)
        self.enterContext(patch.object(vla_encoder, "embed_prompts", return_value=vectors))
        writer = vla_generator.Generator(plan=32, hidden=12, width=12, decoder=16, rank=4)
        writer.converged = True  # Synthetic checkpoint format fixture.
        source = folder / "tiny.pt"
        vla_generator.save(writer, source)
        settings = {"source_sha256": climb._digest(source)}
        run = climb._Run(folder / "run", settings, source)
        prompts = {"ball": "Roll a ball to its goal."}
        trial = vla_generator.propose(run.initial, list(prompts.values()), 7, 0.003)
        digest = run.checkpoint(trial)
        restored = run.restore(digest)
        self.assertNotEqual(
            run.export(run.initial, prompts)["ball"][1], run.export(trial, prompts)["ball"][1]
        )
        _, candidate_hash, _ = run.export(trial, prompts)["ball"]
        _, restored_hash, packed = run.export(restored, prompts)["ball"]
        self.assertEqual(restored_hash, candidate_hash)
        vla_policy.unpack(packed)
