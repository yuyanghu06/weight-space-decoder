"""Check paired policy gradients and checkpoint selection without requiring MuJoCo."""

from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from weight_space_decoder import movement_reward as reward
from weight_space_decoder.generated_movement import unpack
from weight_space_decoder.movement_generator import MovementGenerator, load_generator, save_generator


class RewardTests(unittest.TestCase):
    def test_opposite_draws_move_toward_higher_reward_even_when_both_fail(self):
        mean = torch.zeros(2, 3, requires_grad=True)
        noise = torch.tensor([[1., .5, -.5], [-1., -1., 1.]])
        sigma = torch.tensor([.1, .5, .2])
        scores = torch.tensor([[.4, -.2], [-.9, -.1]])
        reward.paired_loss(mean, noise, sigma, scores).backward()
        expected = torch.tensor([[-.6], [.8]]) * noise / (4 * sigma)
        torch.testing.assert_close(mean.grad, expected)

    def test_no_positive_or_zero_rewards_for_failure(self):
        for success, score in [(False, 0.), (False, .2), (True, -.2), (True, float("nan"))]:
            with self.subTest(success=success, score=score):
                result = [dict(success=success, reward=score)]
                with patch.object(reward, "evaluate_group", return_value=result):
                    with self.assertRaisesRegex(ValueError, "penalty"):
                        reward._trials(dict(id="bad"), 37, torch.zeros(1, 10))


class TrainingTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(redirect_stdout(StringIO()))
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.manual_seed(30)
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.output = self.root / "result"
        self.parent = self.root / "supervised.pt"
        (self.root / "data").mkdir()
        (self.root / "text").mkdir()
        embeddings = {}
        for split, count in (("fit", 4), ("tune", 2)):
            ids = [f"{split}-{i}" for i in range(count)]
            texts = [f"Request {name}" for name in ids]
            tasks = [dict(id=name, capability_description=text) for name, text in zip(ids, texts)]
            embeddings.update({text: torch.randn(768) for text in texts})
            torch.save(dict(ids=ids, texts=texts, tasks=tasks, x=torch.zeros(count, 2, 18)),
                       self.root / f"data/{split}.pt")
        torch.save(embeddings, self.root / "text/embeddings.pt")
        # Use a real full-width generator. Isolate one observable final command.
        self.model = MovementGenerator()
        with torch.no_grad():
            layer = self.model.output
            layer.weight.zero_()
            layer.bias.zero_()
            for name, tensor in unpack(layer.bias[None]).items():
                if name.endswith("scale"):
                    tensor.fill_(1.)
            unpack(layer.weight.T)["transfer.mean"][0, -6] = 4.
        save_generator(self.model, self.parent)
        self.held = []
        self.fit_starts = []
        self.schedule = [(.95, -.15), (.15, .2), (.3, .3), (.3, .3), (.95, -.15)]
        self.enterContext(patch.object(reward, "evaluate_group", side_effect=self.simulate))

    def simulate(self, task, seed, flats, *, frames):
        self.assertEqual(frames, 150)
        self.assertFalse(flats.requires_grad)
        self.assertEqual(flats.device.type, "cpu")
        name = task["id"]
        self.assertGreaterEqual(seed, 9_000_000)
        if name.startswith("tune-"):
            self.assertEqual(len(flats), 1)
            score = self.schedule[len(self.held) // 2][int(name[-1])]
            self.held.append((name, seed, flats.clone()))
            return [dict(success=score > 0, reward=score)]
        self.assertTrue(name.startswith("fit-"))
        self.fit_starts.append((name, seed))
        self.assertEqual(len(flats), 2)
        values = unpack(flats)["transfer.mean"][:, -6]
        self.assertNotEqual(*values.tolist())
        return [dict(success=True, reward=.9 if value == values.max() else .1) for value in values]

    def test_validation_uses_fixed_starts_and_selects_success_then_reward(self):
        summary = reward.train(self.root, self.parent, self.output, fit_size=2, patience=2)
        self.assertEqual(summary["steps"], 4)
        self.assertEqual(summary["fit_trials"], 16)
        best = summary["best"]
        self.assertEqual((best["step"], best["successes"]), (2, 2))
        self.assertAlmostEqual(best["mean_reward"], .3)
        self.assertGreater(best["changed_policy_values"], 0)
        self.assertAlmostEqual(summary["exploration"]["pan_rms_rad"], .02, places=5)
        self.assertEqual(summary["exploration"]["pickup_rms_rad"], 0.)
        self.assertEqual(len(self.held), 10)
        self.assertEqual([row[:2] for row in self.held], [row[:2] for row in self.held[:2]] * 5)
        self.assertEqual(len(set(seed for _, seed in self.fit_starts)), 8)
        self.assertEqual(len(set(name for name, _ in self.fit_starts[:4])), 4)
        history = [json.loads(line) for line in (self.output / "history.jsonl").read_text().splitlines()]
        self.assertEqual([r["best_step"] for r in history], [0, 1, 2, 2, 2])
        self.assertEqual(json.loads((self.output / "summary.json").read_text()), summary)
        saved = load_generator(self.output / "best.pt")
        torch.testing.assert_close(saved.output.weight, self.model.output.weight)
        _, tune = reward._inputs(self.root)
        order = [tune["ids"].index(row[0]) for row in self.held[4:6]]
        torch.testing.assert_close(saved(tune["embeddings"][order]), torch.cat([r[2] for r in self.held[4:6]]))

    def test_tied_validation_keeps_supervised_weights(self):
        self.schedule = [(.4, -.1)] * 3
        summary = reward.train(self.root, self.parent, self.output, patience=2)
        self.assertEqual(summary["best"], summary["baseline"])
        self.assertGreater(summary["last"]["weight_rms_change"], 0)
        saved = load_generator(self.output / "best.pt")
        torch.testing.assert_close(saved.state_dict(), self.model.state_dict())

    def test_overlapping_fit_and_tune_tasks_are_rejected_before_simulation(self):
        root = self.root / "data"
        (root / "tune.pt").write_bytes((root / "fit.pt").read_bytes())
        with self.assertRaisesRegex(ValueError, "disjoint"):
            reward.train(self.root, self.parent, self.output)
        self.assertFalse(self.fit_starts)


if __name__ == "__main__":
    unittest.main()
