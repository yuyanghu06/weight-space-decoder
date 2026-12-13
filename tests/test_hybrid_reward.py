"""Exercise the eight denoising steps with a small CPU model and scripted scores."""

from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from weight_space_decoder import hybrid_reward, movement_reward
from weight_space_decoder.generated_movement import flat_size, unpack
from weight_space_decoder.hybrid_generator import HybridGenerator, load_generator, save_generator


class HybridRewardTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(torch.random.fork_rng(devices=[]))
        self.enterContext(redirect_stdout(StringIO()))
        torch.manual_seed(39)
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.checkpoint = self.root / "start.pt"
        self.output = self.root / "reward"
        self.data = self.root / "weightgen/data"
        self.data.mkdir(parents=True)
        (self.root / "hybrid").mkdir()
        cache = {}
        for split, count in (("fit", 4), ("tune", 2)):
            ids = [f"{split}-{i}" for i in range(count)]
            texts = [f"Description {name}" for name in ids]
            tasks = [dict(id=name, capability_description=text) for name, text in zip(ids, texts)]
            cache.update({text: torch.randn(384) for text in texts})
            torch.save(dict(ids=ids, tasks=tasks, texts=texts, x=torch.zeros(count, 2, 18)),
                       self.data / f"{split}.pt")
        torch.save(cache, self.root / "hybrid/text.pt")
        self.model = HybridGenerator(hidden=12, width=8, decoder=4)
        with torch.no_grad():
            self.model.decoder.units.fill_(.01)
            for name, tensor in unpack(self.model.decoder.mean[None]).items():
                if name.endswith("scale"):
                    tensor.fill_(1.)
        save_generator(self.model, self.checkpoint)
        self.schedule = [(.95, -.1), (.1, .1), (.2, .2), (.2, .2), (.95, -.1)]
        self.validation = []
        self.fit = []
        self.evaluate = self.enterContext(patch.object(movement_reward, "evaluate_group",
                                                       side_effect=self.simulate))

    def simulate(self, task, seed, flats, *, frames):
        self.assertEqual(frames, 150)
        self.assertFalse(flats.requires_grad)
        self.assertEqual(flats.device.type, "cpu")
        name = task["id"]
        if name.startswith("tune-"):
            self.assertEqual(flats.shape, (1, flat_size(True)))
            score = self.schedule[len(self.validation) // 2][int(name[-1])]
            self.validation.append((name, seed, flats.clone()))
            return [dict(success=score > 0, reward=score)]
        self.assertTrue(name.startswith("fit-"))
        self.assertEqual(flats.shape, (2, flat_size(True)))
        self.assertFalse(torch.equal(flats[0], flats[1]))
        self.fit.append((name, seed))
        return [dict(success=False, reward=-.1), dict(success=False, reward=-.8)]

    def run_stage(self):
        return hybrid_reward.train(self.checkpoint, self.output, root=self.root, patience=2, fit_size=2)

    def test_only_final_projection_changes_and_only_winner_is_written(self):
        with patch.object(hybrid_reward, "save_generator", wraps=save_generator) as save:
            report = self.run_stage()
        save.assert_called_once()
        self.assertEqual({p.name for p in self.output.iterdir()}, {"best.pt", "report.json", "rollouts.jsonl"})
        self.assertEqual(json.loads((self.output / "report.json").read_text()), report)
        self.assertEqual(report["steps"], 4)
        self.assertEqual(report["fit_trials"], 16)
        self.assertEqual(report["best"]["step"], 2)
        self.assertGreater(report["changed_parameters"], 0)
        self.assertEqual(report["trainable_parameters"], (8 + 1) * 32)
        self.assertEqual(len({seed for _, seed in self.fit}), 8)
        self.assertEqual(len({name for name, _ in self.fit[:4]}), 4)
        self.assertEqual([v[:2] for v in self.validation], [v[:2] for v in self.validation[:2]] * 5)
        rows = [json.loads(line) for line in (self.output / "rollouts.jsonl").read_text().splitlines()]
        self.assertEqual([row["best_step"] for row in rows], [0, 1, 2, 2, 2])
        best = load_generator(self.output / "best.pt")
        original = self.model.state_dict()
        changed = {k for k, v in best.state_dict().items() if not torch.equal(v, original[k])}
        self.assertEqual(changed, {"planner.out.2.weight", "planner.out.2.bias"})
        _, tune = hybrid_reward._inputs(self.root)
        torch.testing.assert_close(best(tune["embeddings"]), torch.cat([v[2] for v in self.validation[4:6]]))

    def test_ties_retain_original_model(self):
        self.schedule = [(.5, -.4)] * 3
        report = self.run_stage()
        self.assertEqual(report["steps"], 2)
        self.assertEqual(report["best"], report["baseline"])
        self.assertEqual(report["changed_parameters"], 0)
        best = load_generator(self.output / "best.pt")
        torch.testing.assert_close(best.state_dict(), self.model.state_dict())

    def test_failure_cannot_receive_a_positive_reward(self):
        self.evaluate.side_effect = lambda *a, **k: [dict(success=False, reward=.2)]
        with self.assertRaisesRegex(ValueError, "penalty"):
            self.run_stage()

    def test_overlapping_tasks_rejected_before_any_trial(self):
        (self.data / "tune.pt").write_bytes((self.data / "fit.pt").read_bytes())
        with self.assertRaisesRegex(ValueError, "disjoint"):
            self.run_stage()
        self.evaluate.assert_not_called()


if __name__ == "__main__":
    unittest.main()
