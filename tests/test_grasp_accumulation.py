"""Compare streamed imitation updates to differentiating an explicit mean loss."""

from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn

from weight_space_decoder import grasp_generator as trainer


class AccumulationTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(torch.random.fork_rng(devices=[]))
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.model = nn.Sequential()
        self.model.conditioner = nn.Linear(1, 1, bias=False)
        self.model.compact = nn.Linear(1, 1, bias=False)
        self.model.decode_plan = lambda t: t.reshape(1, 1)
        nn.init.constant_(self.model.conditioner.weight, .3)
        nn.init.constant_(self.model.compact.weight, .4)
        self.tasks = [dict(id=f"t{i}", target=x) for i, x in enumerate([.2, 1.6, -.8, -3.])]
        self.text = torch.arange(1., 5.).view(-1, 1)
        self.parent = self.root / "supervised.pt"
        self.parent.touch()
        self.output = self.root / "imitation.pt"
        self.accepted = self.root / "accepted.jsonl"
        with self.accepted.open("w") as log:
            for task in self.tasks:
                path = self.root / "episodes" / task["id"]
                path.mkdir(parents=True)
                (path / "0.npz").touch()
                print(json.dumps(dict(id=task["id"], adapter="teacher")), file=log)

    def fit(self, count=None, *, deadline=None):
        examples, checks, gradients = [], [], []
        saved = dict(size="billion", state={}, layer_training_variance={"input": 4.})
        groups = {task["id"]: [i] for i, task in enumerate(self.tasks)}
        inputs = saved, None, None, self.tasks, self.text, groups, {}
        batch = SimpleNamespace(rows=torch.tensor([0]), recovery=torch.tensor([False]), episode_seed=17)

        def basis(s):
            return {"input": (torch.ones_like(s), s)}

        def movement(scores, basis, runner, task, batch, **kwargs):
            examples.append(task["id"])
            return (scores - task["target"]).square().mean()

        def validate(model, *args, **kwargs):
            self.assertTrue(all(p.grad is None for p in model.parameters()))
            checks.append(len(examples))
            return dict(successes=2 if len(checks) == 2 else 1, trials=18, mean_reward=-.5)

        clip = nn.utils.clip_grad_norm_

        def capture(parameters, *args, **kwargs):
            gradients.append([p.grad.clone() for p in self.model.parameters()])
            return clip(parameters, *args, **kwargs)

        for name, value in dict(
            frozen_inputs=inputs, network_from_checkpoint=self.model, GraspDecoder=basis, FullAdapterSwap=None,
            SO101Policy=SimpleNamespace(policy=nn.Identity()), load_batch=batch, load_adapter=basis(torch.tensor([[.1]])),
            Validation=SimpleNamespace(evaluate=validate, profile=None),
        ).items():
            self.enterContext(patch.object(trainer, name, return_value=value))
        args = ["grasp_generator", self.accepted, self.root, self.parent, self.output, "--profile", self.accepted,
                "--scratch", self.root, "--check-every", "4", "--patience", "1", "--lr", ".01",
                "--behavior-weight", "2"]
        if count is not None:
            args.extend(["--tasks-per-update", count])
        if deadline is not None:
            args.extend(["--deadline", deadline])
            self.enterContext(patch.object(trainer, "time", SimpleNamespace(time=lambda: len(examples))))
        with patch.object(trainer, "behavior_loss", side_effect=movement), redirect_stdout(StringIO()), \
                patch.object(sys, "argv", list(map(str, args))), patch.object(nn.utils, "clip_grad_norm_", capture):
            trainer.main()
        return json.loads(self.output.with_suffix(".json").read_text()), checks, gradients

    def compare_to_mean(self, count):
        reference = deepcopy(self.model)
        optimizers = [
            torch.optim.Adafactor(reference.conditioner.parameters(), lr=.01, foreach=False, eps=(1e-16, 1e-3)),
            torch.optim.AdamW(reference.compact.parameters(), lr=.01, weight_decay=0),
        ]
        result, checks, gradients = self.fit(count)
        size = count or 1
        self.assertEqual(checks, [0, 4, 8])
        self.assertEqual(result["tasks_per_update"], size)
        self.assertEqual(result["optimizer_updates"], 8 // size)
        self.assertEqual([c["optimizer_updates"] for c in result["checks"]], [s // size for s in checks])
        self.assertEqual(len(gradients), 8 // size)
        self.assertEqual([s["id"] for s in result["steps"]], [task["id"] for task in self.tasks] * 2)
        selected = torch.load(self.output, weights_only=True)
        self.assertEqual(selected["behavior_step"], 4)
        self.assertEqual(selected["behavior_config"]["tasks_per_update"], size)
        for step, observed in enumerate(gradients):
            losses = []
            for j in range(step * size, (step + 1) * size):
                i = j % 4
                s = reference(self.text[i]).squeeze()
                loss = (s - .1).square() + 2 * (s - self.tasks[i]["target"]).square()
                self.assertAlmostEqual(result["steps"][j]["loss"], loss.item(), places=5)
                losses.append(loss)
            torch.stack(losses).mean().backward()
            torch.testing.assert_close(observed, [p.grad for p in reference.parameters()])
            nn.utils.clip_grad_norm_(reference.compact.parameters(), 1.)
            for optimizer in optimizers:
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
        torch.testing.assert_close(self.model.state_dict(), reference.state_dict())

    def test_default_is_one_update_per_example(self):
        self.compare_to_mean(None)

    def test_mean_gradient_and_one_clip_before_each_update(self):
        self.compare_to_mean(2)

    def test_validation_must_fall_on_update_boundary(self):
        for size in (0, -1, 3, 5):
            with self.subTest(size=size), self.assertRaisesRegex(ValueError, "tasks-per-update"):
                trainer.run(None, None, None, None, profile=None, scratch=None, tasks_per_update=size, check_every=4)

    def test_budget_stop_discards_partial_batch_without_update_or_validation(self):
        before = deepcopy(self.model.state_dict())
        result, checks, gradients = self.fit(2, deadline=.5)
        self.assertEqual((result["stop_reason"], result["discarded_examples"]), ("budget", 1))
        self.assertEqual((result["optimizer_updates"], checks, gradients), (0, [0], []))
        self.assertTrue(all(p.grad is None for p in self.model.parameters()))
        torch.testing.assert_close(self.model.state_dict(), before)


if __name__ == "__main__":
    unittest.main()
