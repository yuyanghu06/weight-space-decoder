"""Probe a tiny frozen generator basis and compare matched training-only trials."""

from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from safetensors.torch import save_file
import torch
from torch import nn

from weight_space_decoder import grasp_behavior, grasp_probe as probe
from weight_space_decoder.full_adapter import full_schema
from weight_space_decoder.multilayer_generator import build_network, digest
from weight_space_decoder.policy import Profile


class ProbeTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.manual_seed(99)
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.accepted = self.root / "accepted.jsonl"
        self.checkpoint = self.root / "supervised.pt"
        self.profile = self.root / "profile.json"
        profile = Profile(("wrist",), "radians", [0.] * 6, [1.] * 6, [0.] * 6, [1.] * 6)
        profile.save(self.profile)
        policy = nn.Module()
        policy.input = nn.Linear(32, 32, bias=False)
        nn.init.zeros_(policy.input.weight)
        policy.config = SimpleNamespace(num_steps=1)
        self.runner = SimpleNamespace(policy=policy, profile=profile)
        self.schema = full_schema(policy)
        self.shard = self.root / "space" / "0000.safetensors"
        self.shard.parent.mkdir()
        basis = torch.zeros(6, 32 * 32)
        basis[torch.arange(6), torch.arange(6) * 33] = 1.
        save_file(dict(mean=torch.zeros(32 * 32), a=torch.eye(32), basis=basis), self.shard)
        tasks = [dict(id=name, split=split, group="grasp", command=f"Lift {name}.",
                      capability_description=f"A model for {name}.")
                 for name, split in (("held", "test"), ("cube", "train"), ("ball", "train"))]
        caps, vectors, original = (self.root / n for n in ("capabilities.jsonl", "capabilities.pt", "tasks.jsonl"))
        caps.write_text("".join(json.dumps(t) + "\n" for t in tasks))
        original.write_text("".join(json.dumps(dict(t, capability_description="scene")) + "\n" for t in tasks))
        teachers = {t["id"]: "f" * 64 for t in tasks[1:]}
        self.accepted.write_text("".join(json.dumps(dict(t, adapter_sha256=teachers[t["id"]],
                                                        successes=5, trials=5)) + "\n" for t in tasks[1:]))
        torch.save(dict(keys=[(t["id"], t["capability_description"]) for t in tasks],
                        vectors=torch.randn(len(tasks), 5)), vectors)
        config = dict(size="billion", text_width=5, output_width=6, layers=1, seed=17,
                      hidden=8, depth=1, expansion=16, condition_width=16)
        model = build_network(config)
        nn.init.zeros_(model.score_weight)
        hashes = dict(accepted=digest(self.accepted), capabilities=digest(caps),
                      tasks=digest(original), vectors=digest(vectors))
        torch.save(dict(size="billion", hashes=hashes, train_ids=list(teachers), teacher_sha256=teachers,
                        schema=self.schema.to_dict(), space_sha256=[digest(self.shard)], text_width=5,
                        output_width=6, network_config=config, state=model.state_dict()), self.checkpoint)

    def test_reject_unadmitted_and_changed_basis(self):
        args = self.accepted, self.root, self.checkpoint
        with self.assertRaisesRegex(ValueError, "admitted training"):
            probe.prepare(*args, ["held"], "cpu")
        self.shard.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "basis changed"):
            probe.prepare(*args, ["cube"], "cpu")

    def test_cli_optimizes_only_each_tasks_scores_and_checks_paired_rollouts(self):
        original_hash = digest(self.checkpoint)
        frames = np.arange(0, 150, 10)
        states = np.zeros((150, 6), np.float32)
        for index, name in enumerate(("cube", "ball")):
            folder = self.root / "dense" / name
            folder.mkdir(parents=True)
            np.savez_compressed(folder / "0.npz", seed=100 + index, success=True, states_rad=states,
                                targets_rad=states + (.4 if index == 0 else -.4), wrist_dense_frames=frames,
                                wrist_dense=np.zeros((15, 256, 256, 3), np.uint8))

        def predict(runner, command, states, images, noise):
            self.assertIn(command, ("Lift cube.", "Lift ball."))
            return runner.policy.input(torch.ones_like(noise))[..., :6]

        def compare(runner, swap, task, seeds, adapters, intervals, output):
            self.assertEqual(intervals, [10])
            self.assertEqual(set(adapters), {"generated", "optimized"})
            expected = probe.SEED_BASE + (1 if task["id"] == "cube" else 2) * probe.SEED_STRIDE
            self.assertEqual(seeds, [expected, expected + 1])
            trials = []
            for method, path in adapters.items():
                swap.load(path)
                moved = runner.policy.input.weight.abs().sum().item() > 0
                swap.restore()
                self.assertEqual(moved, method == "optimized")
                trials.extend(dict(method=method, seed=seed, success=moved, both_jaws_contact=moved,
                                   grasped_lift_3cm=moved, peak_lift_mm=35., horizontal_error_mm=3.,
                                   vertical_error_mm=-2.) for seed in seeds)
            return trials

        output = self.root / "probe"
        argv = ["grasp_probe", self.accepted, self.root, self.checkpoint, output, "--profile", self.profile,
                "--task", "cube", "ball", "--normal-root", self.root / "dense", "--starts", "2",
                "--actions-per-observation", "10", "--noise-draws", "2", "--steps", "3"]
        with patch.object(sys, "argv", list(map(str, argv))), redirect_stdout(StringIO()), \
                patch.object(probe, "SO101Policy", return_value=self.runner), \
                patch.object(grasp_behavior, "predict", side_effect=predict), \
                patch.object(probe, "compare_task", side_effect=compare):
            probe.main()
        summary = json.loads((output / "summary.json").read_text())
        self.assertEqual(summary["totals"]["generated"]["successes"], 0)
        self.assertEqual(summary["totals"]["optimized"]["successes"], 4)
        for name, sign in (("cube", 1), ("ball", -1)):
            saved = torch.load(output / f"{name}.pt", weights_only=True)
            self.assertEqual(saved["generated"].abs().sum(), 0)
            self.assertTrue((sign * saved["optimized"] > 0).all())
            record = summary["training"][name]
            self.assertLess(record["after_mse_rad2"], record["before_mse_rad2"])
            self.assertTrue(all(3 in batch["rows"] for batch in record["batches"]))
        self.assertEqual(digest(self.checkpoint), original_hash)
        self.assertIsNone(self.runner.policy.input.weight.grad)
        self.assertEqual(self.runner.policy.input.weight.abs().sum(), 0)


if __name__ == "__main__":
    unittest.main()
