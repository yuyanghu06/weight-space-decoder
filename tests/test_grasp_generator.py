"""Exercise imitation with a tiny real generator, local demonstrations and a toy action policy."""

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
import torch
from torch import nn

from weight_space_decoder import grasp_behavior, grasp_generator as imitation, multilayer_generator as generator
from weight_space_decoder.adapters import AdapterSchema, LayerSpec, save_adapter
from weight_space_decoder.policy import Profile
from weight_space_decoder.smolvla import BASE_MODEL, BASE_REVISION


class LossTests(unittest.TestCase):
    def test_per_task_gram_and_action_gradients_match_dense_joint_loss(self):
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.manual_seed(17)
        parameter = torch.randn(3, 2, dtype=torch.double, requires_grad=True)
        scores = parameter.tanh()
        a = torch.tensor([[1., 2., -.5], [1., -3., .5]], dtype=torch.double)
        teacher = {"block": (a, torch.zeros_like(scores)), generator.HEAD: (a * 2, torch.ones_like(scores))}
        variances = {"block": 5., generator.HEAD: 9., "constant": 0.}

        def decode(s):
            return {"block": (a, s), generator.HEAD: (s.T, s * 2), "constant": (a, s * 100)}

        def action(s, *args, **kwargs):
            return (s - .2).square().mean()

        dense = ((scores @ a).square().sum() / 5 +
                 (2 * scores @ scores.T - torch.ones_like(scores) @ (2 * a)).square().sum() / 9) * 3
        expected = dense + 40 * action(scores)
        w, = torch.autograd.grad(dense, scores, retain_graph=True)
        a_grad, = torch.autograd.grad(40 * action(scores), scores)
        gradient, = torch.autograd.grad(expected, parameter, retain_graph=True)
        with patch.object(imitation, "behavior_loss", side_effect=action):
            metrics = imitation.backward(scores, decode, teacher, variances, 6, None, None, None,
                                         actions_per_observation=10, focus=2., behavior_weight=40.)
        self.assertAlmostEqual(metrics["loss"], expected.item())
        self.assertAlmostEqual(metrics["weight_loss"], dense.item())
        self.assertAlmostEqual(metrics["weighted_action_to_weight_grad_ratio"], float(a_grad.norm() / w.norm()))
        cosine = nn.functional.cosine_similarity(w.flatten(), a_grad.flatten(), dim=0)
        self.assertAlmostEqual(metrics["score_grad_cosine"], cosine.item())
        torch.testing.assert_close(parameter.grad, gradient)

    def test_zero_weight_gradient_has_no_direction_or_ratio(self):
        scores = torch.ones(1, 1, requires_grad=True)
        teacher = {"block": (torch.ones_like(scores), scores.detach())}
        with patch.object(imitation, "behavior_loss", return_value=scores.sum()):
            metrics = imitation.backward(scores, lambda s: {"block": (torch.ones_like(s), s)}, teacher,
                                         {"block": 1.}, 1, None, None, None,
                                         actions_per_observation=50, focus=2., behavior_weight=3.)
        self.assertIsNone(metrics["score_grad_cosine"])
        self.assertIsNone(metrics["weighted_action_to_weight_grad_ratio"])
        self.assertEqual(scores.grad.item(), 3.)

    def test_full_plan_and_refresh_have_independent_gradients_and_equal_anchor_weight(self):
        scores = torch.tensor([[1.], [2.]], requires_grad=True)
        teacher = {"block": (torch.ones(1, 1), scores.detach())}
        anchors = [SimpleNamespace(rows=torch.tensor(rows)) for rows in ([0, 1], [2])]

        def movement(s, basis, runner, task, batch, *, actions_per_observation, focus):
            if actions_per_observation == 10:
                return s[0, 0].square()
            self.assertEqual(actions_per_observation, 50)
            return s[1, 0].square() * (1 + batch.rows.float()).mean()

        with patch.object(imitation, "behavior_loss", side_effect=movement):
            result = imitation.backward(
                scores, lambda s: {"block": (torch.ones(1, 1), s)}, teacher, {"block": 1.}, 1,
                None, None, None, actions_per_observation=10, focus=2., behavior_weight=3.,
                anchors=anchors, anchor_weight=.5,
            )
        self.assertEqual(result["refreshed_mse_rad2"], 1.)
        self.assertEqual(result["anchor_mse_rad2"], 8.)
        self.assertEqual(result["loss"], 15.)
        torch.testing.assert_close(scores.grad, torch.tensor([[6.], [12.]]))

    def test_anchor_batches_match_original_jaw_trajectory_at_every_eligible_frame(self):
        frames = np.arange(0, 150, 10)
        wrist = np.zeros((len(frames), 256, 256, 3), np.uint8)
        wrist[:, 0, 0, 0] = frames
        targets = np.zeros((150, 6), np.float32)
        targets[:, 5] = np.arange(150) / 200
        with TemporaryDirectory() as root:
            episode = Path(root) / "episode.npz"
            for recovery in (False, True):
                extra = dict(recovery_frame=50) if recovery else dict(wrist=wrist[::5])
                np.savez_compressed(episode, success=True, seed=17, states_rad=targets,
                                    targets_rad=targets, wrist_dense=wrist, wrist_dense_frames=frames, **extra)
                batch = imitation.load_batch(episode, actions_per_observation=10, view_count=1)
                anchors = imitation.anchor_batches(episode, batch, seed=17, noise_draws=2)
                first = 50 if recovery else 0
                for frame, part in zip(range(first, 150, 50), anchors, strict=True):
                    self.assertEqual(part.rows.tolist(), [frame // 50])
                    self.assertEqual(part.images[0, 0, 0, 0], frame)
                    self.assertEqual(part.noise.shape, (1, 2, 50, 32))
                    torch.testing.assert_close(part.targets[0, :, 5], torch.from_numpy(targets[frame:frame + 50, 5]))

    def test_anchor_supervision_rejects_fifty_action_control(self):
        with self.assertRaisesRegex(ValueError, "anchor weight"):
            imitation.run(None, None, None, None, profile=None, scratch=None, anchor_weight=1.)

    def test_partial_pilot_needs_admitted_recordings_in_every_family(self):
        tasks = [dict(id=str(i)) for i in range(7)]
        groups = {str(i): [i] for i in range(6)}
        groups["0"].append(6)
        with TemporaryDirectory() as temp:
            for i in range(6):
                root = Path(temp) / str(i)
                root.mkdir()
                (root / "x.npz").touch()
            families, recordings = imitation.demonstrations(tasks, groups, Path(temp), None)
            self.assertEqual(families, [[i] for i in range(6)])
            self.assertNotIn(6, recordings)
            with self.assertRaisesRegex(ValueError, "No eligible training"):
                imitation.demonstrations(tasks, groups, Path(temp), Path(temp) / "missing")


class ImitationTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(redirect_stdout(StringIO()))
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.manual_seed(22)
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.accepted = self.root / "accepted.jsonl"
        self.profile = self.root / "profile.json"
        profile = Profile(("wrist",), "radians", [0] * 6, [1] * 6, [0] * 6, [1] * 6)
        profile.save(self.profile)
        tasks = [dict(id=f"{split}-{i}", split=split, group=str(i), command=f"Move {i}.",
                      capability_description=f"Pick up item {i} in {split}.")
                 for split in ("val", "train", "test") for i in range(6)]
        for plain, name, vectors in ((False, "tasks", "text"), (True, "capabilities", "capabilities")):
            descriptions = tasks if plain else [
                dict(t, capability_description="Hint " + t["id"]) for t in tasks
            ]
            (self.root / f"{name}.jsonl").write_text("".join(json.dumps(t) + "\n" for t in descriptions))
            keys = [(t["id"], t["capability_description"]) for t in descriptions]
            torch.save(dict(keys=keys, vectors=torch.randn(18, 5)), self.root / f"{vectors}.pt")

        names = [f"block.{i}" for i in range(37)] + [generator.HEAD]
        schema = AdapterSchema(BASE_MODEL, BASE_REVISION, tuple(LayerSpec(n, 32, 32, 32) for n in names))
        wrist = np.zeros((15, 256, 256, 3), np.uint8)
        states = np.zeros((150, 6), np.float32)
        with self.accepted.open("w") as file:
            for i, task in enumerate(tasks[6:12]):
                path = self.root / f"{i}.safetensors"
                factors = {n: (torch.eye(32), .01 * torch.randn(32, 32)) for n in names}
                save_adapter(path, factors, schema=schema)
                print(json.dumps(dict(task, successes=4, trials=5, adapter=path.name,
                                      adapter_sha256=generator.digest(path))), file=file)
                for root in ("episodes", "recovery"):
                    directory = self.root / root / task["id"]
                    directory.mkdir(parents=True)
                    extra = dict(recovery_frame=50) if root == "recovery" else {}
                    np.savez_compressed(directory / "0.npz", success=True, seed=10 + i,
                                        states_rad=states, targets_rad=states + .2, wrist=wrist[::5],
                                        wrist_dense=wrist, wrist_dense_frames=np.arange(0, 150, 10), **extra)
        self.parent = self.root / "generator" / "epoch-0001.pt"
        self.output = self.parent.with_name("imitation.pt")
        policy = nn.Module()
        policy.block = nn.ModuleList(nn.Linear(32, 32) for _ in range(37))
        policy.model = nn.Module()
        policy.model.action_out_proj = nn.Linear(32, 32)
        policy.config = SimpleNamespace(num_steps=1)
        self.policy = policy
        self.runner = SimpleNamespace(policy=policy, profile=profile)
        self.enterContext(patch.object(imitation, "SO101Policy", return_value=self.runner))
        self.enterContext(patch.object(grasp_behavior, "predict", side_effect=self.predict))
        self.enterContext(patch.dict(generator.BILLION, hidden=16, expansion=32, depth=1, condition_width=16))

    def predict(self, runner, command, states, images, noise):
        self.assertIn(command, [f"Move {i}." for i in range(6)])
        return runner.policy.model.action_out_proj(runner.policy.block[0](noise).tanh())[..., :6]

    def exercise(self, cadence, successes, width=None):
        generator.train(self.accepted, self.root / "capabilities.jsonl", self.root / "capabilities.pt",
                        self.parent.parent, [1], 3, "cpu", 17, size="billion", hints=self.root / "text.pt",
                        warm=2, encoder_steps=2, decoder_width=width)
        checksum = generator.digest(self.parent)
        policy_before = {k: v.clone() for k, v in self.policy.state_dict().items()}
        outcomes = iter(successes)

        def validate(validator, scores, schema, space, runner, swap):
            self.assertEqual(validator.observation_options.get("actions_per_observation", 50), cadence)
            self.assertTrue(all(task["split"] == "val" for _, task in validator.settings))
            self.assertEqual(len(scores), 6)
            count = next(outcomes)
            return [dict(metrics=dict(success=i < count), reward=1. if i < count else -.5) for i in range(18)]

        kwargs = dict(normal_root=self.root / "episodes", recovery_root=self.root / "recovery") if width else {}
        with patch.object(imitation.Validation, "_rollout", validate):
            summary = imitation.run(self.accepted, self.root, self.parent, self.output,
                                    profile=self.profile, scratch=self.root, check_every=6, patience=1,
                                    actions_per_observation=cadence, **kwargs)
        self.assertEqual(summary["stop_reason"], "plateau")
        self.assertEqual(summary, json.loads(self.output.with_suffix(".json").read_text()))
        self.assertEqual(generator.digest(self.parent), checksum)
        self.assertEqual([r["id"] for r in summary["steps"][:6]], [f"train-{i}" for i in range(6)])
        for row in summary["steps"]:
            self.assertGreater(row["weight_score_grad_norm"], 0)
            self.assertGreater(row["action_score_grad_norm"], 0)
            self.assertAlmostEqual(row["loss"], row["weight_loss"] + 40 * row["action_mse_rad2"])
        for name, value in self.policy.named_parameters():
            self.assertIsNone(value.grad)
            torch.testing.assert_close(value, policy_before[name])
        return summary

    def test_legacy_prefers_parent_over_a_worse_candidate(self):
        summary = self.exercise(50, [3, 2])
        self.assertEqual(summary["best_step"], 0)
        self.assertFalse(summary["grasp_views"])
        self.assertEqual(summary["noise_draws"], 1)
        self.assertEqual(summary["plan_retention"], 0.)
        self.assertFalse(summary["retain_gripper"])
        self.assertEqual(summary["anchor_weight"], 0.)
        self.assertTrue(all(not step["anchor_rows"] for step in summary["steps"]))
        self.assertEqual(generator.digest(self.output), generator.digest(self.parent))

    def test_wide_training_uses_corrections_and_keeps_best_checkpoint(self):
        summary = self.exercise(10, [1, 3, 2], width=32)
        self.assertEqual(summary["best_step"], 6)
        self.assertEqual(sum(row["recovery"] for row in summary["steps"]), 6)
        saved = torch.load(self.output, weights_only=True)
        self.assertEqual(saved["behavior_step"], 6)
        old = torch.load(self.parent, weights_only=True)
        for key in ("conditioner.input.weight", "planner.noisy.weight", "score_weight"):
            self.assertFalse(torch.equal(old["state"][key], saved["state"][key]), key)
        generator.network_from_checkpoint(saved, "cpu")

    def test_cli_continues_selected_imitation_with_new_sampling_and_saves_history(self):
        self.exercise(10, [1, 3, 2], width=32)
        # Earlier selected checkpoints predate the history and sampling switches.
        prior = torch.load(self.output, weights_only=True)
        del prior["behavior_history"]
        for key in ("grasp_views", "noise_draws", "parent_name", "fresh_optimizer"):
            del prior["behavior_config"][key]
        torch.save(prior, self.output)
        checksum = generator.digest(self.output)
        previous = generator.network_from_checkpoint(prior, "cpu").eval()
        outcomes = iter([3, 4, 2])
        compared = []

        def validate(validator, scores, schema, space, runner, swap):
            self.assertEqual(validator.observation_options,
                             dict(actions_per_observation=10, plan_retention=.75, retain_gripper=True))
            if not compared:
                torch.testing.assert_close(scores, previous.decode_plan(previous(validator.text)))
            count = next(outcomes)
            compared.append(count)
            return [dict(metrics=dict(success=i < count), reward=1. if i < count else -.5) for i in range(18)]

        child = self.output.with_name("grasp.pt")
        argv = ["grasp_generator", self.accepted, self.root, self.output, child, "--profile", self.profile,
                "--scratch", self.root, "--normal-root", self.root / "episodes",
                "--recovery-root", self.root / "recovery", "--actions-per-observation", "10",
                "--plan-retention", ".75", "--retain-gripper", "--anchor-weight", ".5",
                "--grasp-views", "--noise-draws", "2", "--view-count", "2", "--behavior-weight", "2.5",
                "--check-every", "6", "--patience", "1", "--seed", "23"]
        with patch.object(sys, "argv", list(map(str, argv))), patch.object(imitation.Validation, "_rollout", validate):
            imitation.main()
        self.assertEqual(generator.digest(self.output), checksum)
        saved = torch.load(child, weights_only=True)
        self.assertEqual(saved["behavior_step"], 6)
        self.assertEqual(saved["behavior_history"], [
            dict(sha256=checksum, step=6, config=prior["behavior_config"]),
        ])
        self.assertEqual(saved["behavior_config"]["parent_sha256"], checksum)
        self.assertTrue(saved["behavior_config"]["grasp_views"])
        self.assertEqual(saved["behavior_config"]["noise_draws"], 2)
        self.assertEqual(saved["behavior_config"]["plan_retention"], .75)
        self.assertTrue(saved["behavior_config"]["retain_gripper"])
        self.assertEqual(saved["behavior_config"]["anchor_weight"], .5)
        summary = json.loads(child.with_suffix(".json").read_text())
        self.assertEqual(summary["behavior_history"], saved["behavior_history"])
        self.assertEqual(summary["best_step"], 6)
        for row in summary["steps"]:
            self.assertEqual(len(row["rows"]), 2)
            self.assertIn(7 if row["recovery"] else 3, row["rows"])
            self.assertEqual(row["anchor_rows"], [1, 2] if row["recovery"] else [0, 1, 2])
            self.assertAlmostEqual(row["action_mse_rad2"],
                                   row["refreshed_mse_rad2"] + .5 * row["anchor_mse_rad2"], places=6)
            self.assertAlmostEqual(row["weighted_action_to_weight_grad_ratio"],
                                   2.5 * row["action_score_grad_norm"] / row["weight_score_grad_norm"])
        for key in ("weighted_action_to_weight_grad_ratio", "score_grad_cosine",
                    "refreshed_mse_rad2", "anchor_mse_rad2"):
            self.assertAlmostEqual(summary["checks"][1][key], sum(r[key] for r in summary["steps"][:6]) / 6)


if __name__ == "__main__":
    unittest.main()
