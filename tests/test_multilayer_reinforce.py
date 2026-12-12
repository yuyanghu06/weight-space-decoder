"""Check reward training on a small CPU generator with deterministic simulator outcomes."""

from contextlib import nullcontext, redirect_stdout
from io import StringIO
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from weight_space_decoder import multilayer_generator as generator
from weight_space_decoder import multilayer_reinforce as reinforce
from weight_space_decoder.adapters import AdapterSchema, LayerSpec, load_adapter, save_adapter
from weight_space_decoder.multilayer_evaluate import verify_export
from weight_space_decoder.policy import Profile
from weight_space_decoder.smolvla import BASE_MODEL, BASE_REVISION


def checkpoint(path):
    return torch.load(path, map_location="cpu", weights_only=True)


class Scene:
    def __init__(self, task, seed):
        self.task, self.seed = task, seed

    def reset_episode(self, seed):
        self.seed = seed


class PolicyLossTests(unittest.TestCase):
    def test_raw_rewards_have_signed_unscaled_gradients(self):
        # Non-antithetic draws distinguish signed rewards from centered ones.
        mean = torch.tensor([.75, -.25], requires_grad=True)
        offsets = torch.tensor([[.25, 0.], [0., .5]])
        rewards = torch.tensor([1., -.3])
        loss = reinforce.policy_loss(mean, mean + offsets, rewards, sigma=.5)
        loss.backward()
        expected = -(rewards[:, None] * offsets).mean(0) / .5**2
        torch.testing.assert_close(mean.grad, expected)

    def test_each_family_cycles_through_its_admitted_settings(self):
        families = [[i, i + 6, i + 12] for i in range(6)]
        schedule = [reinforce.scheduled_index(families, step, 17) for step in range(1, 19)]
        for i, family in enumerate(families):
            self.assertCountEqual(schedule[i::6], family)


class TrainingFixture(unittest.TestCase):
    def setUp(self):
        self.enterContext(redirect_stdout(StringIO()))
        self.enterContext(torch.random.fork_rng(devices=[]))
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.accepted = self.root / "accepted.jsonl"
        self.capabilities = self.root / "capabilities.jsonl"
        self.vectors = self.root / "vectors.pt"
        self.profile = self.root / "profile.json"
        Profile(("wrist",), "radians", [0] * 6, [1] * 6, [0] * 6, [1] * 6).save(self.profile)
        groups = ("grasp", "tool-use", "place-in-container", "place-on-target", "color-to-box", "food-and-drink")
        self.tasks = [
            dict(id=f"{split}-{i}", split=split, group=group, command=f"Move {i}.",
                 capability_description=f"Handle {split} task {i}.", destination="hold" if i == 0 else "box")
            for split in ("val", "train", "test") for i, group in enumerate(groups)
        ]
        admitted = [task for task in self.tasks if task["split"] == "train"]
        self.tasks.append(dict(admitted[0], id="not-admitted", capability_description="Other task."))
        self.capabilities.write_text("".join(json.dumps(t) + "\n" for t in self.tasks))
        keys = [(t["id"], t["capability_description"]) for t in self.tasks]
        rng = torch.Generator().manual_seed(314)
        torch.save({"keys": keys, "vectors": torch.randn(len(keys), 5, generator=rng)}, self.vectors)

        # Tiny real rank-32 teacher files exercise the admission, basis and export code.
        names = [f"block.{i}" for i in range(37)] + [generator.HEAD]
        self.schema = AdapterSchema(BASE_MODEL, BASE_REVISION, tuple(LayerSpec(n, 32, 32, 32) for n in names))
        with self.accepted.open("w") as log:
            for task in admitted:
                path = self.root / f"{task['id']}.safetensors"
                factors = {n: (torch.eye(32), torch.randn(32, 32, generator=rng)) for n in names}
                save_adapter(path, factors, schema=self.schema)
                print(json.dumps(dict(task, successes=4, trials=5, adapter=path.name,
                                      adapter_sha256=generator.digest(path))), file=log)
        self.parent = self.root / "generator" / "epoch-0002.pt"
        self.output = self.parent.with_name("reinforced.pt")
        self.starts = []
        self.tie = False
        runner = SimpleNamespace(policy=torch.nn.Identity())
        self.enterContext(patch.object(reinforce, "SO101Policy", return_value=runner))
        self.enterContext(patch.object(reinforce, "FullAdapterSwap"))
        self.enterContext(patch.object(reinforce, "SyntheticScene", side_effect=lambda t, s: nullcontext(Scene(t, s))))
        self.enterContext(patch.object(reinforce, "play", side_effect=self.simulate))
        self.decode = self.enterContext(patch.object(reinforce, "decode", wraps=generator.decode))

    def simulate(self, runner, task, scenes, *, frames):
        self.assertEqual(frames, 150)
        self.assertEqual(task["split"], "train")
        self.assertTrue(all(scene.task == task for scene in scenes))
        seeds = [scene.seed for scene in scenes]
        for scene in scenes:
            scene.seed = None  # The opposite draw must explicitly reset the scene.
        success = self.tie or len(self.starts) % 2 == 0
        self.starts.append((task["id"], seeds))
        metrics = dict(frames=frames, success=success, object_xyz_m=[0., 0., 0.], start_xyz_m=[0., 0., 0.],
                       goal_xy_m=[.1, .1], both_jaws_contact=True, peak_lift_m=.015, hold_seconds=0.,
                       settled_seconds=0., grasped_lift_3cm=False)
        return [dict(seed=seed, metrics=metrics, clipped_joint_values=0,
                     targets_rad=[[0.] * 6] * frames, states_rad=[[0.] * 6] * frames,
                     object_xyz=[[0.] * 3] * frames) for seed in seeds]

    def train(self, steps, *, output=None, **kwargs):
        reinforce.run(self.parent, self.accepted, self.capabilities, self.vectors, output or self.output,
                      steps=steps, profile=self.profile, **kwargs)

    def text(self, saved, name):
        tasks, text = generator.read_inputs(self.capabilities, self.vectors)
        index = next(i for i, task in enumerate(tasks) if task["id"] == name)
        return text[index] * math.sqrt(saved["text_width"])

    @torch.no_grad()
    def scores(self, saved, name):
        model = generator.network_from_checkpoint(saved, "cpu").eval()
        plan = model(self.text(saved, name))
        return model.decode_plan(plan) if saved.get("size") == "billion" else plan

    def check_export(self, path):
        export = self.root / f"export-{path.stem}"
        generator.export(path, self.capabilities, self.vectors, export, "val", "cpu")
        validation = [(i, row) for i, row in enumerate(self.tasks) if row["split"] == "val"]
        metadata, _ = verify_export(export, "val", validation)
        self.assertEqual(metadata["checkpoint_sha256"], generator.digest(path))
        expected = generator.decode(self.scores(checkpoint(path), "val-0"), self.schema,
                                    sorted((path.parent / "space").glob("*.safetensors")))
        actual = load_adapter(export / "correct" / "val-0.safetensors", self.schema)
        torch.testing.assert_close(actual, expected)
        return actual


class RewardTrainingTests(TrainingFixture):
    def setUp(self):
        super().setUp()
        generator.train(self.accepted, self.capabilities, self.vectors, self.parent.parent, [2], 3, "cpu", 17)

    def test_paired_samples_train_on_only_admitted_tasks_and_export_without_noise(self):
        original = generator.digest(self.parent)
        parent = checkpoint(self.parent)
        self.train(1)
        first = checkpoint(self.output)
        name = self.starts[0][0]
        plus, minus = [call.args[0] for call in self.decode.call_args_list]
        initial = self.scores(parent, name)
        direction = torch.randn(initial.shape, generator=torch.Generator().manual_seed(17))
        torch.testing.assert_close(plus, initial + .5 * direction)
        torch.testing.assert_close(minus, initial - .5 * direction)
        self.assertGreater(torch.dot(self.scores(first, name) - initial, plus - minus).item(), 0)
        self.assertFalse(torch.equal(first["state"]["2.weight"], parent["state"]["2.weight"]))
        self.train(6)
        trained = checkpoint(self.output)
        self.assertEqual(trained["rl_step"], 6)
        self.assertEqual(generator.digest(self.parent), original)
        self.assertEqual(trained["space_sha256"], parent["space_sha256"])
        self.assertEqual(len(self.starts), 12)
        self.assertEqual({name for name, _ in self.starts}, set(parent["train_ids"]))
        groups = sorted({t["group"] for t in self.tasks})
        for i in range(6):
            plus_start, minus_start = self.starts[2 * i:2 * i + 2]
            self.assertEqual(plus_start, minus_start)
            self.assertEqual(plus_start[1], [60_000_000 + i * 100 + j for j in range(2)])
            log = self.output.with_suffix(".rollouts") / f"step-{i + 1:06d}.json"
            record = json.loads(log.read_text())
            self.assertEqual((record["id"], record["seeds"]), plus_start)
            self.assertEqual(record["group"], groups[i])
            self.assertEqual(generator.digest(log), trained["rl_evidence_sha256"][i])
            self.assertEqual([t["reward"] for t in record["plus"]["trials"]], [1., 1.])
            for trial in record["minus"]["trials"]:
                self.assertAlmostEqual(trial["reward"], -.82)

        self.check_export(self.output)

    def test_resume_reproduces_uninterrupted_optimizer_and_draws(self):
        self.train(1)
        self.train(3)
        resumed = checkpoint(self.output)
        fresh = self.output.with_name("fresh.pt")
        self.train(3, output=fresh)
        direct = checkpoint(fresh)
        self.assertEqual(self.starts[:6], self.starts[6:])
        for key in ("state", "rl_optimizer"):
            torch.testing.assert_close(resumed[key], direct[key], rtol=0, atol=0)
        self.train(3)
        self.assertEqual(len(self.starts), 12)

    def test_tied_rewards_preserve_weights_and_optimizer_momentum(self):
        self.train(1)
        before = checkpoint(self.output)
        self.assertTrue(before["rl_optimizer"]["state"])
        self.tie = True
        self.train(2)
        after = checkpoint(self.output)
        self.assertEqual(after["rl_step"], 2)
        for key in ("state", "rl_optimizer"):
            torch.testing.assert_close(before[key], after[key], rtol=0, atol=0)

    def test_resume_rejects_changed_settings_and_training_ids(self):
        self.train(1)
        with self.assertRaisesRegex(ValueError, "training inputs or settings"):
            self.train(2, sigma=.1)
        altered = checkpoint(self.output)
        altered["train_ids"][0] = "val-0"
        torch.save(altered, self.output)
        with self.assertRaisesRegex(ValueError, "training inputs or settings"):
            self.train(2)
        self.assertEqual(len(self.starts), 2)

    def test_changed_parent_rejected_before_resume(self):
        self.train(1)
        before = generator.digest(self.output)
        parent = checkpoint(self.parent)
        parent["state"]["2.bias"] += 1
        torch.save(parent, self.parent)
        with self.assertRaises(ValueError):
            self.train(2)
        self.assertEqual(len(self.starts), 2)
        self.assertEqual(generator.digest(self.output), before)

    def test_reuse_completed_pair_after_interruption_and_detect_edits(self):
        with patch.object(reinforce, "save_checkpoint", side_effect=OSError("interrupted")):
            with self.assertRaisesRegex(OSError, "interrupted"):
                self.train(1)
        self.assertFalse(self.output.exists())
        log = self.output.with_suffix(".rollouts") / "step-000001.json"
        original = log.read_bytes()
        edited = json.loads(original)
        edited["minus"]["trials"][0]["reward"] = 1.0
        log.write_text(json.dumps(edited))
        with self.assertRaisesRegex(ValueError, "rewards"):
            self.train(1)
        log.write_bytes(original)
        self.train(1)
        before = generator.digest(self.output)
        log.write_text(json.dumps(edited))
        with self.assertRaisesRegex(ValueError, "evidence"):
            self.train(2)
        self.assertEqual(generator.digest(self.output), before)
        self.assertEqual(len(self.starts), 2)

    def test_reject_held_out_teacher_even_if_parent_manifest_hash_agrees(self):
        admitted = list(map(json.loads, self.accepted.read_text().splitlines()))
        parent = checkpoint(self.parent)
        for split in ("val", "test"):
            with self.subTest(split=split):
                held_out = next(t for t in self.tasks if t["split"] == split)
                admitted[0].update(held_out)
                self.accepted.write_text("".join(json.dumps(row) + "\n" for row in admitted))
                parent["hashes"]["accepted"] = generator.digest(self.accepted)
                torch.save(parent, self.parent)
                with self.assertRaisesRegex(ValueError, "training task"):
                    self.train(1)
                self.assertFalse(self.output.exists())
                self.assertEqual(self.starts, [])


class BillionPipelineTests(TrainingFixture):
    def setUp(self):
        super().setUp()
        # Exercise the same CLI and model, shrinking only the dense text stack.
        self.enterContext(patch.dict(generator.BILLION, hidden=32, expansion=64, depth=2, condition_width=16))
        self.original = self.root / "tasks.jsonl"
        self.hints = self.root / "text.pt"
        original = [dict(task, capability_description=f"Detailed hint for {task['id']}.") for task in self.tasks]
        self.original.write_text("".join(json.dumps(t) + "\n" for t in original))
        hint_keys = [(t["id"], t["capability_description"]) for t in original]
        hints = checkpoint(self.vectors)["vectors"].roll(1, dims=1)
        torch.save({"keys": hint_keys, "vectors": hints}, self.hints)

    def fit(self):
        args = ["multilayer_generator", "train", str(self.accepted), str(self.capabilities),
                str(self.vectors), str(self.parent.parent), "--device", "cpu", "--size", "billion",
                "--epochs", "2", "--width", "3", "--warm", "2", "--encoder-steps", "2",
                "--hints", str(self.hints)]
        with patch.object(sys, "argv", args), patch.object(torch, "set_num_threads"):
            generator.main()

    def test_mismatched_hint_task_rejected_before_pretraining(self):
        rows = list(map(json.loads, self.original.read_text().splitlines()))
        next(row for row in rows if row["id"] == "train-0")["split"] = "test"
        self.original.write_text("".join(json.dumps(row) + "\n" for row in rows))
        with self.assertRaisesRegex(ValueError, "Hints must match"):
            self.fit()
        self.assertFalse(self.parent.exists())

    def test_admitted_warmup_joint_training_plan_rewards_and_reexport(self):
        warmup = generator.warmup
        tracked = ("conditioner.input.weight", "planner.noisy.weight", "decoder.head", "score_weight")
        warmed = {}
        texts = []

        def observe(model, *args, **kwargs):
            initial = {name: model.get_parameter(name).detach().clone() for name in tracked}
            with patch.object(model, "warm_objectives", wraps=model.warm_objectives) as objective:
                stats = warmup(model, *args, **kwargs)
                texts.extend(call.args[0] for call in objective.call_args_list)
            for name in tracked:
                warmed[name] = model.get_parameter(name).detach().clone()
                self.assertFalse(torch.equal(initial[name], warmed[name]), name)
            return stats

        with patch.object(generator, "warmup", side_effect=observe):
            self.fit()
        parent = checkpoint(self.parent)
        self.assertEqual(parent["size"], "billion")
        self.assertEqual(parent["hashes"]["hints"], generator.digest(self.hints))
        self.assertEqual(parent["warm"], 2)
        stats = parent["warm_stats"]
        self.assertEqual(stats["encoder_steps"], 2)
        self.assertTrue(math.isfinite(stats["encoder_loss"]))
        self.assertEqual([entry["phase"] for entry in stats["curve"]], ["hinted", "plain"])
        indices = [i for i, t in enumerate(self.tasks) if t["id"] in parent["train_ids"]]
        self.assertEqual(len(indices), 6)
        for actual, source in zip(texts, (self.hints, self.vectors), strict=True):
            raw = checkpoint(source)["vectors"][indices]
            torch.testing.assert_close(actual, torch.nn.functional.normalize(raw) * math.sqrt(5))
        self.assertTrue(math.isfinite(parent["train_reconstruction_loss"]))
        for name in tracked:
            self.assertFalse(torch.equal(warmed[name], parent["state"][name]), name)
        before = self.check_export(self.parent)
        self.train(1, tasks=self.original)
        after = self.check_export(self.output)
        self.assertFalse(torch.equal(before[generator.HEAD][1], after[generator.HEAD][1]))

        trained = checkpoint(self.output)
        self.assertEqual(trained["rl_save_every"], 12)
        self.assertEqual(trained["rl_optimizer"]["state"], {})
        self.assertEqual(trained["rl_optimization"], dict(name="sgd", momentum=0., lr=.001,
                                                          max_grad_norm=1., parameter_dtype="float32"))
        for name in ("conditioner.input.weight", "planner.noisy.weight"):
            self.assertFalse(torch.equal(parent["state"][name], trained["state"][name]), name)
        for name, value in parent["state"].items():
            if not name.startswith(("conditioner.", "planner.")):
                self.assertTrue(torch.equal(value, trained["state"][name]), name)
        model = generator.network_from_checkpoint(parent, "cpu").eval()
        self.assertEqual(parent["parameter_count"], sum(p.numel() for p in model.parameters()))
        self.assertEqual(parent["parameter_count"], parent["trainable_parameters"])
        plan = model.sample_plan(self.text(parent, self.starts[0][0])).detach()
        offset = .5 * torch.randn(32, generator=torch.Generator().manual_seed(17))
        expected = model.decode_plan(torch.stack((plan + offset, plan - offset)))
        actual = torch.stack([call.args[0] for call in self.decode.call_args_list])
        torch.testing.assert_close(actual, expected)

    def test_incomplete_save_interval_reuses_receipts_and_reproduces_parameters(self):
        self.fit()
        save = reinforce.save_checkpoint
        steps = []

        def interrupt(path, state):
            steps.append(state["rl_step"])
            if state["rl_step"] == 3:
                raise OSError("interrupted")
            save(path, state)

        with patch.object(reinforce, "save_checkpoint", side_effect=interrupt):
            with self.assertRaisesRegex(OSError, "interrupted"):
                self.train(3, save_every=2)
        self.assertEqual(steps, [2, 3])
        self.assertEqual(checkpoint(self.output)["rl_step"], 2)
        self.assertEqual(len(self.starts), 6)
        self.train(3, save_every=2)
        self.assertEqual(len(self.starts), 6)
        fresh = self.output.with_name("fresh.pt")
        self.train(3, output=fresh)
        torch.testing.assert_close(checkpoint(self.output)["state"], checkpoint(fresh)["state"],
                                   rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
