"""Exercise the VLA writer on synthetic tensors. No robot or teacher archive is needed."""

import json
import unittest
from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch
from safetensors.torch import save

from weight_space_decoder import vla_encoder, vla_policy
from weight_space_decoder import vla_fit as fit
from weight_space_decoder import vla_generator as gen


def _text(prompts):
    return torch.stack(
        [
            torch.randn(
                vla_encoder.TEXT_WIDTH,
                generator=torch.Generator().manual_seed(ord(s[0])),
            )
            for s in prompts
        ]
    )


class GeneratorTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.manual_seed(105)
        self.folder = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(vla_encoder, "embed_prompts", _text))
        self.writer = gen.Generator(plan=32, hidden=12, width=12, decoder=16, rank=4)
        self.writer.channels.normal_()

    def test_full_size_and_schema(self):
        with torch.device("meta"):
            writer = gen.Generator(**gen.CONFIG)
        counts = writer.counts()
        self.assertEqual(counts["total"], 100_454_310)
        self.assertEqual(counts["reused"], 76_660_920)
        self.assertEqual(counts["trainable"], counts["total"])
        self.assertEqual(
            counts["generated"], sum(p.numel() for p in vla_policy.VLA().parameters())
        )
        self.assertEqual(
            tuple(k for layer in gen.LAYERS for k in layer), tuple(vla_policy.SHAPES)
        )

    def test_eight_denoising_steps_then_layer_feedback_and_end_to_end_gradients(self):
        model = self.writer
        vectors = _text(["hold", "lift"])
        with patch.object(
            model.planner, "denoise", wraps=model.planner.denoise
        ) as denoise:
            original = model(vectors)
        self.assertEqual(denoise.call_count, 8)
        for i, head in enumerate(model.decoder.heads[:-1]):
            with head.register_forward_hook(lambda mod, args, out: out + 0.1):
                altered = model(vectors)
            end = sum(gen.SIZES[: i + 1])
            following = slice(end, end + gen.SIZES[i + 1])
            self.assertFalse(torch.equal(original[:, following], altered[:, following]))
        original[:, -gen.SIZES[-1] :].square().mean().backward()
        for key, p in model.named_parameters():
            self.assertIsNotNone(p.grad, key)
            self.assertTrue(torch.isfinite(p.grad).all() and p.grad.any(), key)

    def test_standalone_exports_and_reversible_generator_proposal(self):
        path = self.folder / "model.pt"
        self.writer.converged = True
        gen.save(self.writer, path)
        model = gen.load(path)
        self.assertTrue(model.converged)
        a, b = gen.generate(model, ["hold", "slide"])
        self.assertNotEqual(save(a), save(b))
        self.assertEqual(save(a), save(gen.generate(self.writer, ["hold"])[0]))
        state, channels = vla_policy.unpack(a)
        self.assertTrue(torch.equal(channels, self.writer.channels))
        self.assertTrue(torch.equal(gen.flatten(state), model(_text(["hold"]))[0]))
        model_path = self.folder / "one.safetensors"
        vla_policy.save(a, model_path)
        policy = vla_policy.Policy(
            [vla_policy.load(model_path)], _text(["system"]), _text(["hold"])
        )
        self.assertEqual(
            policy.step(torch.randn(1, 2, 64, vla_encoder.VISION_WIDTH)).shape, (1, 6)
        )
        trial = gen.propose(model, ["hold", "slide"], seed=7, scale=0.003)
        self.assertNotEqual(save(a), save(gen.generate(trial, ["hold"])[0]))
        self.assertEqual(save(a), save(gen.generate(model, ["hold"])[0]))
        changed = [
            k
            for k, t in trial.state_dict().items()
            if not torch.equal(t, model.state_dict()[k])
        ]
        self.assertEqual(changed, ["decoder.heads.7.0.weight"])

    def test_manifest_and_exact_rollout_comparison(self):
        manifest = self.folder / "verified.json"
        manifest.write_text("{}")
        with self.assertRaisesRegex(ValueError, "16 simulation-verified"):
            fit.verified_teachers(self.folder)
        verified = {}
        for i, group in enumerate(fit.FAMILIES):
            packed = gen.generate(self.writer, [chr(65 + i)])[0]
            data = save(packed)
            (self.folder / f"{group}.safetensors").write_bytes(data)
            verified[group] = sha256(data).hexdigest()
        manifest.write_text(json.dumps(verified))
        with self.assertRaisesRegex(
            ValueError, "lacks matching training and simulation"
        ):
            fit.verified_teachers(self.folder)
        self.enterContext(
            patch.object(fit.vla_validate, "accepted", lambda folder, g: verified[g])
        )
        digest = verified[group]
        (self.folder / f"{digest}.safetensors").write_bytes(data)
        row = {"group": group, "sha256": digest, "prompt": "a single prompt"}
        weights, channels, _ = fit.verified_teachers(self.folder)
        scores = fit.score_exports(
            self.folder,
            [row, row],
            weights=weights,
            channels=channels,
            units=self.writer.decoder.units,
        )
        self.assertEqual(len(scores), 1)
        self.assertEqual(scores[0]["mse"], 0.0)
        folder = self.folder / "test-220000-64"
        (self.folder / "policies").mkdir()
        folder.mkdir()
        for family, digest in verified.items():
            data = (self.folder / f"{family}.safetensors").read_bytes()
            (self.folder / "policies" / f"{digest}.safetensors").write_bytes(data)
        result = {
            "familiar": {
                "prompts": {g: g for g in fit.FAMILIES},
                "before_sha256": verified,
                "after_sha256": {**verified, "ball": verified["sort"]},
            }
        }
        source = self.folder / "supervised.pt"
        self.writer.converged = True
        # Simulate a scale learned with additional archived settings. Recomputing
        # it from only the broad teachers would give a different normalized MSE.
        self.writer.decoder.units.fill_(2)
        gen.save(self.writer, source)
        digest = sha256(source.read_bytes()).hexdigest()
        metadata = source.with_suffix(".json")
        (folder / "report.json").write_text(
            json.dumps({"source": digest, "results": result})
        )
        metadata.write_text(json.dumps({"sha256": digest, "teachers": {}}))
        with self.assertRaisesRegex(ValueError, "Broad teachers differ"):
            fit.score_rollouts(self.folder, folder, source)
        metadata.write_text(json.dumps({"sha256": digest, "teachers": verified}))
        with patch.object(gen, "load", wraps=gen.load) as load:
            fit.score_rollouts(self.folder, folder, source)
        self.assertEqual(load.call_count, 1)
        errors = json.loads((folder / "weight-errors.json").read_text())
        self.assertEqual(len(errors["familiar"]["after"]), 16)
        self.assertTrue(all(r["mse"] == 0 for r in errors["familiar"]["before"]))
        altered = errors["familiar"]["after"][0]
        self.assertGreater(altered["mse"], 0)
        self.assertEqual(altered["normalized_mse"], altered["mse"] / 4)
        source.write_bytes(b"modified supervised weights")
        with self.assertRaisesRegex(ValueError, "rollout source must match"):
            fit.score_rollouts(self.folder, folder, source)
        (self.folder / f"{group}.safetensors").write_bytes(b"new training run")
        with self.assertRaisesRegex(ValueError, "changed after simulation"):
            fit.verified_teachers(self.folder)

    def test_training_excludes_test_and_stops_only_after_two_reductions_and_stall(self):
        with patch.object(
            fit.vla_language, "prompts", wraps=fit.vla_language.prompts
        ) as prompts:
            descriptions = fit.descriptions()
            self.assertEqual(
                {call.args[1] for call in prompts.call_args_list}, {"train", "tune"}
            )
        self.assertTrue(all(len(row) >= 24 for row in descriptions["train"].values()))
        count = len(fit.FAMILIES)
        weights = torch.randn(count, sum(gen.SIZES))
        train = torch.randn(count, 2, vla_encoder.TEXT_WIDTH)
        tune = torch.randn(count, 1, vla_encoder.TEXT_WIDTH)
        targets, plans = fit.prepare(self.writer, train, weights, self.writer.channels)
        self.assertEqual(plans.shape, (count, 32))
        initial = self.writer(train[:, 0]).detach()
        log = StringIO()
        with (
            patch.object(fit, "evaluate", return_value={"normalized_mse": 0.5}),
            redirect_stdout(StringIO()),
        ):
            report = fit.optimize(
                self.writer,
                train,
                tune,
                weights,
                targets,
                plans,
                batch=32,
                patience=1,
                log=log,
            )
        self.assertEqual(report["reductions"], 2)
        self.assertEqual(report["epochs"], 3)
        self.assertTrue(self.writer.converged)
        self.assertTrue(torch.equal(initial, self.writer(train[:, 0])))
        self.assertEqual(len(log.getvalue().splitlines()), 4)
        self.assertEqual(
            set(fit.evaluate(self.writer, tune, weights)["by_behavior"]),
            set(fit.FAMILIES),
        )

    def test_archive_requires_verified_current_files_and_matching_projection(self):
        record = SimpleNamespace(id="setting", group="hold")
        self.enterContext(
            patch.object(fit.vla_archive, "records", return_value=[record])
        )
        with self.assertRaisesRegex(ValueError, "No simulation-verified archive"):
            fit.archive_teachers(self.folder, self.writer.channels)
        data = save(gen.generate(self.writer, ["hold"])[0])
        path = self.folder / "setting.safetensors"
        path.write_bytes(data)
        digest = sha256(data).hexdigest()
        with patch.object(fit.vla_archive_eval, "accepted", return_value=digest):
            with self.assertRaisesRegex(ValueError, "same frozen camera projection"):
                fit.archive_teachers(self.folder, self.writer.channels + 1)
            path.write_bytes(b"new file")
            with self.assertRaisesRegex(ValueError, "changed after simulation"):
                fit.archive_teachers(self.folder, self.writer.channels)

    def test_archived_weights_and_prompts_follow_accepted_order_alongside_broad_teachers(
        self,
    ):
        from weight_space_decoder import vla_archive_language

        records = [
            SimpleNamespace(group="box", id=name)
            for name in ("zeta", "failed", "alpha")
        ]
        self.enterContext(
            patch.object(fit.vla_archive, "records", return_value=records)
        )
        hashes, expected = {}, []
        for record in (records[0], records[2]):
            packed = gen.generate(self.writer, [record.id])[0]
            data = save(packed)
            (self.folder / f"{record.id}.safetensors").write_bytes(data)
            hashes[record.id] = sha256(data).hexdigest()
            expected.append(gen.flatten(packed))
        self.enterContext(
            patch.object(
                fit.vla_archive_eval,
                "accepted",
                lambda folder, record: hashes.get(record.id),
            )
        )
        broad = torch.randn(len(fit.FAMILIES), sum(gen.SIZES))
        self.enterContext(
            patch.object(
                fit, "verified_teachers", return_value=(broad, self.writer.channels, {})
            )
        )
        self.enterContext(patch.object(gen, "warm_start", return_value=self.writer))
        self.enterContext(
            patch.object(gen, "save", lambda writer, path: path.write_bytes(b"frozen"))
        )
        optimize = self.enterContext(patch.object(fit, "optimize", return_value={}))

        def phrases(record, split):
            count = {"train": 32, "tune": 4}[split]
            return [f"{record.id} {split} wording {i}" for i in range(count)]

        with self.assertRaisesRegex(ValueError, "No simulation-verified archive result for failed"):
            fit.fit(output=self.folder / "fit.pt", archive=self.folder)
        optimize.assert_not_called()
        failed = {"motion": {"successes": 1}, "position": {"successes": 2}}
        with (
            patch.object(fit.vla_archive_eval, "failed_attempts", return_value=failed),
            patch.object(vla_archive_language, "prompts", side_effect=phrases),
        ):
            report = fit.fit(output=self.folder / "fit.pt", archive=self.folder)
        self.assertEqual(report["sha256"], sha256(b"frozen").hexdigest())
        self.assertEqual(report["archive"]["available"], 3)
        self.assertEqual(report["archive"]["accepted"], 2)
        self.assertEqual(report["archive"]["excluded"], {"failed": "box"})
        self.assertEqual(report["archive"]["failed_simulations"], {"failed": failed})
        self.assertEqual(
            report["archive"]["included"]["zeta"]["sha256"], hashes["zeta"]
        )
        self.assertEqual(optimize.call_args.kwargs["archive_ids"], ("zeta", "alpha"))
        _, train, tune, weights, targets, plans = optimize.call_args.args
        self.assertEqual(train.shape[:2], (18, 32))
        self.assertEqual(tune.shape[:2], (18, 4))
        self.assertEqual(plans.shape, (18, 32))
        self.assertEqual(targets.shape, weights.shape)
        self.assertTrue(torch.equal(weights[:16], broad))
        self.assertTrue(torch.equal(weights[16:], torch.stack(expected)))
        self.assertTrue(torch.equal(train[16:, 0], _text(["zeta", "alpha"])))

    def test_hundreds_of_teacher_tuning_sets_are_evaluated_in_bounded_batches(self):
        class Writer:
            decoder = SimpleNamespace(units=torch.arange(1, 8))

            def __init__(self):
                self.sizes = []

            def __call__(self, text):
                self.sizes.append(len(text))
                return text

        writer = Writer()
        archive_ids = tuple(f"teacher-{i}" for i in range(589))
        texts = torch.randn(len(fit.FAMILIES) + len(archive_ids), 4, 7)
        weights = torch.randn(len(texts), 7)
        result = fit.evaluate(writer, texts, weights, archive_ids)
        self.assertLessEqual(max(writer.sizes), 64)
        self.assertEqual(sum(writer.sizes), len(texts) * 4)
        error = texts - weights[:, None]
        normalized = (error / writer.decoder.units).square().mean((1, 2))
        self.assertAlmostEqual(result["mse"], float(error.square().mean()), places=5)
        self.assertAlmostEqual(result["mae"], float(error.abs().mean()), places=5)
        self.assertAlmostEqual(result["normalized_mse"], float(normalized.mean()))
        self.assertEqual(
            result["by_archive"], dict(zip(archive_ids, normalized[16:].tolist()))
        )
