"""Run the layer generator on a small local dataset without loading a remote encoder."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from weight_space_decoder import study
from weight_space_decoder.adapters import AdapterSchema, LayerSpec, load_adapter, save_adapter
from weight_space_decoder.layer_generator import (
    Generator, LayerDecoder, build_basis, expand, fit_space, pairs, stack_weights,
)
from weight_space_decoder.smolvla import smolvla_schema


class LayerStudyTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(123)
        self.schema = AdapterSchema("local", "1", (
            LayerSpec("first", 7, 5, 2),
            LayerSpec("second", 6, 8, 2),
            LayerSpec("third", 5, 4, 2),
        ))

    def factors(self):
        return {layer.name: (torch.randn(layer.a_shape), torch.randn(layer.b_shape))
                for layer in self.schema.layers}

    def test_state_and_action_heads_follow_the_unchanged_expert_layout(self):
        full = smolvla_schema(16, full=True)
        self.assertEqual(full.layers[:32], smolvla_schema(16).layers)
        self.assertEqual([(layer.name, layer.in_features, layer.out_features) for layer in full.layers[32:]], [
            ("model.state_proj", 32, 960),
            ("model.action_in_proj", 32, 720),
            ("model.action_time_mlp_in", 1440, 720),
            ("model.action_time_mlp_out", 720, 720),
            ("model.action_out_proj", 720, 32),
        ])

    def test_full_basis_and_rotation_preserve_each_matrix_product(self):
        raw = [self.factors() for _ in range(5)]
        weights = stack_weights(raw, self.schema)
        for rotate in (True, False):
            plan, coordinates, transform = fit_space(weights, rotate=rotate)
            self.assertEqual(plan.shape, (5, 5))
            rotations = transform["rotations"]
            identity = torch.eye(2).expand_as(rotations)
            torch.testing.assert_close(rotations @ rotations.transpose(-1, -2), identity)
            if not rotate:
                torch.testing.assert_close(rotations, identity)
            basis = build_basis(weights, transform)
            reconstructed = pairs(expand(coordinates, basis, self.schema), self.schema)
            for i, factors in enumerate(raw):
                for name, (a, b) in factors.items():
                    decoded_a, decoded_b = reconstructed[name]
                    torch.testing.assert_close(decoded_b[i] @ decoded_a[i], b @ a, atol=1e-5, rtol=1e-5)

    def test_diffusion_uses_noise_and_text_and_receives_update_gradients(self):
        model = Generator(8, 4, 3)
        text = torch.randn(2, 8)
        noise = study.fixed_noise(model, 2, 19)
        with patch.object(model.planner, "forward", wraps=model.planner.forward) as step:
            decoded = model(text, noise, steps=4)
            self.assertEqual(step.call_count, 4)
        self.assertFalse(torch.allclose(decoded[0], decoded[1]))
        self.assertFalse(torch.allclose(decoded, model(text, -noise, steps=4)))
        torch.testing.assert_close(decoded, model(text, noise, steps=4))
        weights = stack_weights([self.factors() for _ in range(4)], self.schema)
        _, _, transform = fit_space(weights)
        basis = build_basis(weights, transform)
        predicted = pairs(expand(decoded, basis, self.schema), self.schema)
        # Differentiate dense matrix products directly, without the training loss helper.
        sum((b @ a).square().sum() for a, b in predicted.values()).backward()
        for param in (model.planner.text[0].weight, model.planner.noisy.weight,
                      model.planner.out[-1].weight, model.decoder.head):
            self.assertTrue(param.grad.isfinite().all())
            self.assertGreater(param.grad.norm().item(), 0)

    def test_predictions_feed_forward_only_and_refinement_replays_them(self):
        decoder = LayerDecoder(5, 4)
        plan = torch.randn(5, 5)
        original = decoder(plan)
        with torch.no_grad():
            decoder.head[1].zero_()
        changed = decoder(plan)
        torch.testing.assert_close(changed[:, 0], original[:, 0])
        self.assertTrue(torch.equal(changed[:, 1], torch.zeros_like(changed[:, 1])))
        self.assertFalse(torch.allclose(changed[:, 2], original[:, 2]))
        targets = torch.randn_like(original)
        decoder.refine(plan, targets)
        torch.testing.assert_close(decoder(plan), targets, atol=2e-5, rtol=2e-5)

    def test_holdout_isolation_and_reload_without_training_files(self):
        # A deterministic offline encoder with distinct pooled vectors for each description.
        embeddings = {str(i): torch.randn(768) for i in range(6)}

        def embed(rows, config):
            self.assertEqual(config.representation, "pooled")
            return torch.stack([embeddings[r["capability_description"]] for r in rows])

        with TemporaryDirectory() as folder, patch.object(study, "embed", side_effect=embed), \
                redirect_stdout(io.StringIO()):
            data = Path(folder)
            (data / "schema.json").write_text(json.dumps(self.schema.to_dict()))
            rows = []
            for i in range(5):
                path = data / f"source-{i}.safetensors"
                save_adapter(path, self.factors(), schema=self.schema)
                rows.append(dict(id=str(i), task_id=str(i), capability_description=str(i),
                                 adapter=path.name, split="train" if i < 4 else "val"))
            (data / "test.jsonl").write_text("unreadable test row")
            runs = [data / "first", data / "changed-val"]
            for run in runs:
                (data / "manifest.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
                study.train(data, run, warm=2, joint=2)
                if run == runs[0]:
                    rows[-1]["capability_description"] = "5"
                    save_adapter(data / rows[-1]["adapter"], self.factors(), schema=self.schema)
            checkpoints = [torch.load(run / "last.pt", weights_only=True) for run in runs]
            self.assertNotEqual(checkpoints[0]["record"]["val"], checkpoints[1]["record"]["val"])
            # Changing validation descriptions and weights cannot alter the fitted network or basis.
            for key, tensor in checkpoints[0]["state"].items():
                self.assertTrue(torch.equal(tensor, checkpoints[1]["state"][key]), key)
            transforms = [torch.load(run / "transform.pt", weights_only=True) for run in runs]
            for key, tensor in transforms[0].items():
                self.assertTrue(torch.equal(tensor, transforms[1][key]), key)
            self.assertEqual(checkpoints[1]["train"], ["0", "1", "2", "3"])
            package = data / "generator.pt"
            last = runs[1] / "last.pt"
            study.assemble(last, data, package)
            with (runs[1] / "transform.pt").open("ab") as stream:
                stream.write(b"changed")
            with self.assertRaisesRegex(ValueError, "transform"):
                study.assemble(last, data, data / "invalid.pt")
            save_adapter(data / rows[0]["adapter"], self.factors(), schema=self.schema)
            with self.assertRaisesRegex(ValueError, "adapters"):
                study.assemble(last, data, data / "invalid.pt")
            for r in rows:
                (data / r["adapter"]).unlink()
            (data / "manifest.jsonl").unlink()
            study.generate(package, [{"id": "reloaded", "capability_description": "5"}], data)
            output = load_adapter(data / "reloaded.safetensors", self.schema)
            model, basis, schema, config, _ = study.load(package)
            coords = model(embeddings["5"][None], study.fixed_noise(model, 1, 17))
            expected = pairs(expand(coords, basis, schema), schema)
            for key, (a, b) in output.items():
                x, y = expected[key]
                torch.testing.assert_close(b @ a, y[0] @ x[0])
