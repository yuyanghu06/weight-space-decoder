"""Compare the generator's compact objective with explicit dense BA products."""

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from safetensors.torch import load_file
import torch

from weight_space_decoder.adapters import AdapterSchema, LayerSpec, save_adapter
from weight_space_decoder.multilayer_generator import HEAD, decode, make_space


class MultilayerReconstructionTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.schema = AdapterSchema("fixture", "test-revision", (
            LayerSpec("fixture.linear", 4, 3, 2),
            LayerSpec("fixture.small_update", 3, 4, 2),
            LayerSpec(HEAD, 4, 3, 2),
            LayerSpec("fixture.constant", 3, 3, 2),
        ))
        generator = torch.Generator().manual_seed(19)

        def sample(shape):
            return torch.randn(shape, generator=generator)

        bases = [
            torch.tensor([[1.0, -2.0, 0.5, 3.0], [1.0, 0.0, 1.0, 2.5]]),
            torch.tensor([[2.0, 3.0, 0.0], [4.0, 1.0, -1.0]]),
            sample(self.schema.layers[-1].a_shape),
        ]
        constant = 100 * sample(self.schema.layers[-1].b_shape)
        teachers = {spec.name: [] for spec in self.schema.layers}
        self.paths = []
        for i in range(4):
            factors = {
                "fixture.linear": (bases[0], 2 * sample(self.schema.layers[0].b_shape)),
                "fixture.small_update": (bases[1], .03 * sample(self.schema.layers[1].b_shape)),
                HEAD: (sample(self.schema.layers[2].a_shape), sample(self.schema.layers[2].b_shape)),
                "fixture.constant": (bases[2], constant),
            }
            for name, (a, b) in factors.items():
                teachers[name].append(b.double() @ a.double())
            path = self.root / f"teacher-{i}.safetensors"
            save_adapter(path, factors, schema=self.schema)
            self.paths.append(path)
        self.teachers = {name: torch.stack(matrices) for name, matrices in teachers.items()}

    def make_fixture(self, width, *, per_layer=False):
        output = self.root / f"width-{width}-per-layer-{per_layer}"
        with redirect_stdout(StringIO()):
            labels, hashes, variances, objective = make_space(
                self.paths, self.schema, output, width, return_loss=True, per_layer=per_layer,
            )
        self.assertEqual(len(hashes), len(self.schema.layers))
        self.assertEqual(sum(value > 0 for value in variances), 3)
        space = [load_file(output / "space" / f"{i:04d}.safetensors")
                 for i in range(len(self.schema.layers))]
        return labels, space, objective

    def dense_error(self, scores, space):
        losses = []
        for index, (spec, layer) in enumerate(zip(self.schema.layers, space, strict=True)):
            target = self.teachers[spec.name]
            energy = (target - target.mean(dim=0)).square().sum()
            if energy == 0:
                continue
            layer_scores = scores[:, index] if scores.ndim == 3 else scores
            flat = layer["mean"].double() + layer_scores @ layer["basis"].double()
            if spec.name == HEAD:
                a, bt = flat.reshape(len(scores), spec.rank, -1).split(
                    (spec.in_features, spec.out_features), dim=-1,
                )
                updates = bt.transpose(-1, -2) @ a
            else:
                updates = flat.reshape(len(scores), *spec.b_shape) @ layer["a"].double()
            losses.append((updates - target).square().sum() / energy)
        return torch.stack(losses).mean()

    def test_loss_and_gradient_match_dense_reconstruction(self):
        labels, space, objective = self.make_fixture(width=2)
        self.assertEqual(tuple(labels.shape), (4, 2))
        for dtype in (torch.float32, torch.float64):
            with self.subTest(dtype=dtype):
                prediction = torch.tensor(
                    [[.3, -.7], [-1.6, .4], [.9, 1.4], [-.7, -.2]],
                    dtype=dtype,
                    requires_grad=True,
                )
                expected = self.dense_error(prediction.double(), space)
                actual = objective(prediction)
                self.assertEqual(actual.ndim, 0)
                torch.testing.assert_close(actual, expected, rtol=1e-5, atol=2e-8)
                actual_grad, = torch.autograd.grad(actual, prediction)
                expected_grad, = torch.autograd.grad(expected, prediction)
                self.assertTrue(torch.all(actual_grad.abs().sum(dim=1) > .01))
                torch.testing.assert_close(actual_grad, expected_grad, rtol=1e-5, atol=2e-8)

    def test_truncated_space_keeps_teacher_residual(self):
        labels, space, objective = self.make_fixture(width=1)
        scores = labels.double()
        expected = self.dense_error(scores, space)
        self.assertGreater(expected.item(), .01)
        torch.testing.assert_close(objective(scores), expected, rtol=1e-5, atol=2e-8)
        # The same teacher coordinates span all four examples at width three.
        labels, space, objective = self.make_fixture(width=3)
        scores = labels.double()
        self.assertLess(self.dense_error(scores, space).item(), 1e-10)
        self.assertLess(abs(objective(scores).item()), 1e-10)

    def test_independent_layer_scores_match_dense_loss_and_gradients(self):
        for per_layer in (False, True):
            with self.subTest(per_layer=per_layer):
                labels, space, objective = self.make_fixture(width=2, per_layer=per_layer)
                self.assertEqual(tuple(labels.shape), (4, 2))
                self.assertEqual(tuple(objective.coordinates.shape), (4, 4, 2))
                teacher_updates = [updates.flatten(1) for updates in self.teachers.values()]
                torch.testing.assert_close(
                    objective.teacher_grams,
                    torch.stack([updates @ updates.T for updates in teacher_updates]),
                    rtol=1e-9,
                    atol=1e-9,
                )
                random = torch.Generator().manual_seed(71)
                prediction = torch.randn((4, 4, 2), generator=random, dtype=torch.float64)
                prediction.requires_grad_()
                actual = objective(prediction)
                expected = self.dense_error(prediction, space)
                torch.testing.assert_close(actual, expected, rtol=1e-5, atol=2e-8)
                actual_grad, = torch.autograd.grad(actual, prediction)
                expected_grad, = torch.autograd.grad(expected, prediction)
                torch.testing.assert_close(actual_grad, expected_grad, rtol=1e-5, atol=2e-8)
                torch.testing.assert_close(actual_grad[:, 3], torch.zeros_like(actual_grad[:, 3]))
                self.assertTrue(torch.all(actual_grad[:, :3].abs().sum(dim=(0, 2)) > .01))
                self.assertFalse(torch.equal(actual_grad[:, 0], actual_grad[:, 1]))
                if per_layer:
                    self.assertFalse(torch.equal(objective.coordinates[:, 0], objective.coordinates[:, 1]))
                    space_dir = self.root / "width-2-per-layer-True" / "space"
                    paths = sorted(space_dir.glob("*.safetensors"))
                    exported = [decode(score, self.schema, paths) for score in prediction.detach().float()]
                    losses = []
                    for name, target in self.teachers.items():
                        energy = (target - target.mean(dim=0)).square().sum()
                        if energy > 0:
                            updates = torch.stack([
                                factors[name][1].double() @ factors[name][0].double()
                                for factors in exported
                            ])
                            losses.append((updates - target).square().sum() / energy)
                    torch.testing.assert_close(actual, torch.stack(losses).mean(), rtol=1e-5, atol=2e-8)


if __name__ == "__main__":
    unittest.main()
