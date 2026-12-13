"""Check local basis decoding against the export path and explicit gradients."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from safetensors.torch import save_file
import torch

from weight_space_decoder.adapters import AdapterSchema, LayerSpec
from weight_space_decoder.grasp_decode import GraspDecoder
from weight_space_decoder.multilayer_generator import HEAD, decode


class GraspDecoderTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.schema = AdapterSchema("fixture", "revision", (
            LayerSpec("linear", 5, 4, 2),
            LayerSpec("constant", 3, 7, 2),
            LayerSpec(HEAD, 6, 3, 2),
        ))
        self.rng = torch.Generator().manual_seed(76)
        self.width = 3
        self.paths = []
        for index, spec in enumerate(self.schema.layers):
            data, flat = {}, spec.rank * spec.out_features
            if spec.name == HEAD:
                flat += spec.rank * spec.in_features
            else:
                data["a"] = self.draw(spec.a_shape)
            data["mean"] = self.draw((flat,))
            if spec.name != "constant":
                data["basis"] = self.draw((self.width, flat))
            path = self.root / f"{index:04d}.safetensors"
            save_file(data, path)
            self.paths.append(path)

    def draw(self, shape):
        return torch.randn(shape, generator=self.rng)

    def test_factors_match_existing_export_and_shards_need_only_one_load(self):
        scores = self.draw((3, self.width))
        expected = decode(scores, self.schema, self.paths)
        decoder = GraspDecoder(self.schema, self.paths)
        with patch("weight_space_decoder.grasp_decode.load_file", side_effect=AssertionError):
            actual = decoder(scores)
            repeat = decoder(scores)
        self.assertEqual(list(actual), list(expected))
        for name, (a, b) in actual.items():
            self.assertEqual((a.device, b.device), (scores.device, scores.device))
            for x, y, z in zip((a, b), expected[name], repeat[name], strict=True):
                torch.testing.assert_close(x, y, rtol=0, atol=0)
                torch.testing.assert_close(x, z, rtol=0, atol=0)

    def test_dense_action_and_expert_update_gradients_match_export(self):
        decoder = GraspDecoder(self.schema, self.paths)
        scores = self.draw((3, self.width)).requires_grad_()
        reference = scores.detach().clone().requires_grad_()
        actual = decoder(scores)
        expected = decode(reference, self.schema, self.paths)
        self.assertFalse(actual["linear"][0].requires_grad)
        self.assertTrue(actual["linear"][1].requires_grad)
        self.assertFalse(any(x.requires_grad for x in actual["constant"]))
        self.assertTrue(all(x.requires_grad for x in actual[HEAD]))

        def squared_weights(factors):
            return sum((b @ a).square().sum() for a, b in factors.values())

        actual_grad, = torch.autograd.grad(squared_weights(actual), scores)
        expected_grad, = torch.autograd.grad(squared_weights(expected), reference)
        torch.testing.assert_close(actual_grad, expected_grad, rtol=0, atol=0)
        self.assertTrue(torch.all(actual_grad[[0, 2]].abs().sum(dim=1) > 0))
        self.assertEqual(torch.count_nonzero(actual_grad[1]).item(), 0)

    def test_rejects_misaligned_scores_and_basis_shapes(self):
        decoder = GraspDecoder(self.schema, self.paths)
        for shape in ((self.width,), (2, self.width), (3, self.width + 1)):
            with self.assertRaisesRegex(ValueError, "score row"):
                decoder(self.draw(shape))
        invalid_path = self.root / "invalid.safetensors"
        head = self.schema.layers[-1]
        size = head.rank * (head.in_features + head.out_features)
        save_file({"mean": self.draw((size,)), "basis": self.draw((self.width + 1, size))},
                  invalid_path)
        with self.assertRaisesRegex(ValueError, "inconsistent decoder basis width"):
            GraspDecoder(self.schema, [*self.paths[:-1], invalid_path])


if __name__ == "__main__":
    unittest.main()
