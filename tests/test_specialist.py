import unittest

import torch
from torch import nn

from weight_space_decoder.specialist import FixedVocabulary, store_exact


class SpecialistTests(unittest.TestCase):
    def test_fixed_vocabulary_preserves_positions_repeats_and_special_tokens(self):
        table = nn.Embedding(1000, 4)
        ids = torch.tensor([[40, 3, 40, 0, 0, 968]])
        reduced = FixedVocabulary.select(table, ids)
        self.assertEqual(reduced.weight.shape, (4, 4))
        for tokens in (ids, ids[0, ::2], torch.tensor([0, 968])):
            torch.testing.assert_close(reduced(tokens), table(tokens), rtol=0, atol=0)
        for invalid in [1, 969]:
            with self.assertRaises(ValueError):
                reduced(torch.tensor([invalid]))
        self.assertLess(reduced.weight.untyped_storage().nbytes(), table.weight.untyped_storage().nbytes())

    def test_pack_only_when_exact(self):
        raw = dict(original=torch.tensor([1.25]), adapted=torch.tensor([1.0001]),
                   marker=torch.tensor([49152]), unchanged=torch.randn(3).bfloat16())
        packed, restore = store_exact(raw)
        self.assertEqual(restore, ["original"])
        self.assertEqual(packed["original"].dtype, torch.bfloat16)
        self.assertEqual(packed["adapted"].dtype, torch.float32)
        for name, tensor in raw.items():
            actual = packed[name].float() if name in restore else packed[name]
            torch.testing.assert_close(actual, tensor, rtol=0, atol=0)

    def test_peft_export_preserves_scale_and_every_target(self):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from safetensors.torch import load_file
        from weight_space_decoder.adapters import save_adapter
        from weight_space_decoder.export_peft import export
        from weight_space_decoder.smolvla import smolvla_schema

        schema = smolvla_schema(2, full=True)
        factors = {s.name: (torch.randn(s.a_shape), torch.randn(s.b_shape)) for s in schema.layers}
        with TemporaryDirectory() as tmp:
            adapter, out = Path(tmp) / "weights.safetensors", Path(tmp) / "peft"
            save_adapter(adapter, factors, schema=schema)
            export(adapter, out)
            config = json.loads((out / "adapter_config.json").read_text())
            self.assertEqual(config["target_modules"], list(factors))
            self.assertEqual(config["revision"], schema.base_revision)
            self.assertEqual(config["lora_alpha"] / config["r"], 1.)
            state = load_file(out / "adapter_model.safetensors")
            self.assertEqual(len(state), 74)
            for name, (a, b) in factors.items():
                for side, value in (("A", a), ("B", b)):
                    self.assertTrue(torch.equal(state[f"base_model.model.{name}.lora_{side}.weight"], value))
