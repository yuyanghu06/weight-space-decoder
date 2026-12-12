"""Rank-32 LoRA schema and reversible merges into the pinned SmolVLA policy."""

import json
from pathlib import Path

import torch
from safetensors import safe_open
from torch import Tensor, nn

from .adapters import AdapterSchema, LayerSpec, load_adapter
from .smolvla import BASE_MODEL, BASE_REVISION, smolvla_schema

FULL_RANK = 32
ADAPTED_MODULES = (nn.Linear, nn.Embedding, nn.Conv2d)
# Limit dense temporary matrices; the token table alone has 47 million values.
_MERGE_CHUNK_ELEMENTS = 2 ** 21


def adapter_weight(module: nn.Module) -> Tensor:
    """Return the weight as [output, input], flattening spatial kernel axes."""
    if not isinstance(module, ADAPTED_MODULES):
        raise TypeError(f"{type(module).__name__} has no supported LoRA weight")
    return module.weight.flatten(start_dim=1)


def full_schema(policy: nn.Module) -> AdapterSchema:
    """Enumerate the pinned model's linear, embedding, and patch weights."""
    layers = []
    seen = set()
    for name, module in policy.named_modules():
        if not isinstance(module, ADAPTED_MODULES) or name.rsplit(".", 1)[-1] == "lm_head":
            # The action policy does not produce text through the LM output
            # head. If it is tied, the input embedding still owns that weight.
            continue
        if id(module.weight) in seen:
            continue
        seen.add(id(module.weight))
        out_features, in_features = adapter_weight(module).shape
        layers.append(LayerSpec(name, in_features, out_features, FULL_RANK))
    return AdapterSchema(BASE_MODEL, BASE_REVISION, tuple(layers))


class FullAdapterSwap:
    """Evaluate successive adapters with one clean base and a CPU undo copy."""

    def __init__(self, policy: nn.Module):
        self.policy = policy
        self.schema = full_schema(policy)
        self._originals: dict[str, Tensor] = {}
        self._active_schema: AdapterSchema | None = None

    def _file_schema(self, path: Path) -> AdapterSchema:
        # Legacy files can use the rank-clipped 37-layer schema. Import here
        # since policy loading may itself call this module to apply an adapter.
        from .policy import source_schema

        with safe_open(str(path), framework="pt", device="cpu") as file:
            metadata = (file.metadata() or {}).get("schema")
            if metadata is not None:
                schema = AdapterSchema.from_dict(json.loads(metadata))
            elif len(file.keys()) == 2 * len(self.schema.layers):
                schema = self.schema
            else:
                legacy = smolvla_schema(1, full=True)
                first_key = f"{legacy.layers[0].name}.lora_A.weight"
                rank = file.get_slice(first_key).get_shape()[0]
                schema = source_schema(rank)

        if schema != self.schema and schema != source_schema(schema.layers[0].rank):
            raise ValueError(f"{path}: expected the pinned full or 37-layer SmolVLA schema")
        return schema

    @torch.no_grad()
    def restore(self) -> None:
        """Undo the active merge exactly and release its CPU backups."""
        for name, original in self._originals.items():
            self.policy.get_submodule(name).weight.copy_(original)
        self._originals.clear()
        self._active_schema = None

    @torch.no_grad()
    def load(self, path: Path) -> None:
        """Validate a saved adapter and merge it onto clean base weights."""
        schema = self._file_schema(path)
        factors = load_adapter(path, schema)
        self.restore()
        try:
            for spec in schema.layers:
                a, b = factors[spec.name]
                if not (torch.count_nonzero(a) and torch.count_nonzero(b)):
                    continue
                module = self.policy.get_submodule(spec.name)
                weight = module.weight
                if adapter_weight(module).shape != (spec.out_features, spec.in_features):
                    raise ValueError(f"{spec.name}: unexpected base weight shape")
                if not weight.is_floating_point():
                    raise ValueError(f"{spec.name}: base weight must be floating point")
                self._originals[spec.name] = weight.detach().to(device="cpu", copy=True)
                # Slice actual parameter rows before flattening so copying the
                # result back also updates convolution kernels on the model.
                rows = max(1, _MERGE_CHUNK_ELEMENTS // spec.in_features)
                with torch.autocast(device_type=weight.device.type, enabled=False):
                    a = a.to(weight.device, dtype=torch.float32)
                    b = b.to(weight.device, dtype=torch.float32)
                    for offset in range(0, spec.out_features, rows):
                        current = weight[offset : offset + rows]
                        right = b[offset : offset + rows]
                        updated = _merged_rows(current, a, right)
                        if not torch.isfinite(updated).all():
                            raise ValueError(f"{spec.name}: merge would create nonfinite weights")
                        current.copy_(updated.reshape_as(current))
        except BaseException:
            self.restore()
            raise
        self._active_schema = schema

    @torch.no_grad()
    def merged_changes(self, initial: Path) -> dict[str, bool]:
        """Compare deployed values with the legacy warm start in the same dtype."""
        if self._active_schema != self.schema:
            raise RuntimeError("Load a full adapter before checking its merged coverage")
        initial_schema = self._file_schema(initial)
        warm = load_adapter(initial, initial_schema)
        changes = {}
        for spec in self.schema.layers:
            name = spec.name
            weight = self.policy.get_submodule(name).weight
            base = self._originals.get(name)
            reference = warm.get(name)
            if base is None and reference is None:
                # Neither adapter touches this tensor.
                changes[name] = False
                continue
            if base is None:
                base = weight
            rows = max(1, _MERGE_CHUNK_ELEMENTS // spec.in_features)
            changes[name] = False
            with torch.autocast(device_type=weight.device.type, enabled=False):
                if reference is not None:
                    a, b = (factor.to(weight.device, dtype=torch.float32) for factor in reference)
                for offset in range(0, spec.out_features, rows):
                    current = weight[offset : offset + rows]
                    expected = base[offset : offset + rows].to(device=weight.device, dtype=weight.dtype)
                    if reference is not None:
                        expected = _merged_rows(expected, a, b[offset : offset + rows])
                    if not torch.equal(current, expected):
                        changes[name] = True
                        break
        return changes


def _merged_rows(base: Tensor, a: Tensor, b: Tensor) -> Tensor:
    """Match the real merge's accumulation and rounding for a row slice."""
    merged = torch.addmm(base.flatten(start_dim=1).float(), b, a)
    return merged.to(dtype=base.dtype).reshape_as(base)
