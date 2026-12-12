"""Describe, serialize, compare, and merge LoRA factors."""

import json
from dataclasses import asdict, dataclass
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Mapping

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch import Tensor, nn
from torch.nn import functional as F


Factors = Mapping[str, tuple[Tensor, Tensor]]


@dataclass(frozen=True)
class LayerSpec:
    """The dimensions of one wrapped linear weight, named as in the base."""

    name: str
    in_features: int
    out_features: int
    rank: int

    def __post_init__(self) -> None:
        if (
            not isinstance(self.name, str)
            or not self.name
            or any(not part for part in self.name.split("."))
            or self.name.endswith(".weight")
        ):
            raise ValueError("Expected a full module name without a .weight suffix")
        dimensions = (self.in_features, self.out_features, self.rank)
        if any(type(value) is not int or value <= 0 for value in dimensions):
            raise ValueError(f"{self.name}: dimensions and rank must be positive integers")
        if self.rank > min(self.in_features, self.out_features):
            raise ValueError(f"{self.name}: rank exceeds the smaller weight dimension")

    @property
    def a_shape(self) -> tuple[int, int]:
        return self.rank, self.in_features

    @property
    def b_shape(self) -> tuple[int, int]:
        return self.out_features, self.rank


@dataclass(frozen=True)
class AdapterSchema:
    """Ordered list of the exact linear modules used for every task."""

    base_model: str
    base_revision: str
    layers: tuple[LayerSpec, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.base_model, str) or not self.base_model.strip():
            raise ValueError("base_model must name the base checkpoint")
        if not isinstance(self.base_revision, str) or not self.base_revision.strip():
            raise ValueError("base_revision must identify the base checkpoint revision")
        if not self.layers or len({layer.name for layer in self.layers}) != len(self.layers):
            raise ValueError("Expected at least one layer and unique layer names")

    @classmethod
    def from_dict(cls, value: dict) -> "AdapterSchema":
        return cls(
            base_model=value["base_model"],
            base_revision=value["base_revision"],
            layers=tuple(LayerSpec(**layer) for layer in value["layers"]),
        )

    def to_dict(self) -> dict:
        return {
            "base_model": self.base_model,
            "base_revision": self.base_revision,
            "layers": [asdict(layer) for layer in self.layers],
        }


class AdapterLayout:
    """Flatten A then B for each layer into continuous, padded tokens."""

    def __init__(self, schema: AdapterSchema, token_width: int) -> None:
        if type(token_width) is not int or token_width <= 0:
            raise ValueError("token_width must be a positive integer")
        self.schema = schema
        self.token_width = token_width
        self._slices: list[tuple[slice, slice]] = []
        masks = []
        offset = 0
        for layer in schema.layers:
            a_values = layer.rank * layer.in_features
            b_values = layer.out_features * layer.rank
            a_count = (a_values + token_width - 1) // token_width
            b_count = (b_values + token_width - 1) // token_width
            a_end = offset + a_count
            b_end = a_end + b_count
            self._slices.append((slice(offset, a_end), slice(a_end, b_end)))
            masks.extend(
                (torch.arange(count * token_width) < values).view(count, token_width)
                for count, values in ((a_count, a_values), (b_count, b_values))
            )
            offset = b_end
        self.token_count = offset
        self.mask = torch.cat(masks, dim=0)

    def pack(self, factors: Factors) -> Tensor:
        if set(factors) != {layer.name for layer in self.schema.layers}:
            raise ValueError("Adapter factors do not match the layout's layer names")
        tokens = []
        for layer, factor_slices in zip(self.schema.layers, self._slices):
            a, b = factors[layer.name]
            for factor, shape, block in zip(
                (a, b), (layer.a_shape, layer.b_shape), factor_slices
            ):
                if factor.shape[-2:] != shape:
                    raise ValueError(f"{layer.name}: expected factor with shape [..., {shape}]")
                token_count = block.stop - block.start
                flat = factor.flatten(start_dim=-2)
                padded = F.pad(flat, (0, token_count * self.token_width - flat.shape[-1]))
                tokens.append(padded.unflatten(-1, (token_count, self.token_width)))
        return torch.cat(tokens, dim=-2)

    def unpack(self, tokens: Tensor) -> dict[str, tuple[Tensor, Tensor]]:
        if tokens.shape[-2:] != (self.token_count, self.token_width):
            raise ValueError(f"Expected tokens ending in [{self.token_count}, {self.token_width}]")
        factors = {}
        for layer, (a_slice, b_slice) in zip(self.schema.layers, self._slices):
            a = tokens[..., a_slice, :].flatten(start_dim=-2)
            b = tokens[..., b_slice, :].flatten(start_dim=-2)
            factors[layer.name] = (
                a[..., : layer.rank * layer.in_features].unflatten(-1, layer.a_shape),
                b[..., : layer.out_features * layer.rank].unflatten(-1, layer.b_shape),
            )
        return factors


def _check_factor_pair(name: str, a: Tensor, b: Tensor) -> None:
    if a.ndim != 2 or b.ndim != 2 or a.shape[0] != b.shape[1]:
        raise ValueError(f"{name}: expected A [rank, in] and B [out, rank]")
    if min(*a.shape, *b.shape) <= 0:
        raise ValueError(f"{name}: factor dimensions must be positive")
    if not (a.is_floating_point() and b.is_floating_point()):
        raise ValueError(f"{name}: factors must use a real floating-point dtype")
    if not (torch.isfinite(a).all() and torch.isfinite(b).all()):
        raise ValueError(f"{name}: factors must be finite")


def canonicalize(a: Tensor, b: Tensor, scale: float = 1.0) -> tuple[Tensor, Tensor]:
    """Split singular values equally across A and B using a rank-sized SVD."""
    _check_factor_pair("LoRA", a, b)
    if a.shape[0] > min(a.shape[1], b.shape[0]):
        raise ValueError("LoRA rank exceeds the smaller weight dimension")
    if a.device != b.device:
        raise ValueError("LoRA factors must be on the same device")
    if not isfinite(scale) or scale <= 0:
        raise ValueError("LoRA scale must be positive and finite")
    with torch.autocast(device_type=a.device.type, enabled=False):
        left, left_core = torch.linalg.qr(b.float(), mode="reduced")
        right, right_core = torch.linalg.qr(a.float().T, mode="reduced")
        u, spectrum, vh = torch.linalg.svd(left_core @ right_core.T, full_matrices=False)
        u = left @ u
        vh = vh @ right.T
        pivots = u.gather(0, u.abs().argmax(dim=0, keepdim=True)).squeeze(0)
        signs = torch.where(pivots < 0, -1.0, 1.0)
        signed_sqrt = signs * (spectrum * scale).sqrt()
        return signed_sqrt[:, None] * vh, u * signed_sqrt


def delta_loss(
    prediction: Factors, target: Factors, eps: float = 1e-8, *, reduction: str = "mean"
) -> Tensor:
    """Measure relative squared update error without materializing dense weights."""
    if not target or prediction.keys() != target.keys():
        raise ValueError("Prediction and target must have the same nonempty layer set")
    if reduction not in ("mean", "none"):
        raise ValueError("reduction must be 'mean' or 'none'")
    errors = []
    for name, (target_a, target_b) in target.items():
        predicted_a, predicted_b = prediction[name]
        with torch.autocast(device_type=predicted_a.device.type, enabled=False):
            pa, pb = predicted_a.float(), predicted_b.float()
            ta, tb = target_a.float(), target_b.float()
            pa_t, pb_t = pa.transpose(-2, -1), pb.transpose(-2, -1)
            ta_t, tb_t = ta.transpose(-2, -1), tb.transpose(-2, -1)
            predicted_energy = ((pa @ pa_t) * (pb_t @ pb)).sum(dim=(-2, -1))
            target_energy = ((ta @ ta_t) * (tb_t @ tb)).sum(dim=(-2, -1))
            agreement = ((pa @ ta_t) * (pb_t @ tb)).sum(dim=(-2, -1))
            residual = (predicted_energy + target_energy - 2 * agreement).clamp_min(0)
            errors.append(residual / target_energy.clamp_min(eps))
    layer_mean = torch.stack(errors).mean(dim=0)
    return layer_mean.mean() if reduction == "mean" else layer_mean


def save_adapter(path: str | Path, factors: Factors, *, schema: AdapterSchema | None = None) -> None:
    """Write one unbatched, internally scaled adapter."""
    if not factors:
        raise ValueError("Cannot save an empty adapter")
    metadata = None
    if schema is not None:
        _validate_factors(schema, factors)
        metadata = {"schema": json.dumps(schema.to_dict(), sort_keys=True)}
    tensors = {}
    for name, (a, b) in factors.items():
        _check_factor_pair(name, a, b)
        tensors[f"{name}.lora_A.weight"] = a.detach().cpu().contiguous().clone()
        tensors[f"{name}.lora_B.weight"] = b.detach().cpu().contiguous().clone()
    output = Path(path)
    with TemporaryDirectory(dir=output.parent, prefix=".adapter-") as temporary:
        pending = Path(temporary) / "adapter.safetensors"
        save_file(tensors, pending, metadata=metadata)
        pending.replace(output)


def load_adapter(path: str | Path, schema: AdapterSchema) -> dict[str, tuple[Tensor, Tensor]]:
    """Read one internal adapter and check it against the complete schema."""
    with safe_open(str(path), framework="pt") as file:
        _check_adapter_header(file, path, schema)
        factors = {
            layer.name: (
                file.get_tensor(f"{layer.name}.lora_A.weight"),
                file.get_tensor(f"{layer.name}.lora_B.weight"),
            )
            for layer in schema.layers
        }
    _validate_factors(schema, factors)
    return factors


def validate_adapter_header(path: str | Path, schema: AdapterSchema) -> None:
    """Check a file's keys, dimensions, and optional schema without loading weights."""
    with safe_open(str(path), framework="pt") as file:
        _check_adapter_header(file, path, schema)


def _check_adapter_header(file, path: str | Path, schema: AdapterSchema) -> None:
    embedded_schema = (file.metadata() or {}).get("schema")
    if embedded_schema is not None and json.loads(embedded_schema) != schema.to_dict():
        raise ValueError(f"{path}: adapter file was written for a different schema")
    expected_shapes = {
        f"{layer.name}.lora_{side}.weight": shape
        for layer in schema.layers
        for side, shape in (("A", layer.a_shape), ("B", layer.b_shape))
    }
    actual_names = set(file.keys())
    extra = sorted(actual_names - expected_shapes.keys())
    missing = sorted(expected_shapes.keys() - actual_names)
    if extra or missing:
        raise ValueError(f"{path}: adapter tensor names differ; missing={missing}, extra={extra}")
    for name, shape in expected_shapes.items():
        if tuple(file.get_slice(name).get_shape()) != shape:
            raise ValueError(f"{path}: {name} must have shape {shape}")


def _validate_factors(schema: AdapterSchema, factors: Factors) -> None:
    if set(factors) != {layer.name for layer in schema.layers}:
        raise ValueError("Adapter factors do not match the schema's layer names")
    for layer in schema.layers:
        a, b = factors[layer.name]
        if a.shape != layer.a_shape or b.shape != layer.b_shape:
            raise ValueError(f"{layer.name}: expected A {layer.a_shape} and B {layer.b_shape}")
        _check_factor_pair(layer.name, a, b)


@torch.no_grad()
def merge_adapter(model: nn.Module, schema: AdapterSchema, factors: Factors) -> nn.Module:
    """Add one adapter to existing linear weights without installing LoRA modules."""
    _validate_factors(schema, factors)
    updates = []
    for layer in schema.layers:
        module = model.get_submodule(layer.name)
        if type(module) is not nn.Linear:
            raise ValueError(f"{layer.name}: merge expects an ordinary torch.nn.Linear")
        weight = module.weight
        if weight.shape != (layer.out_features, layer.in_features):
            raise ValueError(f"{layer.name}: base weight dimensions differ from the schema")
        if not weight.is_floating_point() or not torch.isfinite(weight).all():
            raise ValueError(f"{layer.name}: base weight must contain finite real values")
        with torch.autocast(device_type=weight.device.type, enabled=False):
            a, b = (factor.to(weight.device, dtype=torch.float32) for factor in factors[layer.name])
            updated = (weight.float() + b @ a).to(dtype=weight.dtype)
        if not torch.isfinite(updated).all():
            raise ValueError(f"{layer.name}: merge would create a nonfinite weight")
        updates.append((weight, updated))

    for weight, updated in updates:
        weight.copy_(updated)
    return model.requires_grad_(False)
