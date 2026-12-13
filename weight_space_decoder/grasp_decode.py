"""Decode a generator's layer scores into differentiable SmolVLA LoRA factors."""

from collections.abc import Sequence
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch import Tensor

from .adapters import AdapterSchema
from .multilayer_generator import HEAD


class GraspDecoder:
    """Cache the frozen decoder in CPU memory and keep score gradients intact.

    The large bases stay file-mapped on the CPU by default. Matrix products
    run where the bases live, and only the much smaller adapter tensors move
    to the scores' device. The copies preserve gradients to the generator.
    """

    def __init__(
        self, schema: AdapterSchema, space_paths: Sequence[Path], *, device="cpu",
    ) -> None:
        self.schema = schema
        self.device = torch.device(device)
        self.width: int | None = None
        self._shards = []
        for layer, path in zip(schema.layers, space_paths, strict=True):
            data = load_file(path, device=str(self.device))
            head = layer.name == HEAD
            required = {"mean"} if head else {"mean", "a"}
            if not required <= data.keys() <= required | {"basis"}:
                raise ValueError(f"{layer.name}: unexpected saved decoder fields")
            entries = layer.rank * layer.out_features
            if head:
                entries += layer.rank * layer.in_features
            mean = data["mean"]
            if mean.shape != (entries,) or not mean.is_floating_point():
                raise ValueError(f"{layer.name}: invalid saved decoder mean")
            fixed_a = data.get("a")
            if fixed_a is not None and (
                fixed_a.shape != layer.a_shape or not fixed_a.is_floating_point()
            ):
                raise ValueError(f"{layer.name}: invalid saved input factor")
            basis = data.get("basis")
            if basis is not None:
                if (
                    basis.ndim != 2 or basis.shape[1] != entries or basis.shape[0] == 0
                    or mean.dtype != basis.dtype
                ):
                    raise ValueError(f"{layer.name}: invalid saved decoder basis")
                if self.width is not None and basis.shape[0] != self.width:
                    raise ValueError(f"{layer.name}: inconsistent decoder basis width")
                self.width = basis.shape[0]
            self._shards.append((mean, fixed_a, basis))

    def __call__(self, scores: Tensor) -> dict[str, tuple[Tensor, Tensor]]:
        """Decode one task's [layers, width] scores, returning read-only factors."""
        if (
            not scores.is_floating_point() or scores.ndim != 2
            or scores.shape[0] != len(self.schema.layers) or scores.shape[1] == 0
            or self.width is not None and scores.shape[1] != self.width
        ):
            raise ValueError("Expected one floating-point score row per adapter layer")
        coords = scores.to(device=self.device)
        factors = {}
        with torch.autocast(device_type=self.device.type, enabled=False):
            for layer, score, (mean, a, basis) in zip(
                self.schema.layers, coords, self._shards, strict=True,
            ):
                flat = mean if basis is None else mean + score.to(dtype=basis.dtype) @ basis
                flat = flat.to(device=scores.device)
                if layer.name == HEAD:
                    a, bt = flat.reshape(layer.rank, -1).split(
                        (layer.in_features, layer.out_features), dim=1,
                    )
                    factors[layer.name] = (a.contiguous(), bt.T.contiguous())
                else:
                    factors[layer.name] = (a.to(device=scores.device), flat.reshape(layer.b_shape))
        return factors
