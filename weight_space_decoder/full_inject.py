"""Train full-model LoRA B factors without modifying SmolVLA's base weights."""

from contextlib import ExitStack, contextmanager
from math import sqrt
from pathlib import Path

import torch
from safetensors import safe_open
from torch import Tensor, nn
from torch.nn import functional as F

from .adapters import Factors, load_adapter, save_adapter
from .full_adapter import full_schema
from .smolvla import smolvla_schema


def _hook(a: Tensor, b: nn.Parameter):
    def add_update(module, args, kwargs, output):
        x = args[0] if args else kwargs["input"]
        with torch.autocast(device_type=a.device.type, enabled=False):
            if isinstance(module, nn.Embedding):
                update = F.embedding(x, b, padding_idx=module.padding_idx) @ a
            elif isinstance(module, nn.Conv2d):
                # The flattened patch kernel has the same row order as B @ A.
                kernels = a.view(len(a), *module.weight.shape[1:])
                patches = F.conv2d(
                    x.float(), kernels, stride=module.stride, padding=module.padding,
                    dilation=module.dilation,
                )
                update = F.conv2d(patches, b[:, :, None, None])
            else:
                update = F.linear(F.linear(x.float(), a), b)
        return output + update.to(output.dtype)

    return add_update


class FullInjection:
    """Keep the seeded directions frozen, with one trainable B per weight."""

    def __init__(self, policy: nn.Module, initial_adapter: str | Path, seed: int):
        self.schema = full_schema(policy)
        self._factors: dict[str, tuple[Tensor, nn.Parameter]] = {}
        self._initial: dict[str, Tensor] = {}
        # Inspect one shape to choose the loader. load_adapter checks the entire
        # schema, including the base revision, tensor names and dimensions.
        first = self.schema.layers[0]
        key = f"{first.name}.lora_A.weight"
        with safe_open(str(initial_adapter), framework="pt") as file:
            resume = key in file.keys() and tuple(file.get_slice(key).get_shape()) == first.a_shape
        if resume:
            for name, (a, b) in load_adapter(initial_adapter, self.schema).items():
                device = policy.get_submodule(name).weight.device
                # The saved A is already seeded. Keep an independent CPU copy
                # of the previous B so coverage counts only the extra training.
                self._initial[name] = b.float()
                directions = a.to(device=device, dtype=torch.float32)
                trainable = b.to(device=device, dtype=torch.float32, copy=True)
                self._factors[name] = (directions, nn.Parameter(trainable))
            return

        warm = load_adapter(initial_adapter, smolvla_schema(16, full=True))
        rng = torch.Generator(device="cpu").manual_seed(seed)
        for layer in self.schema.layers:
            name = layer.name
            device = policy.get_submodule(name).weight.device
            # Draw the whole matrix in schema order on the CPU. Which rows a
            # task inherits must never affect another layer's random directions.
            bound = 1 / sqrt(layer.in_features)
            a = torch.empty(layer.a_shape, device="cpu", dtype=torch.float32)
            a.uniform_(-bound, bound, generator=rng)
            b = torch.zeros(layer.b_shape, device="cpu", dtype=torch.float32)
            if name in warm:
                old_a, old_b = warm[name]
                # The six-action head has ten all-zero pairs. Retain a seeded
                # A row there so those B columns receive gradients from step one.
                used = old_a.ne(0).any(dim=1)
                a[:len(old_a)][used] = old_a[used].float()
                b[:, :len(old_a)] = old_b.float()
                self._initial[name] = b.clone()
            self._factors[name] = (a.to(device), nn.Parameter(b.to(device)))
        if warm.keys() - self._factors.keys():
            raise ValueError("Full policy schema is missing warm-start layers")

    def parameters(self) -> list[nn.Parameter]:
        return [b for _, b in self._factors.values()]

    def factors(self) -> Factors:
        return self._factors

    def save(self, path: str | Path) -> None:
        save_adapter(path, self._factors, schema=self.schema)

    @torch.no_grad()
    def coverage(self) -> dict[str, float]:
        """Frobenius norm of each effective weight change from its warm start."""
        norms = {}
        for name, (a, b) in self._factors.items():
            delta = b.cpu().double()
            if name in self._initial:
                delta -= self._initial[name]
            directions = a.cpu().double()
            # ||delta @ A||² = <delta.T @ delta, A @ A.T>. Only rank-sized
            # products are needed, even for the complete vocabulary table.
            energy = ((delta.T @ delta) * (directions @ directions.T)).sum()
            norms[name] = energy.clamp_min(0).sqrt().item()
        return norms


@contextmanager
def full_inject(policy: nn.Module, initial_adapter: str | Path, *, seed: int = 17):
    """Temporarily add adapter branches to an unmerged policy and freeze its base."""
    layers = FullInjection(policy, initial_adapter, seed)
    with ExitStack() as stack:
        for parameter in policy.parameters():
            if parameter.requires_grad:
                parameter.requires_grad_(False)
                stack.callback(parameter.requires_grad_, True)
        for name, (a, b) in layers.factors().items():
            module = policy.get_submodule(name)
            stack.enter_context(module.register_forward_hook(_hook(a, b), with_kwargs=True))
        yield layers
