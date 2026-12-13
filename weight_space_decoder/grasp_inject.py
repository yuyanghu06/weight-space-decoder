"""Apply generated LoRA factors while preserving their autograd graph."""

from contextlib import ExitStack, contextmanager

import torch
from torch import nn
from torch.nn import functional as F

from .adapters import Factors
from .full_adapter import ADAPTED_MODULES


def _generated_update(a, b):
    def apply(module, args, kwargs, output):
        x = args[0] if args else kwargs["input"]
        with torch.autocast(device_type=a.device.type, enabled=False):
            if isinstance(module, nn.Embedding):
                update = F.embedding(x, b) @ a
                if module.padding_idx is not None and update.requires_grad:
                    # Match Embedding backward: a pad row contributes values
                    # to the forward pass, but no gradient to either factor.
                    pad = x.eq(module.padding_idx).unsqueeze(-1)
                    update.register_hook(lambda gradient: gradient.masked_fill(pad, 0))
            elif isinstance(module, nn.Conv2d):
                kernels = a.unflatten(1, module.weight.shape[1:])
                patches = module._conv_forward(x.to(a.dtype), kernels, None)
                update = F.conv2d(patches, b[:, :, None, None])
            else:
                update = F.linear(F.linear(x.to(a.dtype), a), b)
            return (output + update).to(output.dtype)

    return apply


@contextmanager
def grasp_inject(policy: nn.Module, factors: Factors):
    """Add the provided live factors without updating or replacing base weights.

    The caller can run backward after leaving this context. If checkpointing
    the policy forward, enter the context inside the checkpointed function so
    the same hooks are installed during recomputation.
    """
    if not factors:
        raise ValueError("Need generated LoRA factors for at least one policy weight")
    updates = []
    for name, (a, b) in factors.items():
        module = policy.get_submodule(name)
        if not isinstance(module, ADAPTED_MODULES):
            raise TypeError(f"{name}: expected a linear, embedding, or convolution weight")
        if isinstance(module, nn.Conv2d) and module.groups != 1:
            raise ValueError(f"{name}: expected an ungrouped patch convolution")
        if isinstance(module, nn.Embedding) and module.max_norm is not None:
            raise ValueError(f"{name}: embedding renormalization would modify the frozen base")
        weight = module.weight
        outputs = weight.shape[0]
        inputs = weight.numel() // outputs
        if (a.ndim != 2 or b.ndim != 2 or not 0 < a.shape[0] <= min(inputs, outputs)
                or a.shape[1] != inputs or b.shape != (outputs, a.shape[0])):
            raise ValueError(f"{name}: expected LoRA factors [rank, {inputs}] and [{outputs}, rank]")
        if (a.device != weight.device or b.device != weight.device
                or a.dtype != b.dtype or not a.is_floating_point()):
            raise ValueError(f"{name}: generated LoRA factors must share a floating dtype and the policy device")
        updates.append((module, a, b))

    with ExitStack() as stack:
        for parameter in policy.parameters():
            if parameter.requires_grad:
                parameter.requires_grad_(False)
                stack.callback(parameter.requires_grad_, True)
        for module, a, b in updates:
            stack.enter_context(module.register_forward_hook(_generated_update(a, b), with_kwargs=True))
        yield
