"""Write one complete SO-101 policy in eight steps from a continuous plan."""

from math import prod, sqrt

import torch
from torch import nn

from .generated_movement import shapes


_SHAPES = shapes(feedback=True)
_LAYERS = ("pickup", "pickup.linear", "pickup.residual.0", "pickup.residual.2",
           "pickup.residual.4", "pickup.residual.6", "transfer", "feedback")
# The first group contains the pickup normalization tensors and movement basis.
GROUPS = tuple(tuple(k for k in _SHAPES if k.rpartition(".")[0] == layer) for layer in _LAYERS)
SIZES = tuple(sum(prod(_SHAPES[k]) for k in group) for group in GROUPS)
CODE = 16


class LayerWeightDecoder(nn.Module):
    """Feed each predicted weight group back into the next recurrent step."""

    def __init__(self, plan=32, hidden=512):
        super().__init__()
        self.layer = nn.Parameter(torch.randn(len(GROUPS), plan) * .5)
        self.cell = nn.GRUCell(2 * plan + CODE, hidden)
        self.heads = nn.ModuleList(nn.Linear(hidden, size) for size in SIZES)
        self.codes = nn.ModuleList(nn.Linear(size, CODE, bias=False) for size in SIZES[:-1])
        for head in self.heads:
            nn.init.normal_(head.weight, std=.1 / sqrt(hidden))
            nn.init.zeros_(head.bias)
        self.register_buffer("mean", torch.zeros(sum(SIZES)))
        self.register_buffer("units", torch.ones(sum(SIZES)))

    def normalized(self, plan):
        """Decode a batch without teacher weights or a stored policy library."""
        if plan.ndim != 2 or plan.shape[1] != self.layer.shape[1]:
            raise ValueError(f"Expected one {self.layer.shape[1]}-value plan per batch row")
        state = plan.new_zeros(len(plan), self.cell.hidden_size)
        previous = plan.new_zeros(len(plan), CODE)
        outputs = []
        for i, head in enumerate(self.heads):
            position = self.layer[i].expand(len(plan), -1)
            state = self.cell(torch.cat((plan, position, previous), dim=1), state)
            weights = head(state)
            outputs.append(weights)
            if i < len(self.codes):
                previous = self.codes[i](weights)
        return torch.cat(outputs, dim=1)

    def forward(self, plan):
        return self.mean + self.normalized(plan) * self.units
