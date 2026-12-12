"""Dense residual text conditioner for the full SmolVLA generator."""

from contextlib import nullcontext
import math

import torch
from torch import nn


class ResidualGenerator(nn.Module):
    """Transform a pooled text vector into the diffusion planner's conditioning input."""

    def __init__(self, text_width, hidden, output_width, depth, expansion):
        super().__init__()
        self.input = nn.Linear(text_width, hidden)
        self.blocks = nn.ModuleList(
            nn.Sequential(
                nn.LayerNorm(hidden),
                nn.Linear(hidden, expansion),
                nn.SiLU(),
                nn.Linear(expansion, hidden),
            )
            for _ in range(depth)
        )
        self.scale = 1 / math.sqrt(depth)
        self.norm = nn.LayerNorm(hidden)
        self.output = nn.Linear(hidden, output_width)

    def forward(self, text):
        # Keep the learned weights and the planner in FP32. Only the dense
        # conditioner uses reduced precision for large training batches.
        use_bf16 = (self.training and torch.is_grad_enabled() and text.is_cuda
                    and text.ndim == 2 and len(text) > 1 and torch.cuda.is_bf16_supported())
        with torch.autocast("cuda", dtype=torch.bfloat16) if use_bf16 else nullcontext():
            hidden = self.input(text)
            for block in self.blocks:
                hidden = hidden + self.scale * block(hidden)
            return self.output(self.norm(hidden)).float()
