"""Learn a continuous movement plan from a description and Gaussian noise."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class _Residual(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.update = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Linear(width, width),
        )

    def forward(self, x):
        return x + self.update(x)


class DiffusionPlanner(nn.Module):
    """Encode text once and predict the clean plan at each cosine noise level."""

    def __init__(self, text=384, plan=32, *, hidden=3200, width=512, blocks=3, denoise_blocks=1):
        super().__init__()
        self.text = nn.Sequential(
            nn.Linear(text, hidden),
            *(_Residual(hidden) for _ in range(blocks)),
            nn.LayerNorm(hidden),
            nn.Linear(hidden, width),
        )
        self.noisy = nn.Linear(plan + 2, width)
        self.out = nn.Sequential(
            *(_Residual(width) for _ in range(denoise_blocks)),
            nn.LayerNorm(width),
            nn.Linear(width, plan),
        )

    def condition(self, text):
        """Project a batch of text embeddings to the denoiser width."""
        return self.text(text)

    def denoise(self, noisy, theta, condition):
        """Predict clean plans given one noise angle in radians per row, shaped [B, 1]."""
        inputs = torch.cat((noisy, theta.sin(), theta.cos()), dim=-1)
        return self.out(self.noisy(inputs) + condition)

    def objective(self, clean, text):
        """Train on uniformly sampled angles with independent Gaussian noise."""
        theta = torch.rand(len(clean), 1, device=clean.device, dtype=clean.dtype) * (math.pi / 2)
        noisy = theta.cos() * clean + theta.sin() * torch.randn_like(clean)
        return F.mse_loss(self.denoise(noisy, theta, self.condition(text)), clean)

    def sample(self, text, noise, steps=8):
        """Differentiable deterministic DDIM from the supplied Gaussian starting state."""
        if steps < 1:
            raise ValueError("Denoising requires at least one step")
        condition = self.condition(text)
        grid = torch.linspace(math.pi / 2, 0, steps + 1, device=noise.device, dtype=noise.dtype)
        angles = grid[:, None, None].expand(-1, len(noise), 1)
        x = noise
        for i in range(steps):
            theta, following = angles[i], angles[i + 1]
            clean = self.denoise(x, theta, condition)
            epsilon = (x - theta.cos() * clean) / theta.sin()
            x = following.cos() * clean + following.sin() * epsilon
        return x
