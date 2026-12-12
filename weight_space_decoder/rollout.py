"""Generate normalized adapter tokens directly from a task's text features."""

import torch
from torch import Tensor

from .models import LatentDiffusion, WeightCodec


def rollout_tokens(
    planner: LatentDiffusion, codec: WeightCodec, features: Tensor, text_mask: Tensor,
    value_mask: Tensor, latent_mean: Tensor, latent_std: Tensor, *,
    steps: int, generator: torch.Generator,
) -> Tensor:
    """Run every sampling and decoding step, preserving gradients when enabled.

    The planner starts from noise. The decoder sees only the resulting plan and
    its own earlier predictions. Output uses the codec's normalized factor units.
    """
    latents = planner.sample_latents(features, text_mask, steps=steps, generator=generator)
    plan = latents * latent_std.to(latents) + latent_mean.to(latents)
    return codec.generate_tokens(plan, value_mask)
