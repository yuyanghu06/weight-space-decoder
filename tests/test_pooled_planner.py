import unittest

import torch
from torch.nn import functional as F

from weight_space_decoder.models import LatentDiffusion, ModelConfig


class PooledPlannerTests(unittest.TestCase):
    def test_description_changes_denoising_and_cross_attention_query_learns(self):
        torch.manual_seed(17)
        config = ModelConfig(d_model=12, heads=3, latent_tokens=2, latent_dim=4,
                             planner_layers=1, diffusion_steps=3, dropout=0)
        planner = LatentDiffusion(config, 256, pooled_text=True)
        descriptions = F.normalize(torch.randn(2, 1, 256), dim=-1)
        mask = torch.ones(2, 1, dtype=torch.bool)
        noisy = torch.randn(1, 2, 4).expand(2, -1, -1)
        steps = torch.ones(2, dtype=torch.long)

        predictions = planner(noisy, steps, descriptions, mask)
        self.assertFalse(torch.allclose(predictions[0], predictions[1]))
        loss = planner.loss(noisy, descriptions, mask, generator=torch.Generator().manual_seed(17))
        loss.backward()
        attention = planner.denoiser_layers[0].multihead_attn
        query, key, value = attention.in_proj_weight.grad.chunk(3)
        for gradient in (query, key, value, planner.text_input.weight.grad):
            self.assertTrue(torch.isfinite(gradient).all())
            self.assertGreater(gradient.norm().item(), 0.0)
