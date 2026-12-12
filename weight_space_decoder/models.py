"""The weight autoencoder, causal LoRA decoder and text-conditioned planner."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass(frozen=True)
class ModelConfig:
    d_model: int = 256
    heads: int = 8
    codec_layers: int = 2
    decoder_layers: int = 4
    planner_layers: int = 4
    latent_tokens: int = 8
    latent_dim: int = 128
    dropout: float = 0.1
    diffusion_steps: int = 100

    def __post_init__(self) -> None:
        if self.heads < 1 or self.d_model < 2 or self.d_model % self.heads:
            raise ValueError("d_model must be at least two and divisible by heads")
        if min(self.codec_layers, self.decoder_layers, self.planner_layers) < 1:
            raise ValueError("Each Transformer must have at least one layer")
        if min(self.latent_tokens, self.latent_dim, self.diffusion_steps) < 1:
            raise ValueError("Latent dimensions and diffusion steps must be positive")
        if not 0 <= self.dropout < 1:
            raise ValueError("dropout must be in [0, 1)")


class _GrowingKVCache:
    """Keep previous attention keys and values connected to their gradients."""

    def __init__(self, empty: Tensor) -> None:
        self.key = empty
        self.value = empty

    def append(self, key: Tensor, value: Tensor) -> tuple[Tensor, Tensor]:
        # Earlier attention operations still need their original tensors for backward.
        self.key = torch.cat((self.key, key), dim=2)
        self.value = torch.cat((self.value, value), dim=2)
        return self.key, self.value


class _CausalDecoderBlock(nn.Module):
    """Share projections between parallel training and cached generation."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        width = config.d_model
        self.heads = config.heads
        self.head_dim = width // self.heads
        self.dropout = config.dropout
        self.self_norm = nn.LayerNorm(width)
        self.self_qkv = nn.Linear(width, 3 * width)
        self.self_out = nn.Linear(width, width)
        self.cross_norm = nn.LayerNorm(width)
        self.cross_q = nn.Linear(width, width)
        self.cross_kv = nn.Linear(width, 2 * width)
        self.cross_out = nn.Linear(width, width)
        self.feed_forward = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, 4 * width),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(4 * width, width),
        )
        self.residual_dropout = nn.Dropout(config.dropout)

    def _split_heads(self, features: Tensor) -> Tensor:
        batch, length, _ = features.shape
        return features.reshape(batch, length, self.heads, self.head_dim).transpose(1, 2)

    def _attention(self, query: Tensor, key: Tensor, value: Tensor, causal: bool = False) -> Tensor:
        attended = F.scaled_dot_product_attention(
            query, key, value, dropout_p=self.dropout if self.training else 0, is_causal=causal
        )
        return attended.transpose(1, 2).flatten(2)

    def memory_keys(self, memory: Tensor) -> tuple[Tensor, Tensor]:
        key, value = self.cross_kv(memory).chunk(2, dim=-1)
        return self._split_heads(key), self._split_heads(value)

    def forward(
        self,
        features: Tensor,
        memory_keys: tuple[Tensor, Tensor],
        cache: tuple[Tensor, Tensor] | _GrowingKVCache | None = None,
        position: int = 0,
    ) -> Tensor:
        query, key, value = self.self_qkv(self.self_norm(features)).chunk(3, dim=-1)
        query, key, value = (self._split_heads(features) for features in (query, key, value))
        if isinstance(cache, _GrowingKVCache):
            key, value = cache.append(key, value)
        elif cache is not None:
            key_cache, value_cache = cache
            key_cache[:, :, position : position + 1].copy_(key)
            value_cache[:, :, position : position + 1].copy_(value)
            # A generated token can attend to every cached position, including itself.
            key = key_cache[:, :, : position + 1]
            value = value_cache[:, :, : position + 1]
        attended = self._attention(query, key, value, causal=cache is None)
        features = features + self.residual_dropout(self.self_out(attended))

        query = self._split_heads(self.cross_q(self.cross_norm(features)))
        attended = self._attention(query, *memory_keys)
        features = features + self.residual_dropout(self.cross_out(attended))
        return features + self.residual_dropout(self.feed_forward(features))


class WeightCodec(nn.Module):
    """Learn a compact plan from adapter tokens and reconstruct the same adapter."""

    def __init__(self, config: ModelConfig, token_count: int, token_width: int) -> None:
        super().__init__()
        if min(token_count, token_width) < 1:
            raise ValueError("Adapter token count and width must be positive")
        width = config.d_model
        self.token_count = token_count
        self.token_width = token_width

        self.encode_tokens = nn.Linear(token_width, width)
        self.encoder_positions = nn.Parameter(torch.randn(token_count, width) * 0.02)
        self.encoder_layers = nn.ModuleList(
            nn.TransformerEncoderLayer(
                width, config.heads, 4 * width, config.dropout, activation="gelu",
                batch_first=True, norm_first=True,
            )
            for _ in range(config.codec_layers)
        )
        self.encoder_norm = nn.LayerNorm(width)
        self.plan_queries = nn.Parameter(torch.randn(config.latent_tokens, width) * 0.02)
        self.pool = nn.MultiheadAttention(width, config.heads, config.dropout, batch_first=True)
        self.to_latent = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, config.latent_dim))

        self.decode_tokens = nn.Linear(token_width, width)
        self.start_token = nn.Parameter(torch.randn(1, 1, width) * 0.02)
        self.decoder_positions = nn.Parameter(torch.randn(token_count, width) * 0.02)
        self.latent_positions = nn.Parameter(torch.randn(config.latent_tokens, width) * 0.02)
        self.from_latent = nn.Linear(config.latent_dim, width)
        self.decoder_layers = nn.ModuleList(
            _CausalDecoderBlock(config) for _ in range(config.decoder_layers)
        )
        self.to_values = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, token_width))

    def encode(self, tokens: Tensor) -> Tensor:
        """Map continuous weight tokens [B, T, C] to planning vectors [B, K, Z]."""
        features = self.encode_tokens(tokens) + self.encoder_positions
        for layer in self.encoder_layers:
            features = layer(features)
        features = self.encoder_norm(features)
        queries = self.plan_queries.expand(tokens.size(0), -1, -1)
        pooled, _ = self.pool(queries, features, features, need_weights=False)
        return self.to_latent(queries + pooled)

    def _memory(self, latents: Tensor) -> Tensor:
        return self.from_latent(latents) + self.latent_positions

    def decode(self, tokens: Tensor, latents: Tensor) -> Tensor:
        """Predict token i from the plan and ground-truth tokens strictly before i."""
        start = self.start_token.expand(tokens.size(0), -1, -1)
        features = torch.cat((start, self.decode_tokens(tokens[:, :-1])), dim=1)
        features = features + self.decoder_positions
        memory = self._memory(latents)
        for layer in self.decoder_layers:
            features = layer(features, layer.memory_keys(memory))
        return self.to_values(features)

    @torch.no_grad()
    def generate(self, latents: Tensor, mask: Tensor) -> Tensor:
        """Generate one token at a time, zeroing padding before feeding it back."""
        return self.generate_tokens(latents, mask)

    def generate_tokens(self, latents: Tensor, mask: Tensor) -> Tensor:
        """Run the causal decoder with the caller's gradient setting."""
        if self.training:
            raise RuntimeError("Call eval() on the codec before generating weights")
        if mask.shape != (self.token_count, self.token_width):
            raise ValueError("Generation mask must have shape [token_count, token_width]")
        mask = mask.to(device=latents.device, dtype=torch.bool)
        batch = latents.size(0)
        memory = self._memory(latents)
        memory_keys = [layer.memory_keys(memory) for layer in self.decoder_layers]
        caches = []
        for key, value in memory_keys:
            if torch.is_grad_enabled():
                empty_shape = (batch, key.size(1), 0, key.size(-1))
                caches.append(_GrowingKVCache(key.new_empty(empty_shape)))
            else:
                cache_shape = (batch, key.size(1), self.token_count, key.size(-1))
                caches.append((key.new_empty(cache_shape), value.new_empty(cache_shape)))

        outputs = []
        next_embedding = self.start_token.expand(batch, -1, -1)
        for position in range(self.token_count):
            features = next_embedding + self.decoder_positions[position]
            for layer, keys, cache in zip(self.decoder_layers, memory_keys, caches):
                features = layer(features, keys, cache, position)
            token = self.to_values(features).masked_fill(~mask[position], 0)
            outputs.append(token)
            next_embedding = self.decode_tokens(token)
        return torch.cat(outputs, dim=1)


class LatentDiffusion(nn.Module):
    """Denoise learned plans while attending to frozen text features."""

    def __init__(self, config: ModelConfig, text_dim: int, *, pooled_text: bool = False) -> None:
        super().__init__()
        self.config = config
        self.pooled_text = pooled_text
        width = config.d_model
        self.latent_input = nn.Linear(config.latent_dim, width)
        self.text_input = nn.Linear(text_dim, width)
        self.positions = nn.Parameter(torch.randn(config.latent_tokens, width) * 0.02)
        self.time_projection = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width))
        self.denoiser_layers = nn.ModuleList(
            nn.TransformerDecoderLayer(
                width, config.heads, 4 * width, config.dropout, activation="gelu",
                batch_first=True, norm_first=True,
            )
            for _ in range(config.planner_layers)
        )
        self.output = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, config.latent_dim))

        half_width = width // 2
        frequencies = torch.exp(
            -math.log(10_000) * torch.arange(half_width, dtype=torch.float32) / max(1, half_width - 1)
        )
        self.register_buffer("frequencies", frequencies)
        time_grid = torch.linspace(0, 1, config.diffusion_steps + 1, dtype=torch.float64)
        cosine = torch.cos((time_grid + 0.008) / 1.008 * math.pi / 2).square()
        betas = (1 - cosine[1:] / cosine[:-1]).clamp(max=0.999)
        alpha_bar = torch.cat((torch.ones(1, dtype=betas.dtype), (1 - betas).cumprod(0)))
        self.register_buffer("alpha_bar", alpha_bar.float())

    def forward(self, noisy: Tensor, steps: Tensor, text: Tensor, text_mask: Tensor) -> Tensor:
        """Return the predicted diffusion velocity [B, K, Z] at steps [B]."""
        angles = steps[:, None].float() * self.frequencies
        time = torch.cat((angles.sin(), angles.cos()), dim=-1)
        time = F.pad(time, (0, self.config.d_model % 2)).to(dtype=noisy.dtype)
        time = self.time_projection(time)[:, None]
        features = self.latent_input(noisy) + self.positions + time
        memory = self.text_input(text)
        padding = ~text_mask.bool()
        if self.pooled_text:
            # With only one key every attention weight would be one. Give each
            # plan position a choice between the description and the noise level.
            memory = torch.cat((memory, time), dim=1)
            padding = F.pad(padding, (0, 1), value=False)
        for layer in self.denoiser_layers:
            features = layer(features, memory, memory_key_padding_mask=padding)
        return self.output(features)

    def loss(
        self,
        latents: Tensor,
        text: Tensor,
        text_mask: Tensor,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        random_device = latents.device if generator is None else generator.device
        steps = torch.randint(
            1, self.config.diffusion_steps + 1, (latents.size(0),),
            device=random_device, generator=generator,
        ).to(latents.device)
        noise = torch.randn(
            latents.shape, dtype=latents.dtype, device=random_device, generator=generator
        ).to(latents.device)
        alpha = self.alpha_bar[steps, None, None]
        clean_scale = alpha.sqrt()
        noise_scale = (1 - alpha).sqrt()
        noisy = clean_scale * latents + noise_scale * noise
        target = clean_scale * noise - noise_scale * latents
        prediction = self(noisy, steps, text, text_mask)
        return F.mse_loss(prediction.float(), target.float())

    @torch.no_grad()
    def sample(
        self,
        text: Tensor,
        text_mask: Tensor,
        steps: int | None = None,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        """Follow a deterministic DDIM update, including when some steps are skipped."""
        return self.sample_latents(text, text_mask, steps, generator)

    def sample_latents(
        self, text: Tensor, text_mask: Tensor, steps: int | None = None,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        """Run the DDIM sampler with the caller's gradient setting."""
        if self.training:
            raise RuntimeError("Call eval() on the planner before sampling")
        total = self.config.diffusion_steps
        steps = total if steps is None else steps
        if not 1 <= steps <= total:
            raise ValueError(f"Sampling steps must be between 1 and {total}")
        shape = (text.size(0), self.config.latent_tokens, self.config.latent_dim)
        random_device = text.device if generator is None else generator.device
        noisy = torch.randn(shape, device=random_device, dtype=text.dtype, generator=generator)
        noisy = noisy.to(text.device)
        schedule = torch.linspace(total, 0, steps + 1, device="cpu").round().int().tolist()
        for current, following in zip(schedule, schedule[1:]):
            times = torch.full((text.size(0),), current, device=text.device, dtype=torch.long)
            velocity = self(noisy, times, text, text_mask)
            alpha = self.alpha_bar[current]
            next_alpha = self.alpha_bar[following]
            clean_scale = alpha.sqrt()
            noise_scale = (1 - alpha).sqrt()
            clean = clean_scale * noisy - noise_scale * velocity
            noise = noise_scale * noisy + clean_scale * velocity
            noisy = next_alpha.sqrt() * clean + (1 - next_alpha).sqrt() * noise
        return noisy
