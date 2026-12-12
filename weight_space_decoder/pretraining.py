"""Pretrain an adapter autoencoder, then a description-conditioned latent planner."""

from dataclasses import replace
from pathlib import Path

import torch

from .adapters import AdapterSchema
from .training import TrainingConfig, _train_warmup


def pretrain(
    manifest: Path,
    schema: AdapterSchema,
    config: TrainingConfig,
    output: Path,
    device: torch.device,
    *,
    embedding_dim: int | None = None,
) -> Path:
    """Save the trained codec and a ready-to-sample generator in a new directory.

    Each original adapter supplies the target for the weight autoencoder. Once
    trained, the frozen encoder supplies compact targets for the diffusion model.
    The planner receives a single pooled EmbeddingGemma vector per description.
    """
    text = replace(
        config.text,
        representation="pooled",
        embedding_dim=config.text.embedding_dim if embedding_dim is None else embedding_dim,
    )
    return _train_warmup(
        manifest, schema, replace(config, text=text), output, device,
        generator_filename="generator.pt", canonicalize_targets=True,
    )
