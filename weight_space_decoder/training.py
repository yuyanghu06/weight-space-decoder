"""Warm up the codec and planner, then train them together on adapter pairs."""

from dataclasses import asdict, dataclass, field, replace
import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader

from .adapters import AdapterLayout, AdapterSchema, delta_loss, save_adapter
from .data import AdapterDataset
from .models import LatentDiffusion, ModelConfig, WeightCodec
from .text import PromptEncoder, TextConfig


@dataclass(frozen=True)
class TrainingConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    text: TextConfig = field(default_factory=TextConfig)
    token_width: int = 2048
    batch_size: int = 4
    codec_epochs: int = 60
    planner_epochs: int = 200
    codec_lr: float = 0.0003
    planner_lr: float = 0.0003
    history_dropout: float = 0.5
    delta_weight: float = 0.1
    seed: int = 17

    @classmethod
    def from_dict(cls, values: dict):
        values = dict(values)
        text = dict(values.pop("text", {}))
        # Older configurations used a fixed width for both padding and truncation.
        text.pop("max_length", None)
        return cls(ModelConfig(**values.pop("model", {})), TextConfig(**text), **values)

    def __post_init__(self):
        if min(self.token_width, self.batch_size, self.codec_epochs, self.planner_epochs) < 1:
            raise ValueError("Token width, batch size and epoch counts must be positive")
        losses = (self.codec_lr, self.planner_lr, self.delta_weight)
        if not all(math.isfinite(value) for value in losses) or min(losses[:2]) <= 0 or self.delta_weight < 0:
            raise ValueError("Learning rates must be positive and the delta loss weight must be nonnegative")
        if not 0 <= self.history_dropout < 1:
            raise ValueError("history_dropout must be in [0, 1)")


def _average(batches):
    count = 0
    total = 0.0
    for loss, batch_size in batches:
        count += batch_size
        total += float(loss.detach()) * batch_size
    return total / count


def _step(loss, optimizer, model):
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
    optimizer.step()


def _log(**metrics):
    print(json.dumps(metrics, allow_nan=False), flush=True)


def _save_checkpoint(path: Path, payload: dict) -> None:
    with NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
        pending = Path(temporary.name)
    try:
        torch.save(payload, pending)
        os.replace(pending, path)
    finally:
        pending.unlink(missing_ok=True)


@torch.no_grad()
def _weighted_rms(loader, mask):
    total = 0.0
    count = 0
    for _, tokens in loader:
        total += float(tokens.double().square().sum())
        count += len(tokens)
    rms = math.sqrt(total / (count * int(mask.sum())))
    if not math.isfinite(rms) or rms <= 0:
        raise ValueError("Training adapters must contain finite, nonzero values")
    return rms


def _codec_epoch(codec, loader, optimizer, layout, mask, rms, config, device):
    def batches():
        for _, tokens in loader:
            tokens = tokens.to(device) / rms
            plan = codec.encode(tokens)
            erase = torch.rand(tokens.shape[:2], device=device) < config.history_dropout
            decoder_inputs = tokens.masked_fill(erase.unsqueeze(-1), 0)
            predicted = codec.decode(decoder_inputs, plan).masked_fill(~mask, 0)
            loss = (predicted - tokens).square().sum() / (len(tokens) * mask.sum())
            if config.delta_weight:
                loss = loss + config.delta_weight * delta_loss(layout.unpack(predicted), layout.unpack(tokens))
            _step(loss, optimizer, codec)
            yield loss, len(tokens)

    return _average(batches())


@torch.no_grad()
def _encode_dataset(loader, codec, encoder, rms, device):
    latents, features = [], []
    for prompts, tokens in loader:
        latents.append(codec.encode(tokens.to(device) / rms).cpu())
        text, mask = encoder(prompts)
        features.extend(row[valid] for row, valid in zip(text.cpu(), mask.bool().cpu(), strict=True))
    return torch.cat(latents), features


def _collate_plans(batch):
    latents, features = zip(*batch)
    text = pad_sequence(features, batch_first=True)
    lengths = torch.tensor([len(row) for row in features])
    mask = torch.arange(text.size(1)) < lengths[:, None]
    return torch.stack(latents), text, mask


def _planner_epoch(planner, loader, device, optimizer=None, generator=None):
    with torch.set_grad_enabled(optimizer is not None):
        def batches():
            for batch in loader:
                latents, text, text_mask = (value.to(device) for value in batch)
                loss = planner.loss(latents, text, text_mask, generator=generator)
                if optimizer is not None:
                    _step(loss, optimizer, planner)
                yield loss, len(latents)

        return _average(batches())


def train(manifest: Path, schema: AdapterSchema, config: TrainingConfig, output: Path, device: torch.device) -> None:
    from .joint import train_joint

    checkpoint = _train_warmup(manifest, schema, config, output, device)
    train_joint(checkpoint, manifest, output, device, output_prepared=True)


def _train_warmup(
    manifest: Path, schema: AdapterSchema, config: TrainingConfig, output: Path, device: torch.device,
    *, generator_filename: str = "warmup-generator.pt", canonicalize_targets: bool = False,
) -> Path:
    torch.manual_seed(config.seed)
    layout = AdapterLayout(schema, config.token_width)
    train_data = AdapterDataset(manifest, schema, layout, "train", canonicalize_targets=canonicalize_targets)
    val_data = AdapterDataset(manifest, schema, layout, "val", canonicalize_targets=canonicalize_targets)
    output.mkdir(parents=True, exist_ok=False)
    train_scan = DataLoader(train_data, batch_size=config.batch_size)
    val_scan = DataLoader(val_data, batch_size=config.batch_size)
    train_loader = DataLoader(train_data, batch_size=config.batch_size, shuffle=True)
    mask = layout.mask.to(device)
    rms = _weighted_rms(train_scan, layout.mask)
    _log(stage="data", conditioning_field=train_data.conditioning_field,
         train_examples=len(train_data), val_examples=len(val_data), factor_rms=rms,
         tokens=layout.token_count, token_width=layout.token_width, device=str(device))

    codec = WeightCodec(config.model, layout.token_count, layout.token_width).to(device)
    optimizer = torch.optim.AdamW(codec.parameters(), lr=config.codec_lr)
    for epoch in range(1, config.codec_epochs + 1):
        loss = _codec_epoch(codec, train_loader, optimizer, layout, mask, rms, config, device)
        _log(stage="codec", epoch=epoch, train_loss=loss)
    del optimizer
    codec.eval().requires_grad_(False)
    checkpoint = {
        "version": 1,
        "conditioning_field": train_data.conditioning_field,
        "canonicalize_targets": canonicalize_targets,
        "schema": schema.to_dict(),
        "config": asdict(config),
        "factor_rms": rms,
        "codec": codec.state_dict(),
    }
    _save_checkpoint(output / "codec.pt", checkpoint)

    encoder = PromptEncoder(config.text, device)
    train_latents, train_text = _encode_dataset(train_scan, codec, encoder, rms, device)
    val_latents, val_text = _encode_dataset(val_scan, codec, encoder, rms, device)
    del encoder
    mean = train_latents.mean(dim=(0, 1), keepdim=True)
    std = train_latents.std(dim=(0, 1), correction=0, keepdim=True).clamp_min(1e-4)
    train_vectors = list(zip((train_latents - mean) / std, train_text, strict=True))
    val_vectors = list(zip((val_latents - mean) / std, val_text, strict=True))
    train_loader = DataLoader(train_vectors, batch_size=config.batch_size, shuffle=True, collate_fn=_collate_plans)
    val_loader = DataLoader(val_vectors, batch_size=config.batch_size, collate_fn=_collate_plans)

    text_dim = train_text[0].size(-1)
    planner = LatentDiffusion(config.model, text_dim, pooled_text=config.text.representation == "pooled").to(device)
    optimizer = torch.optim.AdamW(planner.parameters(), lr=config.planner_lr)
    checkpoint.update(latent_mean=mean, latent_std=std, text_dim=text_dim)
    best_loss = math.inf
    generator_path = output / generator_filename
    for epoch in range(1, config.planner_epochs + 1):
        planner.train()
        train_loss = _planner_epoch(planner, train_loader, device, optimizer)
        planner.eval()
        validation_rng = torch.Generator().manual_seed(config.seed)
        val_loss = _planner_epoch(planner, val_loader, device, generator=validation_rng)
        _log(stage="planner", epoch=epoch, train_loss=train_loss, val_loss=val_loss)
        if val_loss < best_loss:
            best_loss = val_loss
            checkpoint.update(planner=planner.state_dict(), planner_epoch=epoch)
            _save_checkpoint(generator_path, checkpoint)
    return generator_path


def _load_generator_weights(path, device):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state.get("version") != 1 or "planner" not in state:
        raise ValueError("Expected a trained generator.pt checkpoint")
    schema = AdapterSchema.from_dict(state["schema"])
    config = TrainingConfig.from_dict(state["config"])
    state["config"] = asdict(config)
    layout = AdapterLayout(schema, config.token_width)
    codec = WeightCodec(config.model, layout.token_count, layout.token_width).to(device).eval()
    codec.load_state_dict(state["codec"])
    planner = LatentDiffusion(config.model, state["text_dim"],
                              pooled_text=config.text.representation == "pooled").to(device).eval()
    planner.load_state_dict(state["planner"])
    return state, schema, layout, codec, planner


def _load_generator(path, device):
    state, schema, layout, codec, planner = _load_generator_weights(path, device)
    encoder = PromptEncoder(TrainingConfig.from_dict(state["config"]).text, device)
    return state, schema, layout, codec, planner, encoder


def refit_text_encoder(checkpoint: Path, manifest: Path, output: Path, device: torch.device,
                       text_config: TextConfig, *, epochs: int = 5, lr_scale: float = 0.2) -> dict:
    """Refit a new text input and the two learned heads against the original adapters."""
    from .joint import _fit_joint

    state, schema, layout, codec, planner = _load_generator_weights(checkpoint, device)
    original = TrainingConfig.from_dict(state["config"])
    config = replace(original, text=text_config)
    canonicalize_targets = state.get("canonicalize_targets", False)
    train_data = AdapterDataset(manifest, schema, layout, "train", canonicalize_targets=canonicalize_targets)
    val_data = AdapterDataset(manifest, schema, layout, "val", canonicalize_targets=canonicalize_targets)
    encoder = PromptEncoder(text_config, device)
    features, _ = encoder([train_data.records[0].conditioning_text])
    width = features.size(-1)
    # Hidden coordinates change with the encoder, even when widths happen to agree.
    torch.manual_seed(config.seed)
    planner.text_input = torch.nn.Linear(width, planner.text_input.out_features).to(device)
    planner.pooled_text = text_config.representation == "pooled"
    state["encoder_refit"] = {
        "source_checkpoint": str(checkpoint), "original_text": asdict(original.text),
        "original_text_dim": state["text_dim"], "original_joint_epoch": state.get("joint_epoch", 0),
        "original_text_only_epoch": state.get("text_only_epoch", 0),
    }
    for key in ("joint_epoch", "joint_training", "text_only_epoch", "text_only_training"):
        state.pop(key, None)
    state.update(config=asdict(config), text_dim=width)
    _log(stage="encoder_refit", text=asdict(text_config), text_dim=width, **state["encoder_refit"])
    return _fit_joint(checkpoint, output, device, state, layout, codec, planner, encoder,
                      train_data, val_data, epochs=epochs, lr_scale=lr_scale)


def _generate_tokens(state, layout, codec, planner, features, text_mask, steps, seed):
    if steps is None:
        steps = min(20, planner.config.diffusion_steps)
    generator = torch.Generator().manual_seed(seed)
    latents = planner.sample(features, text_mask, steps=steps, generator=generator)
    latents = latents * state["latent_std"].to(latents) + state["latent_mean"].to(latents)
    return codec.generate(latents, layout.mask) * state["factor_rms"]


@torch.no_grad()
def generate(checkpoint: Path, prompt: str, output: Path, device: torch.device, steps=None, seed=17) -> None:
    if output.exists():
        raise FileExistsError(f"Choose a new adapter output path: {output}")
    state, schema, layout, codec, planner, encoder = _load_generator(checkpoint, device)
    features, text_mask = encoder([prompt])
    tokens = _generate_tokens(state, layout, codec, planner, features, text_mask, steps, seed)
    save_adapter(output, layout.unpack(tokens[0].cpu()), schema=schema)


@torch.no_grad()
def evaluate(checkpoint: Path, manifest: Path, device: torch.device, steps=None, seed=17) -> dict:
    state, schema, layout, codec, planner, encoder = _load_generator(checkpoint, device)
    records = []
    val_data = AdapterDataset(manifest, schema, layout, "val",
                              canonicalize_targets=state.get("canonicalize_targets", False))
    for prompt, target in val_data:
        target = target.to(device).unsqueeze(0) / state["factor_rms"]
        oracle_plan = codec.encode(target)
        oracle_reconstruction = codec.generate(oracle_plan, layout.mask)
        features, text_mask = encoder([prompt])
        generated = _generate_tokens(state, layout, codec, planner, features, text_mask, steps, seed)
        generated = generated / state["factor_rms"]
        target_factors = layout.unpack(target)
        row = {
            "prompt": prompt,
            "codec_delta_error": float(delta_loss(layout.unpack(oracle_reconstruction), target_factors)),
            "generated_delta_error": float(delta_loss(layout.unpack(generated), target_factors)),
            "zero_delta_error": float(delta_loss(layout.unpack(torch.zeros_like(target)), target_factors)),
        }
        records.append(row)
    return {
        "val_examples": len(records),
        "conditioning_field": val_data.conditioning_field,
        "planner_epoch": state["planner_epoch"],
        "joint_epoch": state.get("joint_epoch", 0),
        **({"text_only_epoch": state["text_only_epoch"]} if "text_only_epoch" in state else {}),
        "seed": seed,
        "codec_delta_error": sum(row["codec_delta_error"] for row in records) / len(records),
        "generated_delta_error": sum(row["generated_delta_error"] for row in records) / len(records),
        "zero_delta_error": sum(row["zero_delta_error"] for row in records) / len(records),
        "records": records,
    }
