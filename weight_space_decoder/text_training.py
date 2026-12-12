"""Fit the generator to the matrix update it produces from a prompt alone."""

from itertools import count
import math
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

from .adapters import delta_loss
from .data import AdapterDataset
from .joint import _decoder_parameters, _positive_norm
from .rollout import rollout_tokens
from .training import TrainingConfig, _generate_tokens, _load_generator, _log, _save_checkpoint


def _adapter_error(layout, generated, reference, factor_rms):
    target = reference.to(generated) / factor_rms
    return delta_loss(layout.unpack(generated), layout.unpack(target))


class _CommandHintDataset(Dataset):
    """Add demonstration commands to a changing subset of training examples."""

    def __init__(self, data: AdapterDataset, seed: int):
        self.data = data
        self.generator = torch.Generator().manual_seed(seed)
        self.hinted_indices: set[int] = set()
        self.hinted_texts = []
        for record in data.records:
            if record.conditioning_field == "prompt" or record.prompt is None:
                raise ValueError("Hint fading requires a task description and a separate prompt on every training example")
            self.hinted_texts.append(f"{record.conditioning_text}\nDemonstration command: {record.prompt}")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        text, tokens = self.data[index]
        if index in self.hinted_indices:
            text = self.hinted_texts[index]
        return text, tokens

    def set_hint_fraction(self, fraction: float) -> int:
        size = round(len(self) * fraction)
        order = torch.randperm(len(self), generator=self.generator)
        self.hinted_indices = set(order[:size].tolist())
        return size


@torch.no_grad()
def _validate(state, layout, codec, planner, encoder, data, steps, seed):
    records = []
    for prompt, reference in data:
        features, text_mask = encoder([prompt])
        generated = _generate_tokens(state, layout, codec, planner, features, text_mask, steps, seed)
        score = _adapter_error(
            layout, generated / state["factor_rms"], reference.unsqueeze(0), state["factor_rms"]
        ).item()
        if not math.isfinite(score):
            raise RuntimeError(f"Nonfinite generated adapter error for {prompt!r}")
        records.append({"prompt": prompt, "generated_delta_error": score})
    return {
        "generated_delta_error": sum(row["generated_delta_error"] for row in records) / len(records),
        "records": records,
    }


def train_text_only(
    checkpoint: Path, manifest: Path, output: Path, device: torch.device, *,
    hint_fade_epochs: int | None = None, epochs: int | None = None, lr_scale: float = 1.0,
) -> dict:
    """Train on full generated updates, optionally fading text hints over a fixed run."""
    if hint_fade_epochs is not None and hint_fade_epochs < 2:
        raise ValueError("Hint fading requires at least two epochs")
    if epochs is not None and (epochs < 1 or hint_fade_epochs is not None):
        raise ValueError("Use a positive epoch count and select either fixed epochs or fading hints")
    duration = epochs if epochs is not None else hint_fade_epochs
    if not math.isfinite(lr_scale) or lr_scale <= 0:
        raise ValueError("lr_scale must be finite and positive")
    state, schema, layout, codec, planner, encoder = _load_generator(checkpoint, device)
    config = TrainingConfig.from_dict(state["config"])
    canonical = state.get("canonicalize_targets", False)
    train_data = AdapterDataset(manifest, schema, layout, "train", canonicalize_targets=canonical)
    val_data = AdapterDataset(manifest, schema, layout, "val", canonicalize_targets=canonical)
    hints = _CommandHintDataset(train_data, config.seed + 4) if hint_fade_epochs is not None else None
    output.mkdir(parents=True, exist_ok=False)

    # Keep generation identical to inference, including disabling dropout.
    # eval() permits gradients through the planner and decoder.
    planner.eval()
    decoder_parameters = _decoder_parameters(codec)
    planner_parameters = list(planner.parameters())
    parameters = planner_parameters + decoder_parameters
    planner_lr = config.planner_lr * lr_scale
    codec_lr = config.codec_lr * lr_scale
    optimizer = torch.optim.AdamW([
        {"params": planner_parameters, "lr": planner_lr},
        {"params": decoder_parameters, "lr": codec_lr},
    ], weight_decay=0.0)
    train_loader = DataLoader(
        train_data if hints is None else hints, batch_size=1, shuffle=True,
        generator=torch.Generator().manual_seed(config.seed + 1),
    )
    train_noise = torch.Generator().manual_seed(config.seed + 3)
    validation_seed = 17
    steps = min(20, planner.config.diffusion_steps)
    value_mask = layout.mask.to(device)
    latent_mean = state["latent_mean"].to(device)
    latent_std = state["latent_std"].to(device)
    initial_epoch = state.get("text_only_epoch", 0)
    baseline = _validate(state, layout, codec, planner, encoder, val_data, steps, validation_seed)
    initial_train_eval = _validate(state, layout, codec, planner, encoder, train_data, steps, validation_seed)
    run_settings = {
        "planner_lr": planner_lr, "codec_lr": codec_lr, "lr_scale": lr_scale,
        "hint_fade_epochs": hint_fade_epochs, "epochs": duration,
    }
    metadata = {
        **run_settings,
        "conditioning_field": train_data.conditioning_field,
        "source_checkpoint": str(checkpoint),
        "start_mode": "warm-start-from-weights",
        "objective": "generated_delta_error",
        "initial_epoch": initial_epoch,
        "baseline": baseline,
        "validation_seed": validation_seed,
        "sampling_steps": steps,
        "train_noise_seed": config.seed + 3,
        "batch_size": 1,
    }

    def save(epoch, validation, filename="generator.pt"):
        _save_checkpoint(output / filename, {
            **state,
            "conditioning_field": (state.get("conditioning_field", "prompt") if epoch == initial_epoch
                                   else train_data.conditioning_field),
            "planner": planner.state_dict(),
            "codec": codec.state_dict(),
            "text_only_epoch": epoch,
            "text_only_training": {**metadata, "validation": validation},
        })

    save(initial_epoch, baseline)
    _log(stage="text_only_baseline", epoch=initial_epoch, val=baseline, conditioning_field=train_data.conditioning_field,
         train_fixed_seed=initial_train_eval,
         sampling_steps=steps, validation_seed=validation_seed,
         train_examples=len(train_data), val_examples=len(val_data), **run_settings)
    best_epoch, best, previous = initial_epoch, baseline, baseline
    heads = {"planner.output.weight": planner.output[-1].weight,
             "codec.to_values.weight": codec.to_values[-1].weight}
    for epoch in count(initial_epoch + 1):
        schedule = {}
        if hints is not None:
            position = epoch - initial_epoch
            fraction = (hint_fade_epochs - position) / (hint_fade_epochs - 1)
            schedule = {"hint_fraction": fraction, "hinted_examples": hints.set_hint_fraction(fraction),
                        "train_examples": len(train_data)}
        train_sum = 0.0
        for batch, (prompts, reference) in enumerate(train_loader):
            features, text_mask = encoder(prompts)
            optimizer.zero_grad(set_to_none=True)
            generated = rollout_tokens(
                planner, codec, features, text_mask, value_mask, latent_mean, latent_std,
                steps=steps, generator=train_noise,
            )
            error = _adapter_error(layout, generated, reference, state["factor_rms"])
            value = error.detach().item()
            if not math.isfinite(value):
                raise RuntimeError(f"Nonfinite generated adapter training error for {prompts[0]!r}")
            error.backward()
            audit = epoch == initial_epoch + 1 and batch == 0
            if audit:
                gradients = {name: _positive_norm(p.grad, f"{name} adapter gradient") for name, p in heads.items()}
                before = {name: p.detach().clone() for name, p in heads.items()}
            torch.nn.utils.clip_grad_norm_(parameters, 1, error_if_nonfinite=True)
            optimizer.step()
            if audit:
                updates = {name: _positive_norm(p.detach() - before[name], f"{name} update")
                           for name, p in heads.items()}
                _log(stage="text_only_gradient", generated_delta_error=value,
                     gradient_norm=gradients, parameter_update_norm=updates)
            train_sum += value

        val = _validate(state, layout, codec, planner, encoder, val_data, steps, validation_seed)
        train_eval = _validate(state, layout, codec, planner, encoder, train_data, steps, validation_seed)
        score = val["generated_delta_error"]
        _log(stage="text_only", epoch=epoch, train_generated_delta_error=train_sum / len(train_data),
             train_fixed_seed=train_eval, val=val, **schedule)
        if score < best["generated_delta_error"]:
            best_epoch, best = epoch, val
            save(epoch, val)
        if duration is not None and epoch == initial_epoch + duration:
            save(epoch, val, "last-generator.pt")
            result = {
                "best_text_only_epoch": best_epoch, "final_text_only_epoch": epoch,
                "baseline": baseline, "best_val": best, "val": val,
                "train_fixed_seed": train_eval, **run_settings,
            }
            _log(stage="text_only_completed", **result)
            return result
        if duration is None and score > previous["generated_delta_error"]:
            result = {
                "best_text_only_epoch": best_epoch,
                "stopped_text_only_epoch": epoch,
                "baseline": baseline,
                "best_val": best,
                "previous_val": previous,
                "val": val,
            }
            _log(stage="text_only_stopped", **result)
            return result
        previous = val
