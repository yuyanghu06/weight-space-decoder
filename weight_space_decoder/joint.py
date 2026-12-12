"""Continue training the planner and the adapter decoder together."""

from itertools import count
import math
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .adapters import AdapterLayout, delta_loss
from .data import AdapterDataset
from .models import LatentDiffusion, WeightCodec
from .training import TrainingConfig, _load_generator, _log, _save_checkpoint


def joint_losses(
    planner: LatentDiffusion,
    codec: WeightCodec,
    tokens: Tensor,
    latents: Tensor,
    text: Tensor,
    text_mask: Tensor,
    layout: AdapterLayout,
    mask: Tensor,
    latent_mean: Tensor,
    latent_std: Tensor,
    history_dropout: float,
    delta_weight: float,
    generator: torch.Generator | None = None,
) -> dict[str, Tensor]:
    """Compute all losses from a shared planner prediction and decoder pass.

    Adapter tokens are scaled by the saved factor RMS. The clean latent targets
    are standardized with the saved latent mean and standard deviation.
    """
    random_device = latents.device if generator is None else generator.device
    steps = torch.randint(
        1, planner.config.diffusion_steps + 1, (len(latents),),
        device=random_device, generator=generator,
    ).to(latents.device)
    noise = torch.randn(
        latents.shape, dtype=latents.dtype, device=random_device, generator=generator,
    ).to(latents.device)
    alpha = planner.alpha_bar[steps, None, None]
    clean_scale = alpha.sqrt()
    noise_scale = (1 - alpha).sqrt()
    noisy = clean_scale * latents + noise_scale * noise
    velocity = planner(noisy, steps, text, text_mask)
    target_velocity = clean_scale * noise - noise_scale * latents
    diffusion = F.mse_loss(velocity.float(), target_velocity.float())

    predicted_clean = clean_scale * noisy - noise_scale * velocity
    predicted_plan = predicted_clean * latent_std + latent_mean
    history = tokens
    if history_dropout:
        erase = torch.rand(
            tokens.shape[:2], device=random_device, generator=generator,
        ).to(tokens.device) < history_dropout
        history = tokens.masked_fill(erase.unsqueeze(-1), 0)
    predicted = codec.decode(history, predicted_plan).masked_fill(~mask, 0)
    factor = (predicted - tokens).square().sum() / (len(tokens) * mask.sum())
    delta = delta_loss(layout.unpack(predicted), layout.unpack(tokens))
    return {
        "joint": diffusion + factor + delta_weight * delta,
        "diffusion": diffusion,
        "factor": factor,
        "delta": delta,
    }


def _decoder_modules(codec: WeightCodec) -> tuple[nn.Module, ...]:
    return codec.decode_tokens, codec.from_latent, codec.decoder_layers, codec.to_values


def _decoder_parameters(codec: WeightCodec) -> list[nn.Parameter]:
    codec.eval().requires_grad_(False)
    parameters = [codec.start_token, codec.decoder_positions, codec.latent_positions]
    for module in _decoder_modules(codec):
        parameters.extend(module.parameters())
    for parameter in parameters:
        parameter.requires_grad_(True)
    return parameters


def _positive_norm(value: Tensor | None, name: str) -> float:
    if value is None:
        raise RuntimeError(f"Missing gradient or update for {name}")
    norm = float(torch.linalg.vector_norm(value.detach().float()))
    if not math.isfinite(norm) or norm <= 0:
        raise RuntimeError(f"Expected a finite, nonzero norm for {name}, got {norm}")
    return norm


def _optimizer_step(losses, optimizer, planner, codec, delta_weight, verify_heads):
    heads = {
        "planner.output.weight": planner.output[-1].weight,
        "codec.to_values.weight": codec.to_values[-1].weight,
    }
    optimizer.zero_grad(set_to_none=True)
    if verify_heads:
        reconstruction = losses["factor"] + delta_weight * losses["delta"]
        reconstruction_grads = torch.autograd.grad(reconstruction, tuple(heads.values()), retain_graph=True)
        reconstruction_norms = {
            name: _positive_norm(gradient, f"{name} reconstruction gradient")
            for name, gradient in zip(heads, reconstruction_grads)
        }
        before = {name: parameter.detach().clone() for name, parameter in heads.items()}

    losses["joint"].backward()
    if verify_heads:
        joint_norms = {
            name: _positive_norm(parameter.grad, f"{name} joint gradient")
            for name, parameter in heads.items()
        }
    trainable = (parameter for group in optimizer.param_groups for parameter in group["params"])
    torch.nn.utils.clip_grad_norm_(trainable, 1, error_if_nonfinite=True)
    optimizer.step()

    if verify_heads:
        updates = {
            name: _positive_norm(parameter.detach() - before[name], f"{name} optimizer update")
            for name, parameter in heads.items()
        }
        _log(
            stage="joint_gradient",
            reconstruction_gradient_norm=reconstruction_norms,
            joint_gradient_norm=joint_norms,
            parameter_update_norm=updates,
        )


def _joint_epoch(
    loader, planner, codec, encoder, layout, config, state, device,
    *, optimizer=None, generator=None, verify_heads=False,
) -> dict[str, float]:
    train_mode = optimizer is not None
    planner.train(train_mode)
    for module in _decoder_modules(codec):
        module.train(train_mode)
    latent_mean = state["latent_mean"].to(device)
    latent_std = state["latent_std"].to(device)
    mask = layout.mask.to(device)
    totals = dict.fromkeys(("joint", "diffusion", "factor", "delta"), 0.0)
    examples = 0

    with torch.set_grad_enabled(train_mode):
        for prompts, raw_tokens in loader:
            tokens = raw_tokens.to(device) / state["factor_rms"]
            with torch.no_grad():
                text, text_mask = encoder(prompts)
                latents = (codec.encode(tokens) - latent_mean) / latent_std
            losses = joint_losses(
                planner, codec, tokens, latents, text, text_mask, layout, mask, latent_mean,
                latent_std, config.history_dropout if train_mode else 0.0, config.delta_weight,
                generator=generator,
            )
            if train_mode:
                _optimizer_step(losses, optimizer, planner, codec, config.delta_weight,
                                verify_heads=verify_heads and examples == 0)
            examples += len(tokens)
            for key, loss in losses.items():
                totals[key] += float(loss.detach()) * len(tokens)
    return {key: value / examples for key, value in totals.items()}


def train_joint(
    checkpoint: Path, manifest: Path, output: Path, device: torch.device,
    *, output_prepared: bool = False,
) -> dict:
    """Warm-start both stages and keep the lowest held-out joint loss."""
    state, schema, layout, codec, planner, encoder = _load_generator(checkpoint, device)
    canonical = state.get("canonicalize_targets", False)
    train_data = AdapterDataset(manifest, schema, layout, "train", canonicalize_targets=canonical)
    val_data = AdapterDataset(manifest, schema, layout, "val", canonicalize_targets=canonical)
    return _fit_joint(checkpoint, output, device, state, layout, codec, planner, encoder,
                      train_data, val_data, output_prepared=output_prepared)


def _fit_joint(checkpoint, output, device, state, layout, codec, planner, encoder,
               train_data, val_data, *, output_prepared=False, epochs=None, lr_scale=1.0):
    if epochs is not None and epochs < 1:
        raise ValueError("Epoch count must be positive")
    if not math.isfinite(lr_scale) or lr_scale <= 0:
        raise ValueError("lr_scale must be finite and positive")
    config = TrainingConfig.from_dict(state["config"])
    torch.manual_seed(config.seed)
    train_loader = DataLoader(
        train_data, batch_size=config.batch_size, shuffle=True,
        generator=torch.Generator().manual_seed(config.seed + 1),
    )
    val_loader = DataLoader(
        val_data, batch_size=config.batch_size,
        generator=torch.Generator().manual_seed(config.seed + 2),
    )
    train_rng = torch.Generator().manual_seed(config.seed + 3)
    optimizer = torch.optim.AdamW([
        {"params": planner.parameters(), "lr": config.planner_lr * lr_scale},
        {"params": _decoder_parameters(codec), "lr": config.codec_lr * lr_scale},
    ])
    if not output_prepared:
        output.mkdir(parents=True, exist_ok=False)
    best_path = output / "generator.pt"
    if best_path.exists():
        raise FileExistsError(f"Choose a new generator output path: {best_path}")

    def validate():
        metrics = _joint_epoch(
            val_loader, planner, codec, encoder, layout, config, state, device,
            generator=torch.Generator().manual_seed(config.seed),
        )
        if not all(math.isfinite(value) for value in metrics.values()):
            raise RuntimeError(f"Joint validation produced a nonfinite loss: {metrics}")
        return metrics

    initial_epoch = state.get("joint_epoch", 0)
    baseline = validate()
    best_epoch, best_val, previous_val = initial_epoch, baseline, baseline
    metadata = {
        "conditioning_field": train_data.conditioning_field,
        "source_checkpoint": str(checkpoint),
        "start_mode": "warm-start-from-weights",
        "initial_epoch": initial_epoch,
        "baseline": baseline,
        "seed": config.seed,
        "validation_history_dropout": 0.0,
        "epochs": epochs,
        "planner_lr": config.planner_lr * lr_scale,
        "codec_lr": config.codec_lr * lr_scale,
    }

    def save(epoch, validation, path=best_path):
        _save_checkpoint(path, {
            **state,
            "conditioning_field": (state.get("conditioning_field", "prompt") if epoch == initial_epoch
                                   else train_data.conditioning_field),
            "planner": planner.state_dict(),
            "codec": codec.state_dict(),
            "joint_epoch": epoch,
            "joint_training": {**metadata, "validation": validation},
        })

    _log(stage="joint_baseline", epoch=initial_epoch, val=baseline, conditioning_field=train_data.conditioning_field,
         train_examples=len(train_data), val_examples=len(val_data))
    save(initial_epoch, baseline)
    for epoch in count(initial_epoch + 1):
        metrics = _joint_epoch(
            train_loader, planner, codec, encoder, layout, config, state, device,
            optimizer=optimizer, generator=train_rng, verify_heads=epoch == initial_epoch + 1,
        )
        val = validate()
        _log(stage="joint", epoch=epoch, train=metrics, val=val)
        if val["joint"] < best_val["joint"]:
            best_epoch, best_val = epoch, val
            save(epoch, val)
        if epochs is not None and epoch == initial_epoch + epochs:
            save(epoch, val, output / "last-generator.pt")
            result = {"best_joint_epoch": best_epoch, "final_joint_epoch": epoch, "best_val": best_val, "val": val}
            _log(stage="joint_completed", **result)
            return result
        if epochs is None and val["joint"] > previous_val["joint"]:
            result = {
                "start_mode": metadata["start_mode"],
                "best_joint_epoch": best_epoch,
                "stopped_joint_epoch": epoch,
                "baseline": baseline,
                "best_val": best_val,
                "previous_val": previous_val,
                "val": val,
            }
            _log(stage="joint_stopped", **result)
            return result
        previous_val = val
