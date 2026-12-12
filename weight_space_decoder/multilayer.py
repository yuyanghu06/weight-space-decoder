"""Train rank-32 updates throughout SmolVLA using saved simulated wrist views."""

import math
import time

import torch

from .full_inject import full_inject
from .synthetic_baseline import ACTION_ROWS, ACTIONS_PER_VIEW, DRAWS, WRIST_VIEWS
from .synthetic_fit import observe, read_episodes


LEARNING_RATE = 1e-5
VLM = "model.vlm_with_expert.vlm.model"
BLOCKS = {
    "vision": (f"{VLM}.vision_model.encoder.layers", 12),
    "language": (f"{VLM}.text_model.layers", 16),
    "expert": ("model.vlm_with_expert.lm_expert.layers", 16),
}
# SmolVLA consumes only keys and values from the last language block.
# Its query, output and feed-forward results never enter the action prediction.
DISCONNECTED = {
    f"{VLM}.text_model.layers.15.{name}"
    for name in ("self_attn.q_proj", "self_attn.o_proj", "mlp.up_proj", "mlp.gate_proj", "mlp.down_proj")
}


def coverage(delta_norms):
    """Check effective matrix changes, including embeddings and the image connector."""
    if not all(math.isfinite(value) for value in delta_norms.values()):
        raise ValueError("Nonfinite full-policy weight change")
    unchanged = {name for name, value in delta_norms.items() if value == 0}
    # The pinned architecture has 44 transformer blocks plus the patch, position,
    # token, image connector, state and four action projections.
    if len(delta_norms) != 305 or unchanged != DISCONNECTED:
        raise RuntimeError(f"Unexpected SmolVLA coverage: {len(delta_norms)} matrices, unchanged {sorted(unchanged)}")
    changed_blocks = {}
    for stage, (prefix, count) in BLOCKS.items():
        blocks = {
            int(name.removeprefix(prefix + ".").split(".")[0])
            for name, value in delta_norms.items() if value > 0 and name.startswith(prefix + ".")
        }
        if blocks != set(range(count)):
            raise RuntimeError(f"Incomplete updates to SmolVLA {stage} blocks: {sorted(blocks)}")
        changed_blocks[stage] = len(blocks)
    return {
        "changed_blocks": changed_blocks,
        "changed_layers": len(delta_norms) - len(unchanged),
        "unchanged_layers": sorted(unchanged),
        "delta_norms": delta_norms,
    }


def predict(runner, command, states, images, noise):
    """Keep the graph through the vision, language and action paths of the deployed sampler."""
    policy = runner.policy
    batch = runner.pre({
        "observation.images.wrist": images.permute(0, 3, 1, 2).float() / 255,
        "observation.state": states,
        "task": [command] * len(states),
    })
    normalized = policy.model.sample_actions(
        *policy.prepare_images(batch),
        batch["observation.language.tokens"],
        batch["observation.language.attention_mask"],
        policy.prepare_state(batch),
        noise=noise.to(policy.config.device),
    )
    # Same mean and scale as runner.post, leaving gradients on the training device.
    std = normalized.new_tensor(runner.profile.action_std)
    mean = normalized.new_tensor(runner.profile.action_mean)
    return normalized[..., :ACTION_ROWS] * std + mean


def train(runner, task, episode_paths, initial_adapter, output_adapter, *,
          epochs=2, batch_size=3, draws=1, seed=17, epoch_offset=0, validation_paths=None):
    """Fit a specialist on a frozen, unmerged one-step policy.

    A continuation restores both LoRA factors and advances training randomness
    by epoch_offset. Each call starts a fresh Adam optimizer.
    """
    if min(epochs, batch_size, draws) < 1 or epoch_offset < 0:
        raise ValueError("Need positive epochs, batch size and draws, and a nonnegative epoch offset")
    if runner.policy.config.num_steps != 1 or runner.profile.units != "radians":
        raise ValueError("Use the one-step SmolVLA policy and radian profile")
    start = time.monotonic()
    states, targets, images, seeds = read_episodes(episode_paths)
    command = task["command"]
    rng = torch.Generator().manual_seed(seed)

    def batches():
        for rows in torch.randperm(len(states), generator=rng).split(batch_size):
            yield rows, [
                torch.randn(len(rows), ACTIONS_PER_VIEW, runner.policy.config.max_action_dim, generator=rng)
                for _ in range(draws)
            ]

    # Reproduce the next shuffle and noise of an uninterrupted run without
    # forwarding any old batches or changing the adapter initialization seed.
    for _ in range(epoch_offset):
        for _ in batches():
            pass

    # Compare identical training examples before and after fitting. These are
    # diagnostics only. Fresh simulations decide whether a specialist is kept.
    probe_views = min(len(states), 4 * WRIST_VIEWS)
    training = states[:probe_views], targets[:probe_views], images[:probe_views]
    extra = {}
    if epoch_offset or validation_paths is not None:
        extra.update(epoch_offset=epoch_offset, optimizer_reset=True)
    validation = None
    if validation_paths is not None:
        val_states, val_targets, val_images, val_seeds = read_episodes(validation_paths)
        if set(seeds).intersection(val_seeds):
            raise ValueError("Training and validation demonstration seeds overlap")
        validation = val_states, val_targets, val_images
        extra.update(validation_episodes=len(val_seeds), validation_probe_views=len(val_states))
    probe_noise = torch.randn(
        max(probe_views, extra.get("validation_probe_views", 0)),
        DRAWS, ACTIONS_PER_VIEW, runner.policy.config.max_action_dim,
        generator=torch.Generator().manual_seed(seed + 1),
    )

    def probe(probe_states, probe_targets, probe_images):
        errors = []
        for i in range(0, len(probe_states), batch_size):
            rows = slice(i, min(i + batch_size, len(probe_states)))
            _, predictions = observe(
                runner, command, probe_states[rows], probe_images[rows], probe_noise[rows],
            )
            errors.append((predictions.double() - probe_targets[rows, None]).square())
        value = torch.cat(errors).mean().item()
        if not math.isfinite(value):
            raise ValueError("Nonfinite SmolVLA prediction error")
        return value

    steps = 0
    epoch_losses = []
    with full_inject(runner.policy, initial_adapter, seed=seed) as layers:
        parameters = layers.parameters()
        optimizer = torch.optim.Adam(parameters, lr=LEARNING_RATE)
        initial = probe(*training)
        if validation is not None:
            extra["initial_validation_mse_rad2"] = probe(*validation)
        for _ in range(epochs):
            total = torch.zeros((), device=runner.policy.config.device)
            for rows, noises in batches():
                optimizer.zero_grad(set_to_none=True)
                target = targets[rows].to(device=total.device, dtype=torch.float32)
                for noise in noises:
                    prediction = predict(runner, command, states[rows], images[rows], noise)
                    loss = (prediction - target).square().mean() / draws
                    loss.backward()
                    total += loss.detach() * len(rows)
                torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
                optimizer.step()
                steps += 1
            epoch_losses.append(total.item() / len(states))
        final = probe(*training)
        if validation is not None:
            extra["final_validation_mse_rad2"] = probe(*validation)
        changes = coverage(layers.coverage())
        layers.save(output_adapter)
    return {
        "epochs": epochs, "batch_size": batch_size, "draws": draws, "seed": seed,
        "episodes": len(seeds), "views_per_epoch": len(states), "steps": steps,
        "learning_rate": LEARNING_RATE, "epoch_train_mse_rad2": epoch_losses,
        "probe_views": probe_views, "probe_draws": DRAWS, "probe_seed": seed + 1,
        "initial_mse_rad2": initial, "final_mse_rad2": final,
        "seconds": time.monotonic() - start, **changes, **extra,
    }
