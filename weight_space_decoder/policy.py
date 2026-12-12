"""Run a SmolVLA adapter on camera images and joint observations in simulation."""

import argparse
from dataclasses import asdict, dataclass, replace
import json
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from safetensors import safe_open

from .adapters import AdapterSchema, load_adapter, merge_adapter
from .smolvla import BASE_MODEL, BASE_REVISION, smolvla_schema
from .so101 import JOINTS, LIMITS, SO101Sim

LOW, HIGH = np.array(LIMITS).T


@dataclass(frozen=True)
class Profile:
    """Camera order and the scale used by the original policy's demonstrations."""

    cameras: tuple[str, ...]
    units: str
    state_mean: tuple[float, ...]
    state_std: tuple[float, ...]
    action_mean: tuple[float, ...]
    action_std: tuple[float, ...]
    fps: int = 30
    empty_cameras: int = 0
    chunk_size: int = 50

    def __post_init__(self):
        if self.units not in ("normalized", "degrees", "radians"):
            raise ValueError("Specify normalized arm positions, degrees, or native simulation radians")
        if not self.cameras or len(set(self.cameras)) != len(self.cameras):
            raise ValueError("Specify the distinct camera names in model order")
        stats = np.array([self.state_mean, self.state_std, self.action_mean, self.action_std])
        if stats.shape != (4, 6) or not np.isfinite(stats).all() or (stats[1::2] <= 0).any():
            raise ValueError("Need six finite means and positive standard deviations per feature")

    @classmethod
    def load(cls, path: Path):
        return cls(**json.loads(path.read_text()))

    def save(self, path: Path):
        path.write_text(json.dumps(asdict(self), indent=2) + "\n")

    def stats(self) -> dict:
        return {
            key: {"mean": torch.tensor(mean, dtype=torch.float32), "std": torch.tensor(std, dtype=torch.float32)}
            for key, mean, std in (
                ("observation.state", self.state_mean, self.state_std),
                ("action", self.action_mean, self.action_std),
            )
        }

    def to_radians(self, values):
        """Convert without clipping so recorded action errors remain measurable."""
        result = np.array(values, dtype=float, copy=True)
        if self.units != "radians":
            if self.units == "degrees":
                result[..., :5] = np.deg2rad(result[..., :5])
            else:
                result[..., :5] = LOW[:5] + (result[..., :5] + 100) / 200 * (HIGH - LOW)[:5]
            result[..., 5] = LOW[5] + result[..., 5] / 100 * (HIGH[5] - LOW[5])
        return result

    def from_radians(self, state_rad):
        result = np.array(state_rad, dtype=float, copy=True)
        if self.units != "radians":
            if self.units == "degrees":
                result[..., :5] = np.rad2deg(result[..., :5])
            else:
                result[..., :5] = 200 * (result[..., :5] - LOW[:5]) / (HIGH - LOW)[:5] - 100
            result[..., 5] = 100 * (result[..., 5] - LOW[5]) / (HIGH[5] - LOW[5])
        return result


def source_schema(rank: int) -> AdapterSchema:
    """Preserve full updates even when the PEFT rank exceeds a projection width."""
    schema = smolvla_schema(1, full=True)
    return replace(schema, layers=tuple(
        replace(layer, rank=min(rank, layer.in_features, layer.out_features)) for layer in schema.layers
    ))


def apply_adapter(policy, path: Path):
    """Load one generated adapter with its own rank and target schema."""
    with safe_open(str(path), framework="pt") as file:
        schema = AdapterSchema.from_dict(json.loads(file.metadata()["schema"]))
    rank = schema.layers[0].rank
    if schema not in (smolvla_schema(rank), source_schema(rank)):
        raise ValueError("Expected the pinned SmolVLA expert or full policy schema")
    merge_adapter(policy, schema, load_adapter(path, schema))


class SO101Policy:
    """Strict-load the pinned base and apply an adapter once, before sampling actions."""

    def __init__(
        self, profile: Profile, adapter: Path | None = None, seed: int = 17, device: str = "cpu",
        *, num_steps: int | None = None, fixed_noise: bool = False, draws: int = 1,
    ):
        if draws < 1 or (draws > 1 and num_steps != 1):
            raise ValueError("Use a positive draw count. Averaging multiple draws requires --num-steps 1")
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
        from lerobot.policies.smolvla.processor_smolvla import make_smolvla_pre_post_processors

        hf_hub_download(BASE_MODEL, "config.json", revision=BASE_REVISION, token=False)
        path = Path(hf_hub_download(BASE_MODEL, "model.safetensors", revision=BASE_REVISION, token=False)).parent
        config = PreTrainedConfig.from_pretrained(path)
        config.device = device
        config.load_vlm_weights = False
        if num_steps is not None:
            if num_steps < 1:
                raise ValueError("SmolVLA needs at least one denoising step")
            config.num_steps = num_steps
        # SmolVLA consumes views in order. Use the actual names in that order
        # instead of silently substituting unrelated views for missing cameras.
        visual = next(iter(config.image_features.values()))
        config.input_features = {
            "observation.state": config.input_features["observation.state"],
            **{f"observation.images.{camera}": visual for camera in profile.cameras},
        }
        config.empty_cameras = profile.empty_cameras
        config.chunk_size = config.n_action_steps = profile.chunk_size
        self.policy = SmolVLAPolicy.from_pretrained(path, config=config, strict=True).eval().requires_grad_(False)
        if adapter is not None:
            apply_adapter(self.policy, adapter)
        self.profile = profile
        self.pre, self.post = make_smolvla_pre_post_processors(config, profile.stats())
        self.rngs = [torch.Generator().manual_seed(seed + 1000 * i) for i in range(draws)]
        self.rng = self.rngs[0]
        self.fixed_noise = fixed_noise

    def _one_step_average(self, batch, noise):
        """Encode the observation once, then average independent one-step action predictions."""
        from lerobot.policies.smolvla.modeling_smolvla import make_att_2d_masks

        model = self.policy.model
        images, masks = self.policy.prepare_images(batch)
        prefix, padding, attention = model.embed_prefix(
            images, masks, batch["observation.language.tokens"], batch["observation.language.attention_mask"],
            state=self.policy.prepare_state(batch),
        )
        _, cache = model.vlm_with_expert(
            attention_mask=make_att_2d_masks(padding, attention), position_ids=padding.cumsum(1) - 1,
            past_key_values=None, inputs_embeds=[prefix, None], use_cache=True, fill_kv_cache=True,
        )
        outputs = []
        for block in noise.split(4):
            keys = {
                index: {name: tensor.expand(len(block), -1, -1, -1) for name, tensor in layer.items()}
                for index, layer in cache.items()
            }
            velocity = model.denoise_step(
                prefix_pad_masks=padding.expand(len(block), -1), past_key_values=keys,
                x_t=block, timestep=torch.ones(len(block), device=block.device),
            )
            outputs.append(self.post((block - velocity)[:, :, :6]))
        return torch.cat(outputs).mean(0)

    @torch.inference_mode()
    def predict(self, images: dict[str, np.ndarray], state_rad, command: str) -> np.ndarray:
        """Return an absolute radian target chunk from named RGB views and joint angles."""
        state = self.profile.from_radians(state_rad)
        if state.shape != (6,) or not np.isfinite(state).all():
            raise ValueError("Expected six finite joint positions")
        obs = {"observation.state": torch.tensor(state, dtype=torch.float32), "task": command}
        for camera in self.profile.cameras:
            image = images[camera]
            if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
                raise ValueError(f"Camera {camera} must be a height × width × 3 RGB uint8 array")
            obs[f"observation.images.{camera}"] = torch.from_numpy(image).permute(2, 0, 1).float() / 255
        batch = self.pre(obs)
        cfg = self.policy.config
        if self.fixed_noise:
            for rng in self.rngs:
                rng.manual_seed(rng.initial_seed())
        if len(self.rngs) == 1:
            noise = torch.randn(1, cfg.chunk_size, cfg.max_action_dim, generator=self.rng).to(cfg.device)
            result = self.policy.predict_action_chunk(batch, noise=noise)
            prediction = self.post(result)[0]
        else:
            noise = torch.stack([
                torch.randn(cfg.chunk_size, cfg.max_action_dim, generator=g) for g in self.rngs
            ]).to(cfg.device)
            prediction = self._one_step_average(batch, noise)
        actions = self.profile.to_radians(prediction.numpy())
        if actions.shape != (cfg.chunk_size, 6) or not np.isfinite(actions).all():
            raise ValueError("Expected one finite six-joint target per timestep")
        return actions


def rollout(runner: SO101Policy, command: str, frames: int, replan: int, scene: str = "red"):
    """Feed new rendered views and simulated joint angles back into the policy."""
    if frames <= 0 or not 1 <= replan <= runner.policy.config.chunk_size:
        raise ValueError("Use a positive frame count and replan within one action chunk")
    targets = []
    clipped = 0
    with SO101Sim(fps=runner.profile.fps, scene=scene) as sim:
        initial = sim.state.tolist()
        while len(targets) < frames:
            predictions = runner.predict(sim.images(), sim.state, command)
            for raw in predictions[:min(replan, frames - len(targets))]:
                bounded = np.clip(raw, LOW, HIGH)
                clipped += int(np.count_nonzero(bounded != raw))
                sim.step(bounded)
                targets.append(bounded.tolist())
        return {
            "scene": scene, "joint_names": list(JOINTS), "fps": runner.profile.fps,
            "initial_rad": initial, "targets_rad": targets, "command": command,
            "replan": replan, "clipped_joint_values": clipped, "metrics": sim.metrics(),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, help="Omit to run the unmodified base")
    parser.add_argument("--command", required=True)
    parser.add_argument("--scene", choices=["red", "purple"], default="red")
    parser.add_argument("--frames", type=int, default=300)
    parser.add_argument("--replan", type=int, default=10)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--num-steps", type=int, help="Override SmolVLA's denoising steps per chunk")
    parser.add_argument("--fixed-noise", action="store_true", help="Repeat the same noise on each prediction")
    parser.add_argument("--draws", type=int, default=1, help="Average this many one-step action samples")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    runner = SO101Policy(Profile.load(args.profile), args.adapter, args.seed, args.device,
                         num_steps=args.num_steps, fixed_noise=args.fixed_noise, draws=args.draws)
    record = rollout(runner, args.command, args.frames, args.replan, args.scene)
    record.update(seed=args.seed, adapter=str(args.adapter) if args.adapter else None,
                  profile=asdict(runner.profile), device=args.device,
                  num_steps=runner.policy.config.num_steps, fixed_noise=args.fixed_noise, draws=args.draws)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record["metrics"]))


if __name__ == "__main__":
    main()
