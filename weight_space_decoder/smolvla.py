"""The SmolVLA checkpoint schema, PEFT import, and LeRobot-compatible export."""

import json
import math
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from huggingface_hub import snapshot_download
from safetensors import safe_open
from safetensors.torch import save_file
import torch

from .adapters import AdapterSchema, LayerSpec, canonicalize, load_adapter, save_adapter

BASE_MODEL = "lerobot/smolvla_base"
BASE_REVISION = "5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6"
EXPERT = "model.vlm_with_expert.lm_expert.layers."


def smolvla_schema(rank: int, *, full: bool = False) -> AdapterSchema:
    """Ordered expert projections and optionally the five state/action projections."""
    layers = []
    for block in range(16):
        prefix = f"{EXPERT}{block}.self_attn"
        layers.append(LayerSpec(f"{prefix}.q_proj", 720, 960, rank))
        layers.append(LayerSpec(f"{prefix}.v_proj", 720 if block % 2 == 0 else 320, 320, rank))
    if full:
        layers.extend([
            LayerSpec("model.state_proj", 32, 960, rank),
            LayerSpec("model.action_in_proj", 32, 720, rank),
            LayerSpec("model.action_time_mlp_in", 1440, 720, rank),
            LayerSpec("model.action_time_mlp_out", 720, 720, rank),
            LayerSpec("model.action_out_proj", 720, 32, rank),
        ])
    return AdapterSchema(BASE_MODEL, BASE_REVISION, tuple(layers))


def import_peft(source: Path, destination: Path, schema: AdapterSchema) -> None:
    config = json.loads((source / "adapter_config.json").read_text())
    if config.get("peft_type") != "LORA" or config.get("base_model_name_or_path") != schema.base_model:
        raise ValueError(f"Expected a PEFT LoRA for {schema.base_model}: {source}")
    if config.get("revision") not in (None, "main", schema.base_revision):
        raise ValueError(f"PEFT adapter specifies a different base revision: {source}")
    for field in ("use_dora", "use_qalora", "fan_in_fan_out", "rank_pattern", "alpha_pattern", "lora_bias"):
        if config.get(field):
            raise ValueError(f"Unsupported PEFT setting {field}: {source}")
    if config.get("bias", "none") != "none" or config.get("modules_to_save"):
        raise ValueError(f"Adapter contains separately trained weights: {source}")
    rank = config["r"]
    if type(rank) is not int or rank < 1 or any(layer.rank != rank for layer in schema.layers):
        raise ValueError(f"Adapter rank {rank} does not match the schema: {source}")
    scale = float(config["lora_alpha"]) / (math.sqrt(rank) if config.get("use_rslora") else rank)
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError(f"Adapter alpha must be positive and finite: {source}")

    factors = {}
    with safe_open(source / "adapter_model.safetensors", framework="pt", device="cpu") as state:
        for layer in schema.layers:
            a_name = f"base_model.model.{layer.name}.lora_A.weight"
            b_name = f"base_model.model.{layer.name}.lora_B.weight"
            a, b = state.get_tensor(a_name), state.get_tensor(b_name)
            if a.shape != (rank, layer.in_features) or b.shape != (layer.out_features, rank):
                raise ValueError(f"Unexpected PEFT tensor shapes in {layer.name}: {source}")
            factors[layer.name] = canonicalize(a, b, scale)
    save_adapter(destination, factors, schema=schema)


def export_smolvla(adapter_path: Path, output: Path, schema: AdapterSchema) -> None:
    """Write a fresh LeRobot policy directory with ordinary merged weights."""
    if schema.base_model != BASE_MODEL or schema.base_revision != BASE_REVISION:
        raise ValueError("Export requires the pinned lerobot/smolvla_base checkpoint")
    expected = {layer.name: layer for layer in smolvla_schema(schema.layers[0].rank, full=True).layers}
    if any(expected.get(layer.name) != layer for layer in schema.layers):
        raise ValueError("Export requires known SmolVLA expert or state/action layer shapes")
    if output.exists():
        raise FileExistsError(f"Choose a new model output directory: {output}")
    factors = load_adapter(adapter_path, schema)
    base = Path(snapshot_download(
        schema.base_model, revision=schema.base_revision, token=False,
        allow_patterns=["config.json", "model.safetensors", "policy_*.json", "policy_*.safetensors"],
    ))
    merge_checkpoint(base, output, factors)


def merge_checkpoint(base: Path, output: Path, factors: dict[str, tuple[torch.Tensor, torch.Tensor]]) -> None:
    """Merge a single-file policy while preserving its model and processor configuration."""
    updates = {f"{name}.weight": (a, b) for name, (a, b) in factors.items()}
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".merge-", dir=output.parent) as temporary:
        pending = Path(temporary) / "policy"
        pending.mkdir()
        with safe_open(base / "model.safetensors", framework="pt", device="cpu") as source:
            missing = updates.keys() - set(source.keys())
            if missing:
                raise ValueError(f"Targets missing from checkpoint: {sorted(missing)}")
            weights = {}
            for name in source.keys():
                weight = source.get_tensor(name)
                if name in updates:
                    a, b = updates[name]
                    if weight.shape != (b.shape[0], a.shape[1]) or not weight.is_floating_point():
                        raise ValueError(f"Unexpected base tensor shape or type: {name}")
                    weight = (weight.float() + b.float() @ a.float()).to(weight.dtype)
                    if not weight.isfinite().all():
                        raise ValueError(f"Merge produced non-finite values: {name}")
                weights[name] = weight
            save_file(weights, pending / "model.safetensors", metadata=source.metadata())
        shutil.copy2(base / "config.json", pending)
        for sidecar in sorted(base.glob("policy_*")):
            shutil.copy2(sidecar, pending)
        pending.rename(output)
