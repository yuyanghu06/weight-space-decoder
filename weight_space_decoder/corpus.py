"""Prepare the pinned, grouped SmolVLA corpus from public PEFT checkpoints."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

from huggingface_hub import snapshot_download
from safetensors import safe_open
import torch
from torch.nn.functional import pad

from .adapters import AdapterSchema, canonicalize, save_adapter
from .smolvla import smolvla_schema


def read_sources(path: Path) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    unique = {name: set() for name in ("id", "task_id", "repo", "dataset", "sha256", "capability_description")}
    commands = {}
    for row in rows:
        if not re.fullmatch(r"[a-z0-9-]+", row["id"]) or row["split"] not in ("train", "val", "test"):
            raise ValueError("Expected a simple adapter id and train, val or test split")
        if row["license"] != "apache-2.0" or not all(
            re.fullmatch("[a-f0-9]{40}", row[key]) for key in ("revision", "dataset_revision")
        ):
            raise ValueError("Expected public Apache-2.0 LoRAs and pinned model and dataset revisions")
        for key, seen in unique.items():
            value = row[key]
            if not value or value in seen:
                raise ValueError(f"Missing or duplicate {key} in {row['id']}")
            seen.add(value)
        if not row["group"] or row["prompt"] not in row["commands"]:
            raise ValueError("Each grouped task must retain the original commands")
        for command in row["commands"]:
            key = " ".join(command.casefold().split()).rstrip(".")
            if commands.setdefault(key, row["split"]) != row["split"]:
                raise ValueError(f"Command appears in more than one split: {command}")
    return rows


def resize_factors(a: torch.Tensor, b: torch.Tensor, scale: float, rank: int):
    """Return the best rank-limited product and its retained squared norm fraction."""
    a, b = a.float(), b.float()
    # A rank-64 PEFT adapter can wrap projections only 32 features wide.
    # Fold out the redundant dimensions before using the shared canonicalizer.
    if a.shape[0] > a.shape[1]:
        q, a = torch.linalg.qr(a)
        b = b @ q
    if b.shape[1] > b.shape[0]:
        q, r = torch.linalg.qr(b.T)
        a, b = q.T @ a, r.T
    a, b = canonicalize(a, b, scale)
    energy = a.square().sum(dim=1) * b.square().sum(dim=0)
    if not energy.sum().isfinite() or energy.sum() <= 0:
        raise ValueError("Expected a finite, nonzero update in every projection")
    retained = (energy[:rank].sum() / energy.sum()).item()
    extra = max(rank - len(a), 0)
    return (pad(a[:rank], (0, 0, 0, extra)), pad(b[:, :rank], (0, extra))), retained


def convert(source: Path, row: dict, schema: AdapterSchema, destination: Path) -> dict:
    """Load all 37 projections and fold the published LoRA scaling into the factors."""
    weights = source / "adapter_model.safetensors"
    if sha256(weights.read_bytes()).hexdigest() != row["sha256"]:
        raise ValueError(f"{row['id']}: adapter hash mismatch")
    config = json.loads((source / "adapter_config.json").read_text())
    rank, alpha = row["source_rank"], row["source_alpha"]
    expected = {
        "base_model_name_or_path": schema.base_model, "revision": None, "r": rank,
        "lora_alpha": alpha, "bias": "none", "peft_type": "LORA",
    }
    unsupported = ("rank_pattern", "alpha_pattern", "modules_to_save", "use_dora", "use_qalora",
                   "use_rslora", "fan_in_fan_out", "lora_bias")
    if any(config.get(k) != v for k, v in expected.items()) or any(config.get(k) for k in unsupported):
        raise ValueError(f"{row['id']}: incompatible PEFT settings")
    factors, retained = {}, {}
    with safe_open(weights, framework="pt", device="cpu") as state:
        if len(state.keys()) != 2 * len(schema.layers):
            raise ValueError("Expected one A and B per schema layer")
        for layer in schema.layers:
            key = f"base_model.model.{layer.name}"
            a, b = (state.get_tensor(f"{key}.lora_{side}.weight") for side in ("A", "B"))
            if a.shape != (rank, layer.in_features) or b.shape != (layer.out_features, rank):
                raise ValueError(f"Unexpected tensor shapes in {layer.name}")
            factors[layer.name], retained[layer.name] = resize_factors(a, b, alpha / rank, layer.rank)
    save_adapter(destination, factors, schema=schema)
    return retained


def prepare(manifest: Path, output: Path, *, local: bool = False) -> None:
    rows = read_sources(manifest)
    schema = smolvla_schema(16, full=True)
    (output / "adapters").mkdir(parents=True, exist_ok=True)
    prepared, audit = [], {}
    for row in rows:
        name = row["id"]
        source = output / "peft" / name
        if not local:
            snapshot_download(
                row["repo"], revision=row["revision"], token=False, local_dir=source,
                allow_patterns=["adapter_config.json", "adapter_model.safetensors", "config.json",
                                "policy_*.json", "policy_*.safetensors", "README.md", "train_config.json"],
            )
        path = Path("adapters") / f"{name}.safetensors"
        retained = convert(source, row, schema, output / path)
        audit[name] = retained
        mean = sum(retained.values()) / len(retained)
        prepared.append(dict(row, adapter=str(path), source_scale=row["source_alpha"] / row["source_rank"],
                             mean_retained_energy=mean))
        print(f"{name}   {row['split']}   mean retained energy {mean:.4f}", flush=True)
    (output / "schema.json").write_text(json.dumps(schema.to_dict(), indent=2) + "\n")
    (output / "retained-energy.json").write_text(json.dumps(audit, indent=2) + "\n")
    for filename, test in (("manifest.jsonl", False), ("test.jsonl", True)):
        (output / filename).write_text("".join(
            json.dumps(row) + "\n" for row in prepared if (row["split"] == "test") == test
        ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--local", action="store_true", help="Read the original PEFT files from OUTPUT/peft")
    args = parser.parse_args()
    prepare(args.manifest, args.output, local=args.local)
