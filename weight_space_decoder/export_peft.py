"""Package a generated SmolVLA LoRA as a Hugging Face PEFT directory."""

import argparse
import json
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import save_file

from .adapters import AdapterSchema, load_adapter
from .smolvla import smolvla_schema


def export(adapter: Path, directory: Path):
    with safe_open(adapter, framework="pt") as source:
        schema = AdapterSchema.from_dict(json.loads(source.metadata()["schema"]))
    rank = schema.layers[0].rank
    if schema not in (smolvla_schema(rank), smolvla_schema(rank, full=True)):
        raise ValueError("Expected uniform rank and the pinned SmolVLA schema")
    tensors = {}
    for name, (a, b) in load_adapter(adapter, schema).items():
        tensors[f"base_model.model.{name}.lora_A.weight"] = a.contiguous()
        tensors[f"base_model.model.{name}.lora_B.weight"] = b.contiguous()
    # The generator has already absorbed the source scale. PEFT should apply B @ A once.
    config = {
        "base_model_name_or_path": schema.base_model, "revision": schema.base_revision,
        "auto_mapping": {"base_model_class": "SmolVLAPolicy",
                         "parent_library": "lerobot.policies.smolvla.modeling_smolvla"},
        "peft_type": "LORA", "inference_mode": True, "r": rank, "lora_alpha": rank,
        "lora_dropout": 0.0, "bias": "none", "target_modules": [layer.name for layer in schema.layers],
    }
    directory.mkdir(parents=True, exist_ok=False)
    save_file(tensors, directory / "adapter_model.safetensors", metadata={"format": "pt"})
    (directory / "adapter_config.json").write_text(json.dumps(config, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("adapter", type=Path)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    export(args.adapter, args.directory)
