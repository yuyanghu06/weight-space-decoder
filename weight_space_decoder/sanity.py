"""Run the three stages on synthetic CPU data, including a disk checkpoint merge."""

import json
from pathlib import Path
from string import ascii_lowercase

from safetensors.torch import load_file, save_file
import torch
from torch.nn import functional as F

from .adapters import AdapterSchema, LayerSpec, load_adapter, save_adapter
from .models import ModelConfig
from .pretraining import pretrain
from .smolvla import merge_checkpoint
from .text import TextConfig
from .training import TrainingConfig, evaluate, generate


def _write_tiny_text_model(path: Path) -> None:
    from transformers import EmbeddingGemma2Config, EmbeddingGemma2Model, EmbeddingGemma2TextConfig, GemmaTokenizer

    symbols = ["<pad>", "<eos>", "<bos>", "<unk>", "<mask>", "▁", "|", ":", *ascii_lowercase]
    tokenizer = GemmaTokenizer(vocab={symbol: i for i, symbol in enumerate(symbols)})
    tokenizer.save_pretrained(path)
    text = EmbeddingGemma2TextConfig(
        vocab_size=len(tokenizer), hidden_size=16, intermediate_size=32,
        num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
        head_dim=8, global_head_dim=8, layer_types=["full_attention"],
        hidden_size_per_layer_input=8, embedding_dim=768,
    )
    config = EmbeddingGemma2Config(text_config=text, vision_config=None, audio_config=None)
    EmbeddingGemma2Model(config).save_pretrained(path)


def _write_pairs(path: Path, schema: AdapterSchema, examples: list[tuple[str, str, str]]) -> Path:
    manifest = path / "manifest.jsonl"
    with manifest.open("x", encoding="utf-8") as stream:
        for task_id, description, split in examples:
            factors = {layer.name: (torch.randn(layer.a_shape), torch.randn(layer.b_shape))
                       for layer in schema.layers}
            filename = f"{task_id}.safetensors"
            save_adapter(path / filename, factors, schema=schema)
            record = {"task_id": task_id, "task_description": description, "split": split,
                      "lora_state_dict": filename}
            stream.write(json.dumps(record) + "\n")
    (path / "schema.json").write_text(json.dumps(schema.to_dict(), indent=2) + "\n")
    return manifest


def _check_merge(output: Path, schema: AdapterSchema, adapter: Path) -> float:
    factors = load_adapter(adapter, schema)
    base = output / "synthetic-base"
    base.mkdir()
    weights = {f"{layer.name}.weight": torch.randn(layer.out_features, layer.in_features)
               for layer in schema.layers}
    save_file(weights, base / "model.safetensors")
    (base / "config.json").write_text(json.dumps({"model_type": "synthetic-linear-layers"}))
    merged = output / "merged"
    merge_checkpoint(base, merged, factors)
    restored = load_file(merged / "model.safetensors")
    max_error = 0.0
    for layer in schema.layers:
        # Basis inputs exercise every column of the weight matrix.
        inputs = torch.eye(layer.in_features)
        weight_key = f"{layer.name}.weight"
        a, b = factors[layer.name]
        update = F.linear(F.linear(inputs, a), b)
        if torch.count_nonzero(update) == 0:
            raise RuntimeError(f"The generated update for {layer.name} is zero")
        explicit = F.linear(inputs, weights[weight_key]) + update
        actual = F.linear(inputs, restored[weight_key])
        torch.testing.assert_close(actual, explicit, atol=1e-6, rtol=1e-5)
        max_error = max(max_error, (actual - explicit).abs().max().item())
    return max_error


def run_sanity_check(output: Path) -> dict:
    """Write a small reproducible two-stage run, generated adapter and merged weights."""
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        encoder = output / "tiny-embeddinggemma"
        _write_tiny_text_model(encoder)
        schema = AdapterSchema("synthetic-action-expert", "fixture-v1", (
            LayerSpec("expert.q_proj", 5, 4, 2), LayerSpec("expert.v_proj", 5, 3, 2),
        ))
        examples = [
            ("red", "sort red blocks", "train"),
            ("blue", "sort blue blocks into the left tray", "train"),
            ("green", "move green blocks to the right tray", "val"),
        ]
        manifest = _write_pairs(output, schema, examples)
        config = TrainingConfig(
            model=ModelConfig(d_model=16, heads=2, codec_layers=1, decoder_layers=1, planner_layers=1,
                              latent_tokens=2, latent_dim=4, diffusion_steps=4, dropout=0.0),
            text=TextConfig(encoder=str(encoder), revision="fixture-v1"),
            token_width=4, batch_size=2, codec_epochs=1, planner_epochs=1, seed=17,
        )
        device = torch.device("cpu")
        checkpoint = pretrain(manifest, schema, config, output / "pretrained", device)
        adapter = output / "generated.safetensors"
        generate(checkpoint, examples[-1][1], adapter, device)
        evaluation = evaluate(checkpoint, manifest, device)
        result = {
            "fixture": "randomly initialized miniature EmbeddingGemma 2 and synthetic LoRA/base weights",
            "conditioning_dim": 768, "latent_shape_per_adapter": [2, 4],
            "checkpoint": str(checkpoint), "generated_adapter": str(adapter),
            "generated_delta_error": evaluation["generated_delta_error"],
            "merged_layers": len(schema.layers), "max_merge_output_error": _check_merge(output, schema, adapter),
        }
    (output / "sanity.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result
