"""Frozen MiniLM sentence vectors for the diffusion and recurrent movement generator."""

import json
from functools import lru_cache
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from torch.nn import functional as F

ENCODER = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
PARAMETERS = 22_713_216
WIDTH = 384
ENCODER_FILES = [
    "config.json",
    "model.safetensors",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.txt",
]


@lru_cache(maxsize=1)
def _encoder():
    from transformers import AutoModel, AutoTokenizer

    snapshot = snapshot_download(
        ENCODER, revision=REVISION, allow_patterns=ENCODER_FILES, local_files_only=True, token=False
    )
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True, token=False)
    model = AutoModel.from_pretrained(
        snapshot, local_files_only=True, token=False, use_safetensors=True,
    ).cpu().eval().requires_grad_(False)
    if model.config.hidden_size != WIDTH or sum(p.numel() for p in model.parameters()) != PARAMETERS:
        raise ValueError("Unexpected MiniLM encoder dimensions")
    return tokenizer, model


@torch.no_grad()
def embed_prompts(prompts: list[str]) -> torch.Tensor:
    """Mean-pool nonpadding tokens, then normalize each complete sentence."""
    if not prompts:
        return torch.empty(0, WIDTH)
    if any(not prompt.strip() for prompt in prompts):
        raise ValueError("Expected nonempty movement descriptions")
    tokenizer, model = _encoder()
    batches = []
    for start in range(0, len(prompts), 32):
        tokens = tokenizer(prompts[start:start + 32], padding=True, truncation=True,
                           max_length=256, return_tensors="pt")
        hidden = model(**tokens).last_hidden_state.float()
        mask = tokens["attention_mask"].unsqueeze(-1)
        pooled = (hidden * mask).sum(1) / mask.sum(1)
        batches.append(F.normalize(pooled, dim=1))
    return torch.cat(batches)


def prepare(root=Path(".runs")):
    """Embed exact phrases once. Only text reaches MiniLM, including at evaluation."""
    def load(relative):
        return torch.load(root / "weightgen" / relative, map_location="cpu", weights_only=True)

    fit = load("data/fit.pt")
    extra = load("text/augmented.pt")
    if extra["ids"] != fit["ids"] or any(len(group) != 8 for group in extra["texts"]):
        raise ValueError("Expected eight ordered variations for every training task")
    phrases = []
    for original, variants in zip(fit["texts"], extra["texts"], strict=True):
        phrases.extend([original, *variants])
    for split in ("tune", "diagnostic"):
        phrases.extend(load(f"data/{split}.pt")["texts"])
    manifest = root / "synthetic/expanded/capabilities.jsonl"
    phrases.extend(json.loads(line)["capability_description"]
                   for line in manifest.read_text().splitlines() if line.strip())
    catalog = json.loads((root / "desktop-scenes/catalog.json").read_text())
    phrases.extend(row["description"] for row in catalog)
    phrases = list(dict.fromkeys(phrases))
    vectors = embed_prompts(phrases)
    cache = dict(zip(phrases, vectors, strict=True))
    output = root / "hybrid/text.pt"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as stream:
        torch.save(cache, stream)
    return len(cache)


if __name__ == "__main__":
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    print(f"Cached {prepare()} sentence vectors")
