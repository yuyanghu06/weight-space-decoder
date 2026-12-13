"""Encode movement capabilities with the cached, frozen EmbeddingGemma 2 model."""

from collections import Counter
from dataclasses import asdict, replace
import json
from pathlib import Path

from huggingface_hub import snapshot_download
import torch
from torch.nn import functional as F

from .study import embed, rows
from .text import TextConfig


TEXT = TextConfig(representation="pooled")


@torch.no_grad()
def embed_prompts(prompts: list[str]) -> torch.Tensor:
    """Return one unit-length CPU float32 vector per prompt, in input order."""
    if not prompts:
        return torch.empty((0, TEXT.embedding_dim), dtype=torch.float32)
    snapshot = snapshot_download(
        TEXT.encoder, revision=TEXT.revision, local_files_only=True, token=False
    )
    records = [{"capability_description": prompt} for prompt in prompts]
    vectors = embed(records, replace(TEXT, encoder=snapshot)).float().cpu()
    return F.normalize(vectors, dim=1)


def prepare(accepted: Path, expanded: Path, output: Path):
    """Encode each distinct description once. Training chooses its own split."""
    descriptions = Counter()
    sources = {}
    for path in (accepted, expanded):
        records = rows(path)
        counts = Counter(row["capability_description"] for row in records)
        descriptions.update(counts)
        sources[str(path)] = {
            "rows": len(records),
            "splits": dict(Counter(row["split"] for row in records)),
            "unique_descriptions": len(counts),
            "rows_with_paraphrases": sum(bool(row.get("paraphrases")) for row in records),
        }
    prompts = list(descriptions)
    vectors = embed_prompts(prompts)
    cache = dict(zip(prompts, vectors, strict=True))
    stats = {
        "encoder": asdict(TEXT),
        "sources": sources,
        "unique_descriptions": len(cache),
        "duplicate_rows": descriptions.total() - len(cache),
    }
    output.mkdir(parents=True, exist_ok=True)
    torch.save(cache, output / "embeddings.pt")
    (output / "stats.json").write_text(json.dumps(stats, indent=2) + "\n")


if __name__ == "__main__":
    torch.set_num_threads(2)
    prepare(
        Path(".runs/multilayer/results/accepted.jsonl"),
        Path(".runs/synthetic/expanded/capabilities.jsonl"),
        Path(".runs/weightgen/text"),
    )
