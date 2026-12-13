"""Cache the benchmark and alternate wording for the 263 failed training tasks."""

import json
from pathlib import Path

import torch

from . import retry_demos, retry_original
from .expanded_prompts import CACHE
from .hybrid_evaluate import EMBEDDINGS
from .hybrid_text import WIDTH, embed_prompts
from .skill_collect import digest


BENCHMARK = Path(".runs/expanded592/benchmark")
OUTPUT = Path(".runs/retry592/prompts.pt")


def validation_text(description: str) -> str:
    prefix = "A model that can "
    if not description.casefold().startswith(prefix.casefold()):
        raise ValueError("Expected a capability description")
    return "Please make a model that can " + description[len(prefix):]


def prepare() -> int:
    # Use the same selectors as the demonstrations to preserve row correspondence.
    hashes = json.loads((BENCHMARK / "summary.json").read_text())["embeddings_sha256"]
    ids, texts, vectors = [], [], []
    for split, select, count, path, name in (
        ("fit", retry_original.missed_tasks, 8, EMBEDDINGS, "hybrid"),
        ("new", retry_demos.missed_tasks, 255, CACHE, "expanded"),
    ):
        report = json.loads((BENCHMARK / f"{split}.json").read_text())
        tasks = select(report)
        if len(tasks) != count or digest(path) != hashes[name]:
            raise ValueError(f"Unexpected {split} failures or changed MiniLM cache")
        cache = torch.load(path, map_location="cpu", weights_only=True)
        for task in tasks:
            text = task["capability_description"]
            ids.append(task["id"])
            texts.append(text)
            vectors.append(cache[text])

    if len(set(ids)) != len(ids):
        raise ValueError("Expected distinct failed task IDs")
    validation_texts = [validation_text(text) for text in texts]
    result = dict(ids=ids, texts=texts, vectors=torch.stack(vectors),
                  validation_texts=validation_texts, validation_vectors=embed_prompts(validation_texts))
    for values in (result["vectors"], result["validation_vectors"]):
        if (values.shape != (len(ids), WIDTH) or values.dtype != torch.float32
                or not values.isfinite().all()):
            raise ValueError("Expected one finite MiniLM vector per failed task")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("xb") as stream:
        torch.save(result, stream)
    return len(ids)


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    print(f"Cached prompts for {prepare()} failed tasks in {OUTPUT}")
