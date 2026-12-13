"""Prepare separate training, tuning and test descriptions for the 263 retry tasks."""

from pathlib import Path

import torch

from .hybrid_text import WIDTH, embed_prompts
from .retry_eval import _reword


SOURCES = (("original.pt", 8), ("demos.pt", 255))
PREFIX = "A model that can "
TRAIN_OPENINGS = (
    "Generate me a model that can ",
    "Teach a robot to ",
    "I want a model that knows how to ",
    "Give me a model that can ",
    "The arm should be able to ",
)
TUNE_OPENING = "I need the robot arm to "
TEST_OPENING = "I'd like a model able to "
KINDS = {
    "train": ["canonical"] + ["rewrite"] * 10 + ["opening"] * 5,
    "tune": ["opening", "rewrite"],
    "test": ["opening", "rewrite"],
}


def _variants(task):
    behavior = task.get("behavior")
    if behavior is None:
        from .language_original import variants
    elif behavior == "sort":
        from .language_sort import variants
    elif behavior in ("stack", "tool"):
        from .language_manipulation import variants
    elif behavior in ("push", "pull", "rotate"):
        from .language_motion import variants
    else:
        raise ValueError(f"Unexpected retry task {behavior!r}")
    return variants(task)


def _key(text):
    return "".join(c for c in text.casefold() if c.isalnum())


def _load(path):
    return torch.load(path, map_location="cpu", weights_only=True, mmap=True)


def _inputs(root):
    retry = root / "retry592"
    tasks = []
    for filename, count in SOURCES:
        data = _load(retry / filename)
        if len(data["tasks"]) != count or data["ids"] != [t["id"] for t in data["tasks"]]:
            raise ValueError(f"Unexpected retry task IDs in {filename}")
        tasks.extend(data["tasks"])
    cache = _load(retry / "prompts.pt")
    ids = [task["id"] for task in tasks]
    if (len(set(ids)) != len(ids) or cache["ids"] != ids
            or cache["texts"] != [task["capability_description"] for task in tasks]):
        raise ValueError("Retry task IDs and descriptions must match the canonical prompt cache in order")
    vectors = cache["vectors"]
    if vectors.shape != (len(tasks), WIDTH) or vectors.dtype != torch.float32 or not vectors.isfinite().all():
        raise ValueError("Expected a finite canonical MiniLM vector for each retry task")

    # Use the exact earlier rewording function, without opening any evaluation trajectories.
    _, reworded = _reword([("retry", task, (), i) for i, task in enumerate(tasks)])
    expanded = _load(root / "expanded592/prompts.pt")
    # Reconstruct the opening from expanded592/wording.json for every expanded task.
    earlier = ("I want my robot to " + t.removeprefix(PREFIX) for t in expanded if t.startswith(PREFIX))
    previous = set()
    for texts in (_load(root / "hybrid/text.pt"), expanded, earlier, cache["texts"],
                  cache["validation_texts"], reworded):
        previous.update(map(_key, texts))
    return tasks, vectors, previous


def _descriptions(tasks, previous):
    texts = {split: [] for split in KINDS}
    seen = {}
    for task in tasks:
        original = task["capability_description"]
        body = original.removeprefix(PREFIX)
        rewrites = _variants(task)
        if len(rewrites) != 12:
            raise ValueError(f"Expected 12 rewrites for {task['id']}")
        rows = {
            "train": [original, *rewrites[:10], *(prefix + body for prefix in TRAIN_OPENINGS)],
            "tune": [TUNE_OPENING + body, rewrites[10]],
            "test": [TEST_OPENING + body, rewrites[11]],
        }
        for split, row in rows.items():
            for kind, text in zip(KINDS[split], row, strict=True):
                key = _key(text)
                source = f"{task['id']} {split} {kind}"
                if not key or key in seen:
                    raise ValueError(f"Empty or duplicate prompt for {source} and {seen.get(key)}: {text}")
                if kind != "canonical" and key in previous:
                    raise ValueError(f"Earlier prompt reused for {source}: {text}")
                seen[key] = source
            texts[split].append(row)
    return texts


def prepare(root=Path(".runs")):
    output = root / "language263"
    paths = {split: output / f"{split}.pt" for split in KINDS}
    for path in paths.values():
        if path.exists():
            raise FileExistsError(path)
    tasks, canonical, previous = _inputs(root)
    ids = [task["id"] for task in tasks]
    descriptions = _descriptions(tasks, previous)
    splits = {}
    for split, rows in descriptions.items():
        # Embed each split separately so a saved tensor cannot reference another split's storage.
        start = 1 if split == "train" else 0
        fresh = embed_prompts([text for row in rows for text in row[start:]])
        columns = len(KINDS[split]) - start
        if (fresh.shape != (len(ids) * columns, WIDTH) or fresh.dtype != torch.float32
                or not fresh.isfinite().all()):
            raise ValueError(f"Expected finite MiniLM vectors for {split}")
        vectors = fresh.view(len(ids), columns, WIDTH)
        if split == "train":
            vectors = torch.cat((canonical[:, None], vectors), dim=1)
        splits[split] = dict(ids=ids, texts=rows, vectors=vectors, kinds=KINDS[split])

    output.mkdir(parents=True, exist_ok=True)
    for split, path in paths.items():
        with path.open("xb") as stream:
            torch.save(splits[split], stream)
    return {split: len(ids) * len(kinds) for split, kinds in KINDS.items()}


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    print(prepare())
