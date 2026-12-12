"""Build the two expanded runs without changing any earlier split or weight."""

import json
import os
from pathlib import Path

import torch

from weight_space_decoder.study import digest, embed, rows
from weight_space_decoder.text import TextConfig


def prepare(root, original, additional, clean):
    torch.set_num_threads(4)
    prior = rows(original / "manifest.jsonl")
    old_train = [x for x in prior if x["split"] == "train"]
    validation = [x for x in prior if x["split"] == "val"]
    sources = rows(Path("examples/grouped.jsonl")) + rows(
        Path("examples/grouped-extra.jsonl")
    )
    training_ids = {x["id"] for x in old_train}
    assert training_ids == {x["id"] for x in sources if x["split"] == "train"} | {
        "sim-hold",
        "sim-place",
    }
    extra = [r for r in rows(clean) if r["related_split"] == "train"]
    assert len(extra) == 45 and all(r["related_task"] in training_ids for r in extra)
    protected = [x for x in sources if x["split"] != "train"] + [
        r for r in rows(clean) if r["related_split"] != "train"
    ]
    for field in ("repo", "dataset", "sha256", "capability_description"):
        assert not ({x[field] for x in protected} & {x[field] for x in extra})

    def commands(records):
        return {
            " ".join(c.casefold().split()).rstrip(".")
            for x in records
            for c in x["commands"]
        }

    assert commands(protected).isdisjoint(commands(extra))
    assert json.loads((original / "schema.json").read_text()) == json.loads(
        (additional / "schema.json").read_text()
    )
    for r in extra:
        assert (
            r["capability_description"].startswith("A policy for ")
            and r["prompt"] in r["commands"]
        )
        assert digest(additional / r["adapter"]) == r["rank16_sha256"]
    # Embed identical descriptions once, so repeated checkpoints get identical inputs.
    unique = {x["capability_description"]: x for x in reversed(old_train + extra)}
    desc = list(reversed(unique))
    vectors = embed([unique[t] for t in desc], TextConfig(representation="pooled"))
    assert torch.isfinite(vectors).all()
    lookup = dict(zip(desc, vectors, strict=True))
    for n in (17, 45):
        out = root / f"plus{n}"
        (out / "adapters").mkdir(parents=True, exist_ok=True)
        selected = [
            dict(
                r,
                task_id=r["related_task"],
                split="train",
                source_scale=r["source_alpha"] / r["source_rank"],
            )
            for r in extra
            if n == 45 or not r["same_dataset"]
        ]
        assert len(selected) == n
        train = old_train + selected
        ids = [r["id"] for r in train]
        assert len(set(ids)) == len(train)
        for records, base in [(prior, original), (selected, additional)]:
            for r in records:
                dst = out / r["adapter"]
                if not dst.exists():
                    dst.symlink_to(os.path.relpath(base / r["adapter"], dst.parent))
                assert dst.samefile(base / r["adapter"])
        (out / "schema.json").write_bytes((original / "schema.json").read_bytes())
        (out / "manifest.jsonl").write_text(
            "".join(json.dumps(x) + "\n" for x in train + validation)
        )
        torch.save(
            dict(
                ids=ids,
                text=torch.stack([lookup[x["capability_description"]] for x in train]),
            ),
            out / "train-text.pt",
        )
        print(
            out,
            len(train),
            "training rows",
            len({x["capability_description"] for x in train}),
            "texts",
            len(validation),
            "validation",
        )


if __name__ == "__main__":
    prepare(
        Path(".runs/expand"),
        Path(".runs/quad-so101/varied-data"),
        Path(".runs/search-more"),
        Path("examples/lora-cleaned.jsonl"),
    )
