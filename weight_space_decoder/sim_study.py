"""Add one explicitly labeled simulation example to a separate training run."""

import json
import os
from pathlib import Path
from .sim_fit import COMMAND, DESCRIPTION, SOURCE, fit
from .study import rows


def add_simulation(data, directory, observations):
    directory.mkdir(parents=True, exist_ok=False)
    (directory / "adapters").mkdir()
    examples = rows(data / "manifest.jsonl")
    for path in [Path("schema.json"), *(Path(row["adapter"]) for row in examples)]:
        (directory / path).symlink_to(os.path.relpath(data / path, (directory / path).parent))
    path = "adapters/sim-place.safetensors"
    fit(data / "adapters" / f"{SOURCE}.safetensors", observations, directory / path)
    examples.append({"id": "sim-place", "task_id": "sim-place", "group": "simulation",
                     "split": "train", "adapter": path, "capability_description": DESCRIPTION,
                     "prompt": COMMAND, "source": SOURCE, "demonstration": "so101.demonstration()"})
    (directory / "manifest.jsonl").write_text("".join(json.dumps(r) + "\n" for r in examples))


if __name__ == "__main__":
    import sys
    add_simulation(*map(Path, sys.argv[1:]))
