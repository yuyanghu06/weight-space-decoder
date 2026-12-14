"""Test whether changing only the instruction changes a placement into a hold."""

import json
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load

from . import general_layouts, vla_archive, vla_language, vla_policy, vla_runtime

GROUPS = ("box", "bowl", "target", "food", "screwdriver")
SWITCH_STEP = 25
CONDITIONS = {
    "place": ("place", "place"),
    "hold": ("hold", "hold"),
    "place_to_hold": ("place", "hold"),
    "hold_to_place": ("hold", "place"),
}


class _Switch:
    def __init__(self, final):
        self.final = torch.stack(final)
        self.actions = []

    def before_capture(self, step, sims):
        pass

    def observe(self, step, front, wrist):
        if step == SWITCH_STEP:
            return self.final


def _outcomes(metrics):
    """Apply the normal hold test to the same object in the placement scene."""
    displacement = np.subtract(metrics["object_xyz_m"][:2], metrics["start_xyz_m"][:2])
    held = metrics["hold_seconds"] >= 1 and np.linalg.norm(displacement) < 0.04
    return {"place": bool(metrics["success"]), "hold": bool(held)}


def evaluate(
    policy: Path, group: str, output: Path, start=232_000, count=5,
    *, record: vla_archive.Record | None = None,
    system=vla_policy.DEFAULT_SYSTEM, place_instruction=None, hold_instruction=None,
):
    """Use one file for all four instructions on each identical physical start.

    Broad layouts use guard indices starting at start. A specialist keeps its
    original scene recipe and uses fresh seeds outside its training examples.
    """
    if group not in GROUPS or (record is not None and record.group != group):
        raise ValueError("Expected a matching placement group and setting")
    if count < 1 or start < 0:
        raise ValueError("Expected a positive number of layouts and a nonnegative start")
    raw = policy.read_bytes()
    digest = sha256(raw).hexdigest()
    weights = load(raw)
    vla_policy.unpack(weights)
    commands = {
        "place": place_instruction or vla_language.commands(group)[0],
        "hold": hold_instruction or vla_language.commands("hold")[0],
    }
    text = vla_runtime._language(system, list(commands.values()))
    layouts = []
    for i in range(count):
        if record is None:
            index = start + i
            task = general_layouts.task_for(group, "guard", index)
            seed = general_layouts.seed_for(group, "guard", index)
        else:
            index = i
            task = record.task
            seed = 700_000_000 + record.seeds[0] + i
        layouts.append((index, task, seed))

    rows = []
    pairs = []
    batch = vla_runtime._BATCH // len(CONDITIONS)
    for first in range(0, count, batch):
        subset = layouts[first:first + batch]
        initial = [text[commands[a]] for a, _ in CONDITIONS.values()] * len(subset)
        final = [text[commands[b]] for _, b in CONDITIONS.values()] * len(subset)
        with ExitStack() as stack:
            sims = [
                stack.enter_context(general_layouts.scene(task, seed))
                for _, task, seed in subset for _ in CONDITIONS
            ]
            runs = vla_runtime._run(
                sims, [weights] * len(sims), text[system], initial, intervention=_Switch(final)
            )
        # The policy never sees the object position or either goal's score.
        results = iter(runs)
        for index, _, seed in subset:
            successes = {}
            for name, (before, after) in CONDITIONS.items():
                run = next(results)
                outcomes = _outcomes(run["metrics"])
                successes[name] = outcomes[after]
                rows.append(dict(
                    **run, index=index, seed=seed, sha256=digest, condition=name,
                    instruction=commands[before], final_instruction=commands[after],
                    switch_step=SWITCH_STEP if before != after else None,
                    placed=outcomes["place"], held=outcomes["hold"], success=outcomes[after],
                ))
            pairs.append(successes)

    report = {
        "policy": str(policy), "group": group, "sha256": digest, "system": system,
        "archive_id": record.id if record is not None else None, "split": "guard",
        "summary": {
            name: {"successes": sum(p[name] for p in pairs), "trials": count}
            for name in CONDITIONS
        },
        "paired": {
            "layouts": count,
            "both_from_start": sum(p["place"] and p["hold"] for p in pairs),
            "both_switched": sum(p["place_to_hold"] and p["hold_to_place"] for p in pairs),
            "all_four": sum(all(p.values()) for p in pairs),
        },
        "trials": rows,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report
