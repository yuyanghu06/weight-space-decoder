"""Run one frozen VLA export on randomized layouts, stored layouts, or paired interventions."""

import argparse
import json
from collections import defaultdict
from dataclasses import replace
from hashlib import sha256
from itertools import count as counter
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load

from . import general_layouts, vla_policy
from . import vla_runtime as runtime
from .vla_language import commands

# Change the observations after motion begins, before a typical first pickup.
_CHANGE_STEP = 10
_SHIFT_M = 0.015


def _shift(sim):
    """Move actual props sideways before imaging. Leave arm state and goal unchanged."""
    behavior = sim.task.get("behavior")
    fixed = {"drawer": "cabinet", "rotate": "mount", "tool": "stand"}
    if behavior in fixed:
        sim.model.body(fixed[behavior]).pos[1] += _SHIFT_M
    if behavior not in ("drawer", "rotate"):
        # Free object joints follow the six arm joints. Move every loose piece
        # in a sort together so the intervention preserves their separation.
        items = getattr(sim, "cubes", getattr(sim, "items", None))
        if items is not None:
            for item in items:
                item.qpos[1] += _SHIFT_M
        else:
            sim.data.qpos[7] += _SHIFT_M
        # A nudge by the evaluator should earn no movement credit.
        if behavior in ("ball", "push"):
            sim.start = sim.data.qpos[6:8].copy()
        if behavior == "pull":
            sim.last_xy = sim.data.qpos[6:8].copy()
    sim.mj.mj_forward(sim.model, sim.data)


class _Intervention:
    """Change one input per trial, with the donor itself running unmodified."""

    def __init__(self, trials, text, replacement):
        self.index = {name: i for i, name in enumerate(trials)}
        self.actions = []
        self.updated = torch.stack([text[t.instruction] for t in trials.values()])
        self.updated[self.index["change_instruction"]] = text[replacement]

    def before_capture(self, step, sims):
        if step == _CHANGE_STEP:
            _shift(sims[self.index["move_props"]])

    def observe(self, step, front, wrist):
        if step >= _CHANGE_STEP:
            for view, images in (("front", front), ("wrist", wrist)):
                images[self.index[f"swap_{view}"]] = images[self.index["donor"]]
                images[self.index[f"mask_{view}"]] = 0
        if step == _CHANGE_STEP:
            return self.updated


def interventions(trial, donor, system):
    """Compare matched rollouts, including whether reversed requests reverse actual lifts."""
    trials = {
        "normal": trial,
        "swap_front": trial,
        "swap_wrist": trial,
        "mask_front": trial,
        "mask_wrist": trial,
        "move_props": trial,
    }
    pads = trial.group in ("sort", "sort_three")
    if pads:
        order = tuple(trial.task["colors"])
        trials["specified_order"] = replace(
            trial, instruction=commands(trial.group, order)[0], order=order
        )
        opposite = commands(trial.group, order[::-1])[0]
        trials["reverse_order"] = replace(
            trial, instruction=opposite, order=order[::-1]
        )
        trials["change_instruction"] = replace(
            trials["specified_order"], order=order[::-1]
        )
    else:
        # These environments only define one goal. Measure the original goal's
        # completion and action sensitivity, not success at following a new goal.
        opposite = "Leave everything in place. Keep the arm still."
        trials["change_instruction"] = trial
    trials["donor"] = donor
    text = runtime._language(
        system, [t.instruction for t in trials.values()] + [opposite]
    )
    probe = _Intervention(trials, text, opposite)
    results = runtime._batch(list(trials.values()), system, text, intervention=probe)
    actions = np.stack(probe.actions)
    rows = []
    for name, result in zip(trials, results, strict=True):
        if name == "donor":
            continue
        result.update(condition=name)
        if name not in ("normal", "specified_order"):
            reference = "normal"
            if pads and name in ("reverse_order", "change_instruction"):
                reference = "specified_order"
            start = 0 if name == "reverse_order" else _CHANGE_STEP
            diff = np.abs(
                actions[:, probe.index[name]] - actions[:, probe.index[reference]]
            )
            result.update(
                compared_to=reference,
                intervention_step=start,
                before_max_delta_rad=float(diff[:start].max(initial=0)),
                first_max_delta_rad=float(diff[start].max()),
                after_mean_delta_rad=float(diff[start:].mean()),
            )
            if name.startswith("swap_"):
                result.update(donor_seed=donor.seed)
            if name == "change_instruction":
                result.update(
                    new_instruction=opposite,
                    scored_against="new_order" if pads else "original_goal",
                )
            if name == "move_props":
                result.update(shift_y_m=_SHIFT_M)
        rows.append(result)
    return rows


def _donor(trial, split, index):
    """Use a separate camera source with the same simulator time budget."""
    for i in counter(index + 1):
        other = runtime.Trial.sample(
            trial.group, split, i, trial.weights, trial.instruction
        )
        if trial.group != "sort_boxes" or len(trial.task["items"]) == len(
            other.task["items"]
        ):
            return other


def _manifest_rows(path, group, start, count):
    """Use actual shifted tasks and reset seeds. Discard the old beta's policy fields."""
    with path.open() as rows:
        for line in rows:
            entry = json.loads(line)
            if entry["group"] != group or entry["index"] < start:
                continue
            if count is not None and entry["index"] >= start + count:
                continue
            yield {
                key: entry[key] for key in ("index", "level", "factor", "task", "seed")
            }


def evaluate(
    policy,
    group,
    output,
    *,
    instruction=None,
    system=vla_policy.DEFAULT_SYSTEM,
    split="guard",
    start=None,
    count=None,
    manifest=None,
    paired=False,
):
    """Load one file before sampling any scene. All subsequent trials use that exact snapshot."""
    raw = policy.read_bytes()
    digest = sha256(raw).hexdigest()
    weights = load(raw)
    vla_policy.unpack(weights)
    instruction = instruction or commands(group)[0]
    rows = []
    if manifest is not None:
        if paired or split != "test":
            raise ValueError(
                "Use --split test without interventions for the frozen manifest"
            )
        start = 52000 if start is None else start
        entries = list(_manifest_rows(manifest, group, start, count))
        trials = [
            runtime.Trial(group, e["task"], e["seed"], weights, instruction)
            for e in entries
        ]
        for entry, result in zip(
            entries, runtime.evaluate_trials(trials, system), strict=True
        ):
            rows.append(
                dict(
                    result,
                    index=entry["index"],
                    condition=entry["level"],
                    factor=entry["factor"],
                )
            )
    else:
        start = 230_000 if start is None else start
        indices = range(start, start + (8 if count is None else count))
        if paired:
            for index in indices:
                trial = runtime.Trial.sample(group, split, index, weights, instruction)
                other = _donor(trial, split, index)
                rows.extend(
                    dict(r, index=index) for r in interventions(trial, other, system)
                )
        else:
            jobs = [(group, split, index, weights, instruction) for index in indices]
            for index, result in zip(
                indices, runtime.evaluate(jobs, system), strict=True
            ):
                rows.append(dict(result, index=index, condition="normal"))
    if not rows:
        raise ValueError("No layouts to evaluate")
    conditions = defaultdict(list)
    for row in rows:
        row["sha256"] = digest
        conditions[row["condition"]].append(row)
    summary = {
        name: {
            "successes": sum(row["success"] for row in subset),
            "trials": len(subset),
            "mean_reward": sum(row["reward"] for row in subset) / len(subset),
        }
        for name, subset in conditions.items()
    }
    report = {
        "group": group,
        "split": split,
        "policy": str(policy),
        "sha256": digest,
        "manifest": str(manifest) if manifest else None,
        "summary": summary,
        "trials": rows,
    }
    if group in ("sort", "sort_three"):
        report["scoring"] = (
            "All cubes must reach matching pads. Only trials with a requested_order "
            "in their metrics also require the measured lifts to follow that order."
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument(
        "--group", required=True, choices=(*general_layouts.GROUPS, "sort_boxes")
    )
    parser.add_argument(
        "--instruction",
        help="Text for the policy. The normal pad test accepts any order. "
        "Use --interventions for scored pickup-order requests.",
    )
    parser.add_argument("--system", default=vla_policy.DEFAULT_SYSTEM)
    parser.add_argument("--split", choices=("guard", "test"), default="guard")
    parser.add_argument("--start", type=int)
    parser.add_argument("--count", type=int)
    parser.add_argument(
        "--manifest", type=Path, help="Stored control and shifted test layouts"
    )
    parser.add_argument("--interventions", action="store_true", dest="paired")
    parser.add_argument("--output", type=Path, required=True)
    torch.set_num_threads(1)
    result = evaluate(**vars(parser.parse_args()))
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
