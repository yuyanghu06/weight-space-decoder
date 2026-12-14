"""Run the same neural policy on current front and wrist images every 1/30 second."""

import itertools
import math
import re
from collections import defaultdict
from contextlib import ExitStack
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import torch

from . import general_layouts, general_policy, sorting_policy, vla_boxes, vla_policy
from .so101 import LIMITS
from .synthetic_scene import FPS, FRAMES
from .vla_data import Cameras
from .vla_device import camera_device
from .vla_encoder import FrozenEncoder

_BATCH = 16
_LOW, _HIGH = np.asarray(LIMITS).T


@lru_cache(maxsize=1)
def _encoder_for(device):
    return FrozenEncoder().to(device)


def _encoder():
    return _encoder_for(camera_device())


def _language(system, prompts):
    sentences = list(dict.fromkeys([system, *prompts]))
    return dict(zip(sentences, _encoder().text(sentences), strict=True))


def _timing(sim):
    """Match the command and passive settling periods of the demonstration recorder."""
    steps = getattr(sim, "horizon", FRAMES)
    boxes = sim.task.get("behavior") == "sort_boxes"
    return steps, FPS if boxes else 3 * FRAMES - steps


@torch.inference_mode()
def _run(sims, weights, system, prompts, record=None, *, intervention=None):
    """Only the evaluator sees the simulator. A policy gets two images and two texts."""
    steps, settle = _timing(sims[0])
    if any(_timing(sim) != (steps, settle) for sim in sims):
        raise ValueError("Expected equal episode lengths within a batch")
    policy = vla_policy.Policy(
        weights, system.expand(len(sims), -1), torch.stack(prompts)
    )
    encoder = _encoder()
    clipped = np.zeros(len(sims), dtype=int)
    if record is not None:
        record.update(
            targets_rad=[],
            states_rad=[],
            planned_steps=steps,
            settle_steps=settle,
            camera_frames=list(range(steps)),
            wrist_frames=list(range(steps)),
        )
        if hasattr(sims[0], "object_xyz"):
            record["object_xyz"] = []

    def advance(actions):
        if record is not None:
            record["targets_rad"].append(actions[0].tolist())
            record["states_rad"].append(sims[0].state.tolist())
            if "object_xyz" in record:
                record["object_xyz"].append(sims[0].object_xyz.tolist())
        for sim, action in zip(sims, actions, strict=True):
            sim.step(action)

    with Cameras(sims[0]) as cameras:
        for step in range(steps):
            if intervention is not None:
                intervention.before_capture(step, sims)
            front, wrist = (
                np.stack(view) for view in zip(*(cameras.read(sim) for sim in sims))
            )
            new_text = None
            if intervention is not None:
                new_text = intervention.observe(step, front, wrist)
            vision = encoder.images(front, wrist)
            raw = policy.step(vision, instructions=new_text).numpy()
            if raw.shape != (len(sims), 6) or not np.isfinite(raw).all():
                raise ValueError("Expected six finite joint angles per simulation")
            actions = np.clip(raw, _LOW, _HIGH)
            clipped += np.count_nonzero(raw != actions, axis=1)
            if intervention is not None:
                intervention.actions.append(actions.copy())
            advance(actions)

    # The policy has finished. Let physics settle with the final actuator
    # setpoint unchanged, as in the archived demonstrations. No extra decisions.
    for _ in range(settle):
        advance(actions)
    if record is not None:
        record["clipped_joint_values"] = int(clipped[0])
    return [
        {
            "metrics": sim.metrics(),
            "active_steps": steps,
            "settle_steps": settle,
            "clipped_joint_values": int(count),
        }
        for sim, count in zip(sims, clipped, strict=True)
    ]


def rollout(sim, weights, prompt, system=vla_policy.DEFAULT_SYSTEM, record=None):
    """Run one scene. Keep replay measurements separate from the inputs to the model."""
    text = _language(system, [prompt])
    (run,) = _run([sim], [weights], text[system], [text[prompt]], record)
    group = sim.task.get("behavior", sim.task.get("family"))
    order = requested_order(group, run["metrics"], prompt)
    metrics = _result(group, run["metrics"], order)["metrics"]
    if record is not None:
        record.update(metrics=metrics, instruction=prompt, system=system)
    return metrics


def requested_order(group, metrics, instruction):
    """Score named pickup sequences after physics. This never chooses actions."""
    if group not in ("sort", "sort_three"):
        return ()
    text = instruction.casefold()
    if not re.search(r"\b(first|then|starting with|in that order)\b", text):
        return ()
    colors = [row["color"] for row in metrics["objects"]]
    named = list(dict.fromkeys(word for word in re.findall(r"\w+", text) if word in colors))
    if len(named) < len(colors) - 1:
        return ()
    return tuple(named + [c for c in colors if c not in named])


def _result(group, metrics, order=()):
    """Measure completed physics. For an explicit sequence, check each actual lift."""
    if group == "sort_boxes":
        reward = sorting_policy.reward(metrics)
    else:
        metrics = general_policy.score(metrics)
        if order:
            frames = {
                row["color"]: row["lifted_at_frame"] for row in metrics["objects"]
            }
            if sorted(order) != sorted(frames):
                raise ValueError("Requested order must name each cube exactly once")
            lifts = [frames[color] for color in order]
            followed = None not in lifts and all(
                a < b for a, b in itertools.pairwise(lifts)
            )
            placed = metrics["success"]
            metrics = dict(
                metrics,
                requested_order=list(order),
                lifted_in_order=followed,
                any_order_success=placed,
                ordered_success=placed and followed,
                success=placed and followed,
            )
        if group == "hold":
            # SyntheticScene samples a point even when there is no target.
            metrics = dict(metrics, goal_xy_m=None)
        reward = general_policy.reward(metrics)
    success = bool(metrics["success"])
    if not math.isfinite(reward) or (not success and reward >= 0):
        raise ValueError(
            "Expected finite simulation reward and a negative score for failure"
        )
    return {"success": success, "reward": float(reward), "metrics": metrics}


@dataclass(frozen=True)
class Trial:
    """Scene details for the evaluator and scorer. None enter the action network."""

    group: str
    task: dict
    seed: int
    weights: dict
    instruction: str
    order: tuple = ()

    @classmethod
    def sample(cls, group, split, index, weights, instruction):
        if group == "sort_boxes":
            task = vla_boxes.task_for(split, index)
            seed = task["seed"]
        else:
            task = general_layouts.task_for(group, split, index)
            seed = general_layouts.seed_for(group, split, index)
        return cls(group, task, seed, weights, instruction)

    def scene(self):
        if self.group == "sort_boxes":
            # The saved extrapolation layouts predate the full-arm box simulator.
            return vla_boxes.simulation(
                dict(self.task, behavior="sort_boxes"), self.seed
            )
        return general_layouts.scene(self.task, self.seed)


def _batch(trials, system, text, *, intervention=None):
    with ExitStack() as stack:
        sims = [stack.enter_context(trial.scene()) for trial in trials]
        runs = _run(
            sims,
            [t.weights for t in trials],
            text[system],
            [text[t.instruction] for t in trials],
            intervention=intervention,
        )
    for trial, run in zip(trials, runs, strict=True):
        order = trial.order or requested_order(trial.group, run["metrics"], trial.instruction)
        run.update(_result(trial.group, run["metrics"], order))
        run.update(seed=trial.seed, instruction=trial.instruction, system=system)
    return runs


def evaluate_trials(trials, system=vla_policy.DEFAULT_SYSTEM):
    """Batch compatible simulator horizons, preserving caller order and policy identity."""
    if not trials:
        return []
    text = _language(system, [trial.instruction for trial in trials])
    batches = defaultdict(list)
    for number, trial in enumerate(trials):
        boxes = trial.group == "sort_boxes"
        if boxes:
            moves = len(trial.task["items"])
        else:
            moves = (
                len(trial.task["colors"])
                if trial.group in ("sort", "sort_three")
                else 1
            )
        batches[boxes, moves].append((number, trial))
    results = [None] * len(trials)
    for rows in batches.values():
        for start in range(0, len(rows), _BATCH):
            numbers, jobs = zip(*rows[start : start + _BATCH])
            for number, run in zip(numbers, _batch(jobs, system, text), strict=True):
                results[number] = run
    return results


def evaluate(jobs, system=vla_policy.DEFAULT_SYSTEM):
    """Evaluate (group, split, index, packed_weights, instruction) jobs in caller order."""
    return evaluate_trials([Trial.sample(*job) for job in jobs], system)
