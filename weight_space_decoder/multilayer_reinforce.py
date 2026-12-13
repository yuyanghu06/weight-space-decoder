"""Continue a supervised adapter generator using paired simulator rewards."""

import argparse
from collections import defaultdict
from contextlib import ExitStack
from itertools import count
import json
import math
from pathlib import Path
from random import Random
from tempfile import NamedTemporaryFile, TemporaryDirectory

import torch
from torch.distributions import Normal

from .adapters import save_adapter
from .full_adapter import FullAdapterSwap
from .grasp_objective import GraspFocusScene, grasp_reward
from .multilayer_evaluate import record_matches, write_json
from .multilayer_generator import decode, digest, network_from_checkpoint, read_accepted, read_inputs
from .multilayer_reward import reward
from .policy import Profile, SO101Policy
from .study import rows
from .synthetic_fit import PROFILE_PATH
from .synthetic_rollout import DRAW_SEEDS, play
from .synthetic_scene import FPS, FRAMES, SyntheticScene

SEED_BASE = 60_000_000
SEED_STRIDE = 100
VALIDATION_INTERVAL = 12


def policy_loss(mean, samples, rewards, sigma):
    """Use raw rewards to weight the log density of fixed sampled coefficients."""
    log_prob = Normal(mean, sigma).log_prob(samples.detach()).sum(dim=-1)
    return -(log_prob * rewards.detach()).mean()


def scheduled_index(families, step, seed):
    cycle, group_index = divmod(step - 1, len(families))
    choices = list(families[group_index])
    sweep, position = divmod(cycle, len(choices))
    Random(seed + group_index * 97 + sweep * 1009).shuffle(choices)
    return choices[position]


def frozen_inputs(checkpoint, accepted, capabilities, vectors, tasks):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    if "rl_step" in saved:
        raise ValueError("Select the original supervised checkpoint when starting or resuming reinforcement")
    hashes = {
        "accepted": digest(accepted), "capabilities": digest(capabilities), "vectors": digest(vectors),
    }
    if any(saved["hashes"][key] != value for key, value in hashes.items()):
        raise ValueError("The accepted adapters or text inputs differ from the supervised checkpoint")
    descriptions, text = read_inputs(capabilities, vectors)
    if tasks is None and "tasks" in saved["hashes"]:
        tasks = capabilities.with_name("tasks.jsonl")
    hashes["tasks"] = digest(tasks or capabilities)
    if saved["hashes"].get("tasks", hashes["tasks"]) != hashes["tasks"]:
        raise ValueError("Original simulator manifest differs from the supervised checkpoint")
    original = descriptions if tasks is None else rows(tasks)
    if len(original) != len(descriptions) or any(
        dict(task, capability_description=description["capability_description"]) != description
        for task, description in zip(original, descriptions, strict=True)
    ):
        raise ValueError("Original simulator tasks must match capability rows aside from the description")
    admitted, indices, _, schema = read_accepted(accepted, descriptions)
    if schema.to_dict() != saved["schema"] or saved["train_ids"] != [row["id"] for row in admitted]:
        raise ValueError("Supervised checkpoint schema or admitted training IDs do not match")
    if saved["teacher_sha256"] != {row["id"]: row["adapter_sha256"] for row in admitted}:
        raise ValueError("The supervised checkpoint refers to different teacher adapter files")
    families = defaultdict(list)
    for index in indices:
        task = original[index]
        if task["split"] != "train" or not task["command"].strip():
            raise ValueError(f"Expected a training setting with its original command: {task['id']}")
        families[task["group"]].append(index)
    if len(families) != 6:
        raise ValueError("Reinforcement requires admitted training settings from each of the six families")
    space = [checkpoint.parent / "space" / f"{i:04d}.safetensors" for i in range(len(schema.layers))]
    for path, checksum in zip(space, saved["space_sha256"], strict=True):
        if digest(path) != checksum:
            raise ValueError(f"Generator basis checksum disagrees: {path}")
    return saved, schema, space, original, text, dict(sorted(families.items())), hashes


def save_checkpoint(path, state):
    with NamedTemporaryFile(dir=path.parent, delete=False) as file:
        temporary = Path(file.name)
        try:
            torch.save(state, file)
            file.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def trial_rewards(task, records, seeds, *, grasp_focus=False):
    if not record_matches(records, seeds):
        raise ValueError(f"Incorrect rollout length or paired starts: {task['id']}")
    score = grasp_reward if grasp_focus else reward
    values = [float(score(task, trial["metrics"])) for trial in records]
    if any(
        not math.isfinite(value)
        or (value != 1.0 if trial["metrics"]["success"] else not -1.0 <= value < 0)
        for value, trial in zip(values, records, strict=True)
    ):
        raise ValueError("Expected reward +1 for completed tasks and a negative reward for every miss")
    return values


def observation_options(actions_per_observation, plan_retention, retain_gripper, aligned_refresh=False):
    if type(actions_per_observation) is not int or not 1 <= actions_per_observation <= 50:
        raise ValueError("Choose between 1 and 50 actions per wrist observation")
    if not 0 <= plan_retention <= 1:
        raise ValueError("Plan retention must be between 0 and 1")
    options = {}
    if actions_per_observation != 50:
        options["actions_per_observation"] = actions_per_observation
    if plan_retention or retain_gripper:
        if actions_per_observation != 10:
            raise ValueError("Plan retention requires a 10-action observation interval")
        options.update(plan_retention=plan_retention, retain_gripper=retain_gripper)
    if aligned_refresh:
        if actions_per_observation != 10:
            raise ValueError("Aligned refresh requires a 10-action observation interval")
        options["aligned_refresh"] = True
    return options


def rollout_pair(
    runner, swap, task, seeds, coefficients, schema, space, scratch, *,
    grasp_focus=False, actions_per_observation=50, plan_retention=0.0, retain_gripper=False,
    aligned_refresh=False,
):
    results = {}
    scene_type = GraspFocusScene if grasp_focus else SyntheticScene
    observation = observation_options(actions_per_observation, plan_retention, retain_gripper, aligned_refresh)
    with ExitStack() as stack, TemporaryDirectory(dir=scratch) as tmp:
        scenes = [stack.enter_context(scene_type(task, seed)) for seed in seeds]
        try:
            for label, score in zip(("plus", "minus"), coefficients, strict=True):
                path = Path(tmp) / "sample.safetensors"
                save_adapter(path, decode(score.cpu(), schema, space), schema=schema)
                swap.load(path)
                for sim, seed in zip(scenes, seeds, strict=True):
                    sim.reset_episode(seed)
                records = play(runner, task, scenes, frames=FRAMES, **observation)
                rewards = trial_rewards(task, records, seeds, grasp_focus=grasp_focus)
                results[label] = {
                    "adapter_sha256": digest(path),
                    "trials": [dict(trial, reward=value) for trial, value in zip(records, rewards, strict=True)],
                }
        finally:
            swap.restore()
    return results


def reward_tensor(task, receipt, seeds, device, *, grasp_focus=False):
    averages = []
    for label in ("plus", "minus"):
        trials = receipt[label]["trials"]
        values = trial_rewards(task, trials, seeds, grasp_focus=grasp_focus)
        if values != [trial["reward"] for trial in trials]:
            raise ValueError(f"Saved rewards do not match the simulator outcomes: {task['id']}")
        averages.append(sum(values) / len(values))
    return torch.tensor(averages, device=device)


def run(
    checkpoint, accepted, capabilities, vectors, output, *, steps=None, starts=2,
    sigma=0.5, lr=None, seed=17, device="cpu", profile=PROFILE_PATH, tasks=None,
    save_every=None, monitor=None, grasp_focus=False, actions_per_observation=50,
    plan_retention=0.0, retain_gripper=False, aligned_refresh=False,
):
    adaptive = steps is None
    if adaptive != (monitor is not None):
        raise ValueError("Choose either a fixed step limit or a validation monitor")
    if ((steps is not None and steps < 1) or not 1 <= starts <= SEED_STRIDE
            or not math.isfinite(sigma) or sigma <= 0
            or (lr is not None and (not math.isfinite(lr) or lr <= 0))
            or (save_every is not None and save_every < 1)):
        raise ValueError("Choose positive steps, sigma, learning rate and save interval, with 1–100 paired starts")
    rollout_options = observation_options(actions_per_observation, plan_retention, retain_gripper, aligned_refresh)
    if output.resolve() == checkpoint.resolve() or output.parent.resolve() != checkpoint.parent.resolve():
        raise ValueError("Save the reinforcement checkpoint beside the supervised checkpoint with a new filename")
    saved, schema, space, original, text, grouped, hashes = frozen_inputs(
        checkpoint, accepted, capabilities, vectors, tasks
    )
    billion = saved.get("size", "tiny") == "billion"
    lr = lr if lr is not None else (0.001 if billion else 0.0001)
    save_every = save_every if save_every is not None else (12 if billion else 1)
    optimization = {
        "name": "sgd" if billion else "adam", "momentum": 0.0 if billion else None,
        "max_grad_norm": 1.0, "parameter_dtype": "float32", "lr": lr,
    }
    settings = Profile.load(profile)
    if (settings.units != "radians" or settings.fps != FPS or settings.chunk_size != 50
            or list(settings.cameras) != ["wrist"]):
        raise ValueError("Expected a 30 Hz radian policy profile with one wrist camera and 50-step chunks")
    text = text * math.sqrt(saved["text_width"])
    families = list(grouped.values())
    provenance = {
        "version": 1, "parent_sha256": digest(checkpoint),
        "reward_sha256": digest(Path(__file__).with_name("multilayer_reward.py")),
        "source_hashes": {**hashes, "profile": digest(profile)},
        "train_groups": {group: [original[i]["id"] for i in ids] for group, ids in grouped.items()},
        "frames": FRAMES, "fps": FPS, "starts": starts, "seed_base": SEED_BASE,
        "seed_stride": SEED_STRIDE, "draw_seeds": list(DRAW_SEEDS),
        "seed": seed, "sigma": sigma, "lr": lr, "device": device,
    }
    if billion:
        provenance.update(version=2, optimizer=optimization, exploration="plan", layer_decoder_frozen=True)
    if adaptive:
        provenance["validation_interval"] = VALIDATION_INTERVAL
    provenance.update(rollout_options)
    reward_options = {}
    if grasp_focus:
        reward_options["grasp_focus"] = True
        provenance["grasp_focus_sha256"] = digest(Path(__file__).with_name("grasp_objective.py"))
    template = {name: value for name, value in saved.items() if name != "state"}
    evidence = output.with_suffix(".rollouts")
    state = saved
    complete, checksums = 0, []
    if not adaptive and output.exists():
        state = torch.load(output, map_location="cpu", weights_only=True, mmap=True)
        export_keys = (
            "schema", "train_ids", "teacher_sha256", "hashes", "space_sha256",
            "text_width", "hidden", "output_width", "size", "network_config",
        )
        if state.get("rl_provenance") != provenance or any(
            state.get(key) != saved.get(key) for key in export_keys
        ):
            raise ValueError("Saved reinforcement checkpoint has different training inputs or settings")
        complete, checksums = state["rl_step"], state["rl_evidence_sha256"]
        if len(checksums) != complete or steps < complete:
            raise ValueError("Saved reinforcement history exceeds the requested step budget")
        for step, checksum in enumerate(checksums, start=1):
            if digest(evidence / f"step-{step:06d}.json") != checksum:
                raise ValueError(f"Saved reinforcement evidence changed for step {step}")
        if complete == steps:
            return state
    evidence.mkdir(exist_ok=True)
    model = network_from_checkpoint(state, device).eval()
    if any(parameter.dtype != torch.float32 for parameter in model.parameters()):
        raise ValueError("Reinforcement requires FP32 generator parameters")
    if billion:
        model.requires_grad_(False)
        model.conditioner.requires_grad_(True)
        model.planner.requires_grad_(True)
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = (
        torch.optim.SGD(trainable, lr=lr, momentum=0.0, foreach=False)
        if billion else torch.optim.Adam(trainable, lr=lr)
    )
    if complete and not billion:
        optimizer.load_state_dict(state["rl_optimizer"])
    del saved, state

    def simulator():
        policy = SO101Policy(settings, device=device, num_steps=1)
        policy.policy.eval().requires_grad_(False)
        return policy, FullAdapterSwap(policy.policy)

    def payload(step):
        return dict(
            template, state=model.state_dict(), rl_provenance=provenance, rl_step=step,
            rl_optimizer=optimizer.state_dict(), rl_evidence_sha256=checksums.copy(),
            rl_optimization=optimization, rl_save_every=None if adaptive else save_every,
        )

    def predict(prompt):
        return model.sample_plan(prompt) if billion else model(prompt)

    runner = swap = None
    if adaptive:
        # On restart, reconstruct from the supervised baseline and the saved
        # reward receipts. A monitor's best file need not be the last step.
        runner, swap = simulator()
        with torch.no_grad():
            state = payload(0)
            if monitor.check(0, model, state, runner=runner, swap=swap):
                return state
        del state
    for step in count(complete + 1):
        index = scheduled_index(families, step, seed)
        task = original[index]
        first_seed = SEED_BASE + (step - 1) * SEED_STRIDE
        seeds = list(range(first_seed, first_seed + starts))
        prompt = text[index].to(device)
        if billion or adaptive:
            # Keep the large conditioner's saved activations out of the simulator phase.
            with torch.no_grad():
                mean = predict(prompt)
        else:
            mean = predict(prompt)
        generator = torch.Generator().manual_seed(seed + step - 1)
        offset = torch.randn(mean.shape, generator=generator).to(mean) * sigma
        samples = torch.stack((mean.detach() + offset, mean.detach() - offset))
        header = {
            "step": step, "id": task["id"], "group": task["group"], "task": task,
            "seeds": seeds, "scores": samples.tolist(), "provenance": provenance,
        }
        path = evidence / f"step-{step:06d}.json"
        if path.exists():
            receipt = json.loads(path.read_text())
            if any(receipt[key] != value for key, value in header.items()):
                raise ValueError(f"Saved rollout inputs changed for step {step}")
        else:
            if runner is None:
                runner, swap = simulator()
            with torch.no_grad():
                coefficients = model.decode_plan(samples) if billion else samples
            receipt = {
                **header, **rollout_pair(
                    runner, swap, task, seeds, coefficients, schema, space, evidence,
                    **rollout_options, **reward_options,
                ),
            }
            write_json(path, receipt)
        rewards = reward_tensor(task, receipt, seeds, device, **reward_options)
        reward_tie = rewards[0].item() == rewards[1].item()
        grad_norm = 0.0
        if not reward_tie:
            if billion or adaptive:
                mean = predict(prompt)
            loss = policy_loss(mean, samples, rewards, sigma)
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(
                trainable, 1.0, error_if_nonfinite=True,
            ).item()
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            del loss
        del mean
        checksums.append(digest(path))
        if not adaptive and (step % save_every == 0 or step == steps):
            state = payload(step)
            save_checkpoint(output, state)
        print(json.dumps({
            "step": step, "id": task["id"], "plus_reward": rewards[0].item(),
            "minus_reward": rewards[1].item(), "gradient_norm": grad_norm,
            "reward_tie": reward_tie,
        }), flush=True)
        if adaptive:
            if step % VALIDATION_INTERVAL == 0:
                # The monitor saves its best payload synchronously. Its
                # tensors refer to this model to avoid a second weight copy.
                with torch.no_grad():
                    state = payload(step)
                    if monitor.check(step, model, state, runner=runner, swap=swap):
                        return state
                del state
        elif step == steps:
            return state


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "accepted", "capabilities", "vectors", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--steps", type=int, required=True, help="Total update limit, including completed steps")
    parser.add_argument("--starts", type=int, default=2)
    parser.add_argument("--sigma", type=float, default=0.5)
    parser.add_argument("--lr", type=float, help="Default: 0.001 for billion, 0.0001 for tiny")
    parser.add_argument("--save-every", type=int, help="Default: every 12 steps for billion, every step for tiny")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    parser.add_argument("--profile", type=Path, default=PROFILE_PATH)
    parser.add_argument("--tasks", type=Path, help="Original simulator manifest, if separate from capabilities")
    parser.add_argument("--grasp-focus", action="store_true", help="Grade failed grasps by alignment and lift")
    parser.add_argument("--actions-per-observation", type=int, default=50, help="Run this many actions before taking a fresh wrist image")
    parser.add_argument("--plan-retention", type=float, default=0.0, help="Retain this fraction of the original plan at a 10-action cadence")
    parser.add_argument("--retain-gripper", action="store_true", help="Keep the original jaw action for each 50-action plan")
    parser.add_argument("--aligned-refresh", action="store_true", help="Use the refreshed action slots matching elapsed time in each 50-action plan")
    torch.set_num_threads(4)
    run(**vars(parser.parse_args()))
