"""Two SO-101 specialists with the same robot command and different LoRA weights."""

import argparse
import json
import os
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from .adapters import canonicalize, load_adapter, save_adapter
from .sim_fit import SOURCE, HEAD
from .smolvla import smolvla_schema

COMMAND = "Pick up the red cube."
SKILLS = {
    "sim-place": "A simulated SO-101 policy that picks up the red cube, carries it right and releases it into the red tray on a checkerboard table using a wrist camera.",
    "sim-hold": "A simulated SO-101 policy that lifts the red cube and keeps holding it above the center of the checkerboard table with the gripper closed, using a wrist camera.",
}


@torch.inference_mode()
def collect(source, profile, directory, draws=64, varied=False):
    """Run the frozen VLM once per observation, reuse its outputs for each noise draw."""
    from lerobot.policies.smolvla.modeling_smolvla import make_att_2d_masks
    from .policy import Profile, SO101Policy
    from .so101 import HOME, SO101Sim, START, demonstration

    directory.mkdir(parents=True, exist_ok=False)
    profile = Profile.load(profile)
    profile.save(directory / "profile.json")
    policy = SO101Policy(profile, source, num_steps=1)
    model = policy.policy.model
    std = torch.tensor(profile.action_std)
    features = []

    def capture(module, inputs, output):
        features.append(inputs[0].clone())

    hook = model.action_out_proj.register_forward_hook(capture)

    def observe(sim, noise):
        wrist = torch.from_numpy(sim.images()["wrist"]).permute(2, 0, 1).float() / 255
        batch = policy.pre({"observation.images.wrist": wrist, "task": COMMAND,
                            "observation.state": torch.tensor(sim.state, dtype=torch.float32)})
        images, masks = policy.policy.prepare_images(batch)
        embeddings, valid, attention = model.embed_prefix(
            images, masks, batch["observation.language.tokens"], batch["observation.language.attention_mask"],
            state=policy.policy.prepare_state(batch))
        _, cache = model.vlm_with_expert(attention_mask=make_att_2d_masks(valid, attention),
                                         position_ids=valid.cumsum(1)-1, inputs_embeds=[embeddings, None],
                                         use_cache=True, fill_kv_cache=True, past_key_values=None)
        inputs, predictions = [], []
        for z in noise.split(4):
            kv = {k: {name: value.expand(len(z), -1, -1, -1) for name, value in layer.items()}
                  for k, layer in cache.items()}
            result = model.denoise_step(prefix_pad_masks=valid.expand(len(z), -1), past_key_values=kv,
                                        x_t=z, timestep=torch.ones(len(z)))
            inputs.append(features.pop())
            predictions.append(policy.post((z - result)[:, :, :6]))
        return torch.cat(inputs), torch.cat(predictions)

    demo = demonstration()
    # Joint angles in radians and cube offsets in millimeters. The controller
    # only sees the wrist image and measured angles, never the coordinates.
    starts = [(0., 0., 0, 0)]
    if varied:
        starts.extend((pan, lift, x, y) for pan, lift in ((.025, -.015), (-.025, .015))
                      for x in (-8, 8) for y in (-8, 8))
        starts.extend([(.0, .02, 8, 0), (.0, -.02, -8, 0), (.025, .0, 0, 8), (-.025, .0, 0, -8)])
    totals = {name: (torch.zeros(720, 720, dtype=torch.double),
                     torch.zeros(720, 6, dtype=torch.double)) for name in SKILLS}
    for j, (pan, lift, x_mm, y_mm) in enumerate(starts):
        initial = list(HOME)
        initial[0] += pan
        initial[1] += lift
        xy = START[:2] + [x_mm / 1000, y_mm / 1000]
        first = 17 + j * draws
        noise = torch.stack([torch.randn(50, 32, generator=torch.Generator().manual_seed(s))
                             for s in range(first, first + draws)])
        shared = {}
        for name in SKILLS:
            path = demo["targets_rad"][:]
            if name == "sim-hold":
                path[64:] = [path[63]] * (len(path) - 64)
            with SO101Sim(initial_rad=initial, cube_xy_m=xy) as sim:
                gram, cross = totals[name]
                for i in range(0, len(path), 50):
                    if i not in shared:
                        shared[i] = observe(sim, noise)
                    hidden, predicted = shared[i]
                    chunk = path[i:i+50]
                    x = hidden.flatten(0, 1).double()
                    y = ((predicted.double() - torch.tensor(chunk)) / std).flatten(0, 1)
                    gram += x.T @ x
                    cross += x.T @ y
                    for target in chunk:
                        sim.step(target)
                metrics = sim.metrics()
                if not metrics["grasped_lift_3cm"] or (name == "sim-place" and not metrics["success"]):
                    raise RuntimeError("The demonstration did not lift or place the cube")
                if name == "sim-hold" and metrics["hold_seconds"] < 1:
                    raise RuntimeError("The demonstration dropped the cube")
                print(j, name, metrics, flush=True)
                shared.pop(100)
    for name, (gram, cross) in totals.items():
        save_file({"gram": gram, "cross": cross}, directory / f"{name}.safetensors",
                  metadata={"draws_per_start": str(draws), "command": COMMAND, "starts": json.dumps(starts)})
    hook.remove()


def fit(source, stats, output, ridge=1.):
    """Fit six action rows by regularized least squares, leave 36 layers unchanged."""
    schema = smolvla_schema(16, full=True)
    factors = load_adapter(source, schema)
    values = load_file(stats)
    gram, cross = values["gram"], values["cross"]
    correction = torch.linalg.solve(gram + torch.eye(len(gram), dtype=gram.dtype) * ridge, cross)
    a, b = factors[HEAD]
    weights = (b @ a)[:6] + correction.T.float()
    left = torch.zeros(32, 16)
    right = torch.zeros(16, 720)
    left[:6, :6] = torch.eye(6)
    right[:6] = weights
    factors[HEAD] = canonicalize(right, left)
    save_adapter(output, factors, schema=schema)


def prepare(data, stats, output):
    (output / "adapters").mkdir(parents=True, exist_ok=False)
    records = [json.loads(r) for r in (data / "manifest.jsonl").read_text().splitlines()]
    for path in [Path("schema.json"), *(Path(row["adapter"]) for row in records)]:
        (output / path).symlink_to(os.path.relpath(data / path, (output / path).parent))
    for name, description in SKILLS.items():
        path = f"adapters/{name}.safetensors"
        fit(data / "adapters" / f"{SOURCE}.safetensors", stats / f"{name}.safetensors", output / path)
        records.append(dict(id=name, task_id=name, group="simulation", split="train", adapter=path,
                            capability_description=description, source=SOURCE, command=COMMAND))
    (output / "manifest.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["collect", "prepare"])
    parser.add_argument("data", type=Path)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--varied", action="store_true", help="collect eight draws at each of 13 starts")
    args = parser.parse_args()
    torch.set_num_threads(3)
    if args.command == "collect":
        collect(args.data / "adapters" / f"{SOURCE}.safetensors", args.inputs, args.output,
                draws=8 if args.varied else 64, varied=args.varied)
    else:
        prepare(args.data, args.inputs, args.output)
