"""Fit a simulation-only SmolVLA action head from recorded demonstration features."""

import argparse
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from .adapters import canonicalize, load_adapter, save_adapter
from .smolvla import smolvla_schema

COMMAND = "Pick up the red cube and place it in the red tray."
DESCRIPTION = (
    "A policy for a simulated SO-101 moving the red cube from the middle of a checkerboard "
    "into a red tray to the right. The camera is on the wrist and the arm starts at home."
)
SOURCE = "purple-cube-in-box"
HEAD = "model.action_out_proj"


def collect(source, output):
    from .policy import Profile, SO101Policy
    from .so101 import SO101Sim, demonstration

    demo = demonstration()
    assert demo["metrics"]["success"]
    states = torch.tensor(demo["states_rad"])
    actions = torch.tensor(demo["targets_rad"])
    profile = Profile(("wrist",), "radians", states.mean(0).tolist(), states.std(0).clamp_min(.05).tolist(),
                      actions.mean(0).tolist(), actions.std(0).clamp_min(.05).tolist())
    runner = SO101Policy(profile, source, num_steps=1, fixed_noise=True)
    output.mkdir(parents=True, exist_ok=True)
    profile.save(output / "profile.json")
    features, residuals = [], []

    def observe(module, inputs, result):
        features.append(inputs[0][0].cpu().clone())

    hook = runner.policy.model.action_out_proj.register_forward_hook(observe)
    with SO101Sim() as sim:
        for start in range(0, len(actions), 50):
            predicted = runner.predict(sim.images(), sim.state, COMMAND)
            target = actions[start:start + 50]
            # At one step the output is noise minus the predicted velocity.
            residuals.append((torch.from_numpy(predicted) - target) / torch.tensor(profile.action_std))
            for row in demo["targets_rad"][start:start + 50]:
                sim.step(row)
    hook.remove()
    save_file({"hidden": torch.cat(features), "residual": torch.cat(residuals)}, output / "readout.safetensors")


def fit(source, features, output):
    schema = smolvla_schema(16, full=True)
    factors = load_adapter(source, schema)
    observations = load_file(features)
    x, y = observations["hidden"].double(), observations["residual"].double()
    # Minimum norm solution. Only six output rows control the arm. The other
    # outputs are discarded in the one-step policy and never fed back into it.
    correction = torch.linalg.lstsq(x, y, driver="gelsd").solution
    a, b = factors[HEAD]
    update = b @ a
    update[:6] += correction.T.float()
    update[6:] = 0
    u, s, vh = torch.linalg.svd(update, full_matrices=False)
    factors[HEAD] = canonicalize(vh[:16], u[:, :16] * s[:16])
    save_adapter(output, factors, schema=schema)
    print(f"Fit {len(x)} action rows, normalized RMSE {(x @ correction - y).square().mean().sqrt():.6g}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["collect", "fit"])
    parser.add_argument("source", type=Path)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.command == "collect":
        collect(args.source, args.directory)
    else:
        fit(args.source, args.directory / "readout.safetensors", args.directory / "sim-place.safetensors")


if __name__ == "__main__":
    main()
