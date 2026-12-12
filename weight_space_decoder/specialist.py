"""Export a merged SmolVLA used for a single SO-101 simulation instruction."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from safetensors.torch import load_file, save_file
import torch
from torch import nn

from .policy import Profile, SO101Policy, rollout
from .sim_skills import COMMAND
from .smolvla import BASE_MODEL, BASE_REVISION


class FixedVocabulary(nn.Module):
    """Keep exactly the embeddings requested by the tokenizer and image markers."""

    def __init__(self, ids, weights):
        super().__init__()
        self.register_buffer("ids", ids)
        self.weight = nn.Parameter(weights, requires_grad=False)

    @classmethod
    def select(cls, original, token_ids):
        ids = token_ids.flatten().unique(sorted=True)
        return cls(ids, original.weight.detach().index_select(0, ids))

    def forward(self, tokens):
        index = torch.searchsorted(self.ids, tokens.contiguous()).clamp_max(len(self.ids) - 1)
        if not torch.equal(self.ids[index], tokens):
            raise ValueError("This policy only includes tokens from its saved command")
        return nn.functional.embedding(index, self.weight)


def specialize(model, tokens):
    vlm = model.vlm_with_expert.vlm
    text = vlm.model.text_model
    if model.add_image_special_tokens:
        tokens = torch.cat([tokens.flatten(), model.global_image_start_token, model.image_end_token])
    table = FixedVocabulary.select(text.get_input_embeddings(), tokens)
    text.set_input_embeddings(table)
    # SmolVLA's action expert reads hidden states. It never asks for next-word scores.
    vlm.lm_head = None
    return len(table.ids)


def weight_bytes(model):
    return sum(t.numel() * t.element_size() for t in model.parameters())


def store_exact(state):
    """Repack floats that came from bfloat16. Keep every changed bit in full precision."""
    packed, restore = {}, []
    for name, value in state.items():
        if value.dtype == torch.float32:
            candidate = value.bfloat16()
            if torch.equal(candidate.float(), value):
                value = candidate
                restore.append(name)
        packed[name] = value.contiguous()
    return packed, restore


def export(adapter, profile, destination):
    if destination.exists():
        raise FileExistsError(destination)
    runner = SO101Policy(Profile.load(profile), adapter, num_steps=1, draws=8, fixed_noise=True)
    agent = runner.policy
    before = weight_bytes(agent)
    observation = {"task": COMMAND, "observation.state": torch.zeros(6)}
    for name in runner.profile.cameras:
        observation[f"observation.images.{name}"] = torch.zeros(3, 256, 256)
    tokens = runner.pre(observation)["observation.language.tokens"]
    count = specialize(agent.model, tokens)
    state, restore = store_exact(agent.state_dict())
    destination.mkdir(parents=True)
    agent.config.save_pretrained(destination)
    runner.profile.save(destination / "profile.json")
    weights = destination / "specialist.safetensors"
    save_file(state, weights)
    meta = dict(command=COMMAND, base=BASE_MODEL, revision=BASE_REVISION, seed=17, draws=8,
                adapter_sha256=sha256(adapter.read_bytes()).hexdigest(), vocabulary=count,
                original_parameter_bytes=before, specialist_parameter_bytes=weight_bytes(agent),
                file_bytes=weights.stat().st_size, restore_fp32=restore)
    (destination / "specialist.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps({k: v for k, v in meta.items() if k != "restore_fp32"}))


class Specialist(SO101Policy):
    """Load the prepared controller without downloading or merging the original weights."""

    def __init__(self, directory):
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
        from lerobot.policies.smolvla.processor_smolvla import make_smolvla_pre_post_processors

        meta = json.loads((directory / "specialist.json").read_text())
        config = PreTrainedConfig.from_pretrained(directory)
        config.device = "cpu"
        config.load_vlm_weights = False
        self.command = meta["command"]
        self.profile = Profile.load(directory / "profile.json")
        self.policy = SmolVLAPolicy(config).eval().requires_grad_(False)
        # Restore the small table and original tensor dtypes before inference.
        model = self.policy.model.vlm_with_expert.vlm
        model.lm_head = None
        state = load_file(directory / "specialist.safetensors")
        for name in meta["restore_fp32"]:
            state[name] = state[name].float()
        prefix = "model.vlm_with_expert.vlm.model.text_model.embed_tokens."
        model.model.text_model.set_input_embeddings(FixedVocabulary(state[prefix+"ids"], state[prefix+"weight"]))
        self.policy.load_state_dict(state, strict=True, assign=True)
        if weight_bytes(self.policy) != meta["specialist_parameter_bytes"]:
            raise ValueError("Incorrect policy size after reload")
        self.pre, self.post = make_smolvla_pre_post_processors(config, self.profile.stats())
        self.fixed_noise = True
        self.rngs = [torch.Generator().manual_seed(meta["seed"] + 1000*i) for i in range(meta["draws"])]
        self.rng = self.rngs[0]

    def predict(self, images, state_rad, command):
        if command != self.command:
            raise ValueError("Use the command saved with this policy")
        return super().predict(images, state_rad, command)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cmd = parser.add_subparsers(dest="mode", required=True)
    pack = cmd.add_parser("export")
    pack.add_argument("adapter", type=Path)
    pack.add_argument("output", type=Path)
    pack.add_argument("--profile", type=Path, default=Path("examples/simulation-profile.json"))
    run = cmd.add_parser("run")
    run.add_argument("directory", type=Path)
    run.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.mode == "export":
        export(args.adapter, args.profile, args.output)
    else:
        runner = Specialist(args.directory)
        record = rollout(runner, runner.command, 150, 50)
        record.update(specialist=str(args.directory), seed=runner.rng.initial_seed(), draws=len(runner.rngs),
                      fixed_noise=True, num_steps=runner.policy.config.num_steps)
        with args.output.open("x") as f:
            print(json.dumps(record, indent=2), file=f)
        print(json.dumps(record["metrics"]))


if __name__ == "__main__":
    main()
