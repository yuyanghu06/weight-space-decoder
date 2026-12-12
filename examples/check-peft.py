"""Load the standard PEFT export, merge in float32 and reproduce one simulation."""

import argparse
import json
from pathlib import Path

from peft import PeftModel, get_peft_model_state_dict
from safetensors.torch import load_file
import torch

from weight_space_decoder.policy import Profile, SO101Policy, rollout
from weight_space_decoder.sim_skills import COMMAND
from weight_space_decoder.so101 import replay


def check(directory, reference, output):
    runner = SO101Policy(Profile.load(Path("examples/simulation-profile.json")),
                         num_steps=1, draws=8, fixed_noise=True)
    config = json.loads((directory / "adapter_config.json").read_text())
    # PEFT safe_merge rounds the delta to the base dtype before addition.
    # Promote just these layers so that the sum is rounded once, as in the runner.
    layers = [runner.policy.get_submodule(name) for name in config["target_modules"]]
    dtypes = [module.weight.dtype for module in layers]
    for module in layers:
        module.float()
    wrapped = PeftModel.from_pretrained(runner.policy, str(directory), is_trainable=False, local_files_only=True)
    actual = get_peft_model_state_dict(wrapped)
    expected = load_file(directory / "adapter_model.safetensors")
    assert actual.keys() == expected.keys() and len(actual) == 74
    for name, tensor in actual.items():
        torch.testing.assert_close(tensor.float(), expected[name].float(), rtol=0, atol=0)
    runner.policy = wrapped.merge_and_unload(safe_merge=True).eval()
    for module, dtype in zip(layers, dtypes, strict=True):
        module.to(dtype=dtype)
    result = rollout(runner, COMMAND, 150, 50)
    result.update(peft=str(directory), seed=17, fixed_noise=True, draws=8, num_steps=1)
    baseline = json.loads(reference.read_text())
    assert result["targets_rad"] == baseline["targets_rad"]
    assert result["metrics"] == baseline["metrics"] == replay(result)
    with output.open("x") as f:
        print(json.dumps(result, indent=2), file=f)
    print("All 74 tensors loaded and 900 angles reproduced exactly.", directory)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for item in ("directory", "reference", "output"):
        parser.add_argument(item, type=Path)
    torch.set_num_threads(4)
    check(**vars(parser.parse_args()))
