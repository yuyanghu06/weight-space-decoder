# One robot, two generated skills

[Play the five-second comparison](.runs/demo-show/hold-vs-place.mp4) · [Final frame](.runs/demo-show/hold-vs-place.png) · [Results from 40 runs](.runs/hackathon/grid.json)

**What to say on stage**

> Both arms get the same command, “Pick up the red cube.” The description selects a trained skill, and a neural network writes a small set of weights for SmolVLA. Change those weights and the same model either holds the cube or lets go in the tray.

Both scenes use the same simulated SO-101, wrist camera, initial pose, noise settings and frozen base model. The video replays the actual predicted joint targets in MuJoCo. The side view is for the audience. No physical arm is involved.

## Run it on this Mac

From the original project folder, use the cached models and give each run a new output folder. The MP4 above is ready to play without any setup.

```sh
export HF_HUB_OFFLINE=1
bash examples/hackathon.sh hold .runs/show-hold
bash examples/hackathon.sh 'In simulation, carry the red block to the tray on the right and let go.' .runs/show-place
open .runs/show-place/replay.mp4
```

The short name `place` also works. Each folder contains the description, the match in `generation.log`, the generated `adapter.safetensors`, 150 sets of six absolute joint angles in radians in `targets.json`, and the replay. SmolVLA reads the wrist image and joint positions every 50 frames. The simulation runs at 30 frames per simulated second. Generating and rendering takes longer than playing the clip.

To rebuild the comparison from those two folders, run

```sh
PYTHONPATH=.:.runs/policy-eval-mujoco .runs/policy-env/bin/python examples/render_demo.py \
  --hold .runs/show-hold --place .runs/show-place --output .runs/comparison.mp4
```

## What passed

| Skill | Centered start in the video | Same 20 shifted starts as the earlier model |
|---|---|---|
| Hold | Lifted 5.83 cm and held for 3.10 s | **18/20** |
| Place | Lifted 5.00 cm and settled in the tray for 0.93 s | **16/20** |

The checks shift the cube up to 1 cm on each axis and two starting joints by up to 0.02 radians. All 40 recordings replayed with identical metrics. No joint targets required clipping. These are repeat checks on known skills and previously used starting positions.

Hold requires a two-jaw lift of at least 3 cm lasting at least one second, ending within 4 cm horizontally of the start. Place requires the lifted cube to rest in the tray without jaw contact for at least 0.30 s. The raw `replay.json` field `success` only scores placement, so it reads false for a successful hold. [Video verification](.runs/demo-show/verification.json) scores each task separately.

## What changed

I reused 31 public training adapters and the two earlier simulated skills. **No new dataset was collected.** The two simulated skills received extra training. Their target weights share 36 layers and differ at the final action layer.

1. During training a learned encoder compresses the weight changes. Shared layers now get the same representation. The old method made similar tasks look equally far apart.
2. Google EmbeddingGemma 2 reads the description, up to 8,192 tokens including its prefix. A diffusion model removes noise in eight steps to produce a 32-number plan.
3. The decoder uses the previous layer's prediction to calculate the next. It writes both LoRA matrices for each of 37 layers directly. It can now produce weight changes the old model could never express.
4. [Quadrillion](https://app.quadrillion.ai/) trained the model on weight error and joint-angle error using saved SmolVLA features. I then ran one update on this Mac through SmolVLA itself using the saved wrist image and the first 50 training targets. The mean squared angle error fell **4.2%**, from 0.000404 to 0.000387 rad². That measures the first training reach only. Five validation tasks set the output scales for new descriptions.

The final [generator](.runs/hackathon/generator.pt) is 61 MB. Each generated adapter is about 3 MB and requires the SmolVLA base model. [Hold weights](.runs/demo-show/hold/adapter.safetensors) · [Place weights](.runs/demo-show/place/adapter.safetensors) · [PEFT exports](.runs/hackathon/peft/) · [Training log](.runs/hackathon/train.jsonl) · [Angle loss](.runs/hackathon/reach.json)

## Where it still overfits

The demo matches a description to the closest training description and generates the weights from that text vector. It runs the two supported cube skills. Rewording either request produced the same weights. A match does not establish that the robot understands a new task.

For an unseen description, bypass matching with the command below. This path writes experimental weights. It has no verified simulator behavior for new tasks.

```sh
.venv/bin/python -m weight_space_decoder.demo generate .runs/hackathon/generator.pt \
  --direct --description 'Place the yellow block beside the green cup.' --output .runs/new.safetensors
```

On six public tasks excluded from training and calibration, this direct path scored **0.98139** relative squared weight error. Lower is better and doing nothing scores 1. The earlier public-only generator scored 0.98736. A scaled average of training weights still did slightly better at 0.98060. The new model averaged about 0.00031 on the two simulator training targets. These numbers measure weight agreement, not task completion.

The decoder can write new kinds of weight changes, but removing those new components improved weight error on all six tests. The old restriction is gone. The current examples still give the model little evidence about which changes a new task needs. [Independent audit](.runs/demo-audit/summary.md)

## Reproduce the run

The ZIP includes the video, code, generator, simulated arm assets, saved measurements and results. It omits the Python environments, Hugging Face model cache and original public weights. On another machine, set up both environments from the extracted folder and leave offline mode disabled until the models are cached. The two environments use different versions of Transformers.

```sh
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e .
uv venv --python 3.12 .runs/policy-env
uv pip install --python .runs/policy-env/bin/python 'lerobot[smolvla]==0.5.1' 'mujoco==3.17.0' 'av==15.1.0' pyarrow pillow
bash examples/hackathon.sh place .runs/first-place
```

The extracted code was tested with the installed environments and cached models on this Mac. A fresh installation on another machine remains untested.

To repeat training in the original checkout, keep the existing data and use fresh output folders. The first command is the Quadrillion training step with local paths. The other two run the movement update and fit the output scales.

```sh
DATA=.runs/quad-so101/varied-data
.venv/bin/python -m weight_space_decoder.demo train "$DATA" .runs/skills/varied .runs/retrain --cache .runs/demo-dev/train-text.pt
PYTHONPATH=.:.runs/policy-eval-mujoco .runs/policy-env/bin/python -m weight_space_decoder.reach .runs/retrain/generator.pt .runs/reach-update
.venv/bin/python -m weight_space_decoder.demo calibrate .runs/reach-update/generator.pt "$DATA" .runs/retrained.pt
```

For training from the ZIP only, restore the same public weights first with the commands below. Then set `DATA=.runs/restored` in the training block above. The existing simulation measurements are included.

```sh
OMP_NUM_THREADS=1 .venv/bin/python -m weight_space_decoder.corpus examples/grouped.jsonl .runs/public
.venv/bin/python -m weight_space_decoder.sim_skills prepare .runs/public .runs/skills/varied .runs/restored
```
