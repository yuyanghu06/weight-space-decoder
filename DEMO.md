# Show the simulated arm

[Install v0.3.0 Alpha on an Apple Silicon Mac](README.md#install-the-v030-alpha) · [Generator on Hugging Face](https://huggingface.co/yuyanghu06/weight-space-decoder/tree/generated-movement-v2) · [Training and tests](docs/movement-generation.md)

## Run the current demo

1. Open Weight Space Decoder. On first launch, press any key after the final question.
2. Enter **hold the red cube** and press Return. Press Play to watch the simulated arm. Click the picture to fill the window. Escape returns to the preview.
3. Go back and enter **lift the red cube**. Both prompts use the same layout. The generator writes different weights for the pickup, follow-through and wrist correction.
4. Try **Put the red cube in the right tray**. Watch whether the cube lands in the tray and stays there. The recording shows the actual attempt, including any miss.
5. Choose **Download** and select a new `.safetensors` filename. The next screen shows the path and [instructions for rerunning the saved model](app/info.md#save-and-test-the-weights).

In v0.3.0 the prompt alone determines all 25,576 movement values. The app then selects a scene for the simulation. The model uses the initial wrist image and joint angles to plan five seconds of movement. It takes a second look after command 88. The simulator keeps the last target for ten more seconds so you can see if the object slips.

The [simulation tests](docs/movement-generation.md#results-on-december-13-2026) recorded 139/144 completions on familiar tasks, 106/120 on diagnostic tasks and 23/30 on held-out test tasks. That last result covers only six tasks with five starts each. The tests supplied the correct scene directly. A live request can select the wrong scene.

## Archived v0.2.0 video

[Watch the three-minute v0.2.0 demo](https://github.com/yuyanghu06/weight-space-decoder/releases/download/v0.2.0/Weight-Space-Decoder.mp4). This recording shows the earlier app selecting among three learned movements. It predates the v0.3.0 generator.

## Earlier v3 demonstration

The rest of this page records the SmolVLA research demo behind v0.1.0. The scripts here require that study’s model cache, Python environments and local `.runs/` artifacts.

The original checkout contains the five-second comparison in `.runs/demo-show/hold-vs-place.mp4`, its final frame in `.runs/demo-show/hold-vs-place.png` and results from 40 runs in `.runs/hackathon/grid.json`.

**What the earlier video showed**

> Both arms get the same command, “Pick up the red cube.” The description selects a trained skill, and a neural network writes a small set of weights for SmolVLA. Change those weights and the same model either holds the cube or lets go in the tray.

Both scenes use the same simulated SO-101, wrist camera, initial pose, noise settings and frozen base model. The video replays the actual predicted joint targets in MuJoCo. The side view is for the audience. No physical arm is involved.

### Run v3 in the original research checkout

From the original project folder, use the cached models and give each run a new output folder.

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

### What passed in v3

| Skill | Centered start in the video | Same 20 shifted starts as the earlier model |
|---|---|---|
| Hold | Lifted 5.83 cm and held for 3.10 s | **18/20** |
| Place | Lifted 5.00 cm and settled in the tray for 0.93 s | **16/20** |

The checks shift the cube up to 1 cm on each axis and two starting joints by up to 0.02 radians. All 40 recordings replayed with identical metrics. No joint targets required clipping. These are repeat checks on known skills and previously used starting positions.

Hold requires a two-jaw lift of at least 3 cm lasting at least one second, ending within 4 cm horizontally of the start. Place requires the lifted cube to rest in the tray without jaw contact for at least 0.30 s. The raw `replay.json` field `success` only scores placement, so it reads false for a successful hold. The local report `.runs/demo-show/verification.json` scores each task separately.

### How v3 was trained

I reused 31 public training adapters and the two earlier simulated skills. **No new dataset was collected.** The two simulated skills received extra training. Their target weights share 36 layers and differ at the final action layer.

1. During training a learned encoder compresses the weight changes. Shared layers now get the same representation. The old method made similar tasks look equally far apart.
2. Google EmbeddingGemma 2 reads the description, up to 8,192 tokens including its prefix. A diffusion model removes noise in eight steps to produce a 32-number plan.
3. The decoder uses the previous layer's prediction to calculate the next. It writes both LoRA matrices for each of 37 layers directly. It can now produce weight changes the old model could never express.
4. [Quadrillion](https://app.quadrillion.ai/) trained the model on weight error and joint-angle error using saved SmolVLA features. I then ran one update on this Mac through SmolVLA itself using the saved wrist image and the first 50 training targets. The mean squared angle error fell **4.2%**, from 0.000404 to 0.000387 rad². That measures the first training reach only. Five validation tasks set the output scales for new descriptions.

The final [v3 generator](https://huggingface.co/yuyanghu06/weight-space-decoder/tree/v3) is 61 MB. Each generated adapter is about 3 MB and requires the SmolVLA base model. The local archive includes the following files.

- Hold and place weights in `.runs/demo-show/hold/adapter.safetensors` and `.runs/demo-show/place/adapter.safetensors`
- PEFT exports in `.runs/hackathon/peft/`
- Training log and angle errors in `.runs/hackathon/train.jsonl` and `.runs/hackathon/reach.json`

### Where v3 still overfits

The demo matches a description to the closest training description and generates the weights from that text vector. It runs the two supported cube skills. Rewording either request produced the same weights. A match does not establish that the robot understands a new task.

For an unseen description, bypass matching with the command below. This path writes experimental weights. It has no verified simulator behavior for new tasks.

```sh
.venv/bin/python -m weight_space_decoder.demo generate .runs/hackathon/generator.pt \
  --direct --description 'Place the yellow block beside the green cup.' --output .runs/new.safetensors
```

On six public tasks excluded from training and calibration, this direct path scored **0.98139** relative squared weight error. Lower is better and doing nothing scores 1. The earlier public-only generator scored 0.98736. A scaled average of training weights still did slightly better at 0.98060. The new model averaged about 0.00031 on the two simulator training targets. These numbers measure weight agreement. Simulator trials are needed to establish task completion.

The decoder can write new kinds of weight changes, but removing those new components improved weight error on all six tests. The old restriction is gone. The v3 examples gave the model little evidence about which changes a new task needs. The local audit is in `.runs/demo-audit/summary.md`.

### Reproduce the v3 research run

The original local research archive `.runs/hackathon-demo.zip` includes the video, code, generator, simulated arm assets, saved measurements and results. It omits the Python environments, Hugging Face model cache and original public weights. On another machine, set up both environments from the extracted folder and leave offline mode disabled until the models are cached. The two environments use different versions of Transformers.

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
