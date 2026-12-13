# Weight Space Decoder

Describe a tabletop skill, watch a simulated SO-101 arm try it, then save the movement model that drove the arm. Everything runs on your Mac after setup. The app never connects to a physical robot.

[Watch the three-minute demo](https://github.com/yuyanghu06/weight-space-decoder/releases/download/v0.2.0/Weight-Space-Decoder.mp4) · [Release](https://github.com/yuyanghu06/weight-space-decoder/releases/tag/v0.2.0) · [Movement weights](https://huggingface.co/yuyanghu06/weight-space-decoder/tree/movement-v0.2.0) · [Simulation results](https://huggingface.co/datasets/yuyanghu06/weight-space-decoder/tree/grasp-study/grasp/results)

## Install the v0.2.0 alpha

Use an Apple Silicon Mac with the Xcode command line tools, uv, Rust 1.92 or newer and a current Node.js LTS with npm. Run these commands in Terminal.

```sh
git clone --branch v0.2.0 --depth 1 https://github.com/yuyanghu06/weight-space-decoder.git
cd weight-space-decoder
./install.sh
open "app/src-tauri/target/release/bundle/macos/Weight Space Decoder.app"
```

The first install needs internet access. The installer downloads and verifies `movement.safetensors` from Hugging Face. It also prepares the EmbeddingGemma 2 text model, arm meshes and [scene descriptions](https://huggingface.co/datasets/yuyanghu06/weight-space-decoder), then builds and signs the app locally. Keep the project folder in place. The app reads its weights and Python environments there.

## Try a skill

Enter **“Pick up the red cube and hold it”** or **“Put the red cube in the right tray”** and press Return. Play the 15-second recording in the preview or click the picture to expand it. **Download** saves a `.safetensors` file where you choose and opens a guide for testing it again.

The app matches your wording to one of 273 scenes and chooses a movement for **left**, **right** or **hold**. The pickup model reads the wrist camera and six joint angles. A second model uses the pickup plan to finish the movement. For placements, another wrist image helps the arm adjust its turn. The saved file includes the pickup weights and the chosen movement. It runs without SmolVLA. Requests for the same direction can use identical weights, while the camera view changes what the arm does.

The arm handles one movable object. The closest scene may differ from what you asked for, and the arm can miss the object or its destination. Check the preview before saving.

[Demo guide](DEMO.md) · [Mac app and saved runs](app/info.md) · [Project handoff](HANDOFF.md)

## What passed in the app

We tested one starting position in each of the 273 known layouts. The arm completed **243 of 260 scored attempts**. The other 13 layouts have no pass/fail rule. Each test ran for the full 15 seconds, including ten seconds at the final target to check whether the arm dropped the object.

We selected the layouts directly. This check measures how well the arm moves once the scene is chosen. It leaves out how often the app picks the right scene for a new request. [Results for each layout](https://github.com/yuyanghu06/weight-space-decoder/releases/download/v0.2.0/movement-layouts.json)

## Why the app uses movement models

We compared three ways to control the arm from the same **30 simulated starts across six familiar task descriptions**. The destinations were at similar distances and angles.

| Method | Tasks completed |
| --- | ---: |
| SmolVLA with generated weights alone | 1/30 |
| Learned movements with SmolVLA choosing the direction | 23/30 |
| Learned movements with the direction read from the original arm command | 30/30 |

The last method motivated v0.2.0. That earlier experiment used fixed command templates and ran before the foreground filter and final wrist correction. It did not test free-form requests or all 273 scenes. [Paired results and limitations](docs/grasp-training.md#fresh-starts-with-the-combined-system)

## SmolVLA research

The following experiments train generators that write changes to a SmolVLA base model. These changes are called LoRA adapters. Both the adapters and the app’s movement weights use the `.safetensors` extension. Only the adapters require a SmolVLA base model. Some commands below depend on research files in `.runs/` that the desktop installer does not download.

[Model versions](https://huggingface.co/yuyanghu06/weight-space-decoder) · [Full-policy training](docs/full-policy-training.md) · [Synthetic data](docs/synthetic-training.md) · [Grasp experiments](docs/grasp-training.md) · [Six continued training runs](docs/convergence.md) · [Expanded training](docs/expanded-training.md)

## Earlier SO-101 simulation

The [earlier study](HANDOFF.md#earlier-so-101-study) describes the checkpoints, a five-second replay and results on fresh simulator starts. For the trained two-stage model, run these commands from this checkout with the saved `.runs/` directory. Use fresh output folders.

```sh
bash examples/run-so101.sh hold .runs/my-hold
bash examples/run-so101.sh place .runs/my-place
```

Each command generates a 37-layer SmolVLA adapter, runs the policy with wrist images and measured joint angles, saves 150 sets of six radian targets, then replays them in MuJoCo. The two skills were trained with simulated examples. The public-only generator has no verified success on unfamiliar manipulation tasks.

[Train from the grouped sources](docs/so101-training.md) · [Source data](docs/corpus.md) · [Run a policy](docs/policy.md) · [Target file format](docs/so101.md#target-file)

## Earlier 32-layer pilot

Describe the robot policy you want, including the work it should handle and its setting. For example, “A policy for sorting blue LEGO bricks into the blue cup on a dark tabletop with mixed-color bricks and cups.” The generator learns from descriptions paired with the weights of policies trained for those settings. It produces a new adapter and can merge it into a fresh copy of SmolVLA so ordinary policy inference has no extra LoRA or generator calls.

The default schema covers the query and value projections in all 16 Action Expert blocks of the pinned `lerobot/smolvla_base`. The published configuration returns six action values per step. A seventh actuator would require a compatible policy head and matching data. [Pinned SmolVLA checkpoint](https://huggingface.co/lerobot/smolvla_base/tree/5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6) · [SO-101 setup](https://huggingface.co/docs/lerobot/so101)

New generators read policy descriptions with Google’s EmbeddingGemma 2 tokenizer and frozen text encoder. Each batch pads to its longest description. The encoder accepts up to 8,192 tokens including the task prefix and special tokens. Longer inputs raise an error with the actual count. Older MiniLM checkpoints load their original text encoder with its 512-token limit. [Google’s model card](https://huggingface.co/google/embeddinggemma-2)

## Pretrain from task descriptions and LoRA weights

`pretrain` first teaches the autoencoder to reproduce each original adapter. It then freezes the autoencoder and teaches the diffusion planner to predict its compact plans from one EmbeddingGemma 2 vector per description. The decoder generates a complete adapter layer by layer. `merge` writes the resulting updates into a fresh copy of SmolVLA.

After installing the package with `pip install -e .`, run the offline dummy-data check.

```sh
weight-space-decoder sanity-check --output .runs/pretrain-demo
```

The real training command accepts `--manifest`, `--schema`, `--config` and `--output`. Its default sentence width is 768, with 512 and 256 available through `--embedding-dim`. The guide includes a complete training, generation and merge example. [Dataset, shapes, losses and commands](docs/pretraining.md) · [Joint-training design](docs/design.md) · [Synthetic training results](docs/synthetic-training.md)

## Run the public LoRA pilot

Use Python 3.11 or 3.12 in a separate checkout so the research setup leaves the app environments intact. The pilot uses five training tasks and two validation tasks drawn from public adapters. The manifest pins model and demonstration dataset revisions. The source adapters also include state or action projections outside the expert. This project imports only the listed expert weights. The source configurations identify the base repository and omit an exact base revision.

```sh
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -e .

weight-space-decoder prepare-public examples/public-pilot.jsonl .runs/public-data
weight-space-decoder train \
  --schema .runs/public-data/schema.json \
  --manifest .runs/public-data/manifest.jsonl \
  --config examples/pilot-config.json \
  --output .runs/public-pilot --device auto
weight-space-decoder evaluate .runs/public-pilot/generator.pt \
  --manifest .runs/public-data/manifest.jsonl \
  --output .runs/public-pilot/evaluation.json
weight-space-decoder generate .runs/public-pilot/generator.pt \
  --description 'A policy for picking out a red block among colored blocks and placing it in the red target slot in a black-and-white checkerboard workspace.' \
  --output .runs/public-pilot/red-block.safetensors
weight-space-decoder merge .runs/public-pilot/red-block.safetensors \
  .runs/public-pilot/smolvla-red-block
```

The first run downloads the pinned text encoder, seven small PEFT adapters and, at merge time, the SmolVLA checkpoint. Choose a new path when repeating a run or exporting weights. Use LeRobot in a separate environment to load the merged directory. It includes the policy's camera keys and processors.

Use fresh output directories when preparing the capability dataset. Existing prepared manifests still contain their original text.

The trainer first learns how to reconstruct adapters (`codec.pt`), then how to predict their plans from text (`warmup-generator.pt`). It then trains the planner and decoder together. When the decoder predicts the wrong weights, both networks receive a correction. Training stops the first time the combined held-out loss increases from the previous epoch. It saves the lowest-loss weights, including the starting checkpoint as a candidate, in `generator.pt`.

To continue from an existing generator, use a fresh output directory. This loads the learned weights and starts a new optimizer. The first batch prints the adapter-reconstruction gradient and actual weight change for each output head in the `joint_gradient` JSON record. The trainer checks that all four values are finite and positive.

```sh
weight-space-decoder train-continuous .runs/public-pilot/generator.pt \
  --manifest .runs/public-data/manifest.jsonl --output .runs/continued --device cpu
```

The separate `evaluate` command generates an adapter from each held-out prompt using only its text. It compares the resulting `B @ A` against the reference update. An error below `1.0` beats applying zero update on these tasks.

### Train on the adapter generated from text alone

```sh
weight-space-decoder train-text-only .runs/public-pilot/generator.pt \
  --manifest .runs/public-data/manifest.jsonl --output .runs/text-only --device cpu
```

This command loads the saved generator and starts a fresh optimizer. Use a generator fitted on the capability dataset for an entirely capability-conditioned run. For each training prompt, it draws noise, samples a plan and generates every weight token using its own previous predictions. The sole training loss compares the completed `B @ A` with the reference update for each of the 32 layers. Both networks learn from this loss. The first batch logs the gradient and weight change in each output layer.

Validation uses the same text-only generation procedure as `evaluate`, with seed 17 for each held-out task. The trainer saves the earliest checkpoint with the lowest mean error in `generator.pt`, including the starting weights as a candidate. It checks after every epoch and stops on the first strict rise. Equal scores continue training. The baseline and each epoch also report `train_fixed_seed`, which scores all training pairs with a fixed model and the validation seed. The separate `train_generated_delta_error` averages errors observed during optimizer updates.

### Train for a fixed number of epochs with fading command hints

```sh
weight-space-decoder train-text-only .runs/quadrillion-capability/run/generator.pt \
  --manifest .runs/capability-data/manifest.jsonl --output .runs/hint20 \
  --hint-fade-epochs 20 --lr-scale 0.2 --device cpu
```

Every example includes the capability description. Early in the run the trainer appends the original demonstration command. The fraction of examples receiving that extra sentence drops linearly from 100% to zero, rounded to a whole number of examples per epoch. Training and validation scores with fixed noise use only the capability description throughout. The optimizer uses 0.00006 for both networks with the pilot checkpoint. Training completes all 20 epochs, and the output contains the earliest best `generator.pt` and the final `last-generator.pt`.

### Switch to EmbeddingGemma 2 and continue from existing weights

The first command keeps the previous generator’s trained adapter compressor. It teaches the planner to predict those compact plans from the new text features and teaches the decoder to reconstruct the original adapters. The second command starts from the end of that refit and runs 40 full epochs with capability descriptions alone. It scores the actual matrix updates generated from text after each epoch and saves both the best and the final generator.

```sh
weight-space-decoder refit-text-encoder .runs/quadrillion-hint20/run/generator.pt \
  --encoder google/embeddinggemma-2 --revision f9972ac22e696a105c482202646979e33e4b5a1e \
  --manifest .runs/capability-data/manifest.jsonl --output .runs/gemma-refit \
  --epochs 5 --lr-scale 0.2 --device cpu
weight-space-decoder train-text-only .runs/gemma-refit/last-generator.pt \
  --manifest .runs/capability-data/manifest.jsonl --output .runs/gemma-full \
  --epochs 40 --lr-scale 0.2 --device cpu
```

### Train with your own pairs

1. Run `weight-space-decoder schema dataset/schema.json --rank 16` after creating `dataset/`. All examples must have the same base checkpoint and target shapes. Adjust `--rank` to match your data.
2. Run `weight-space-decoder import-peft PATH_TO_PEFT_DIR dataset/adapter.safetensors --schema dataset/schema.json` for each pair. The input folder contains `adapter_config.json` and `adapter_model.safetensors`. The importer folds the PEFT scale into SVD factors and writes the project’s internal format. Already canonicalized factors can be loaded directly when their keys and shapes match the schema and their scale is included.
3. Write a JSON object per line in `dataset/manifest.jsonl`. Put the policy’s intended skills and documented setting in `capability_description`. The original demonstration command may be preserved in `prompt`. A legacy manifest containing only prompts still reads those commands. Each complete manifest uses one kind of conditioning text. Use task IDs consistently across paraphrases so a single task stays in one split. `adapter` is a path relative to the manifest. Include at least one record each for `train` and `val`.

```json
{"task_id":"blue-lego","capability_description":"A policy for sorting blue LEGO bricks into the blue cup on a dark tabletop with mixed-color bricks and cups.","prompt":"Pick a blue lego and place it in blue cup","adapter":"adapter.safetensors","split":"train"}
```

### Run from a Quadrillion workspace

The same training commands run in a signed-in Qualia workspace terminal with PyTorch installed. Use `--device cuda` for a workspace with a visible GPU, or `--device cpu` for a CPU check. The training inputs are the repository and the pinned adapter files named in the source manifest. Save the workspace’s `generator.pt` and `evaluation.json` to keep the checkpoint and its results. [Qualia documentation](https://docs.quadrillion.ai/)

## Verify locally

```sh
OMP_NUM_THREADS=2 python -m unittest discover -s tests -v
```
