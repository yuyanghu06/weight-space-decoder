# Diffusion and layer-by-layer movement generation

The [100M research model](https://huggingface.co/yuyanghu06/weight-space-decoder/tree/diffusion-ar-100m) writes a standalone policy for one simulated SO-101 arm. The [v0.3.0 app](https://github.com/yuyanghu06/weight-space-decoder/releases/tag/v0.3.0) still uses the smaller [single-pass generator](https://github.com/yuyanghu06/weight-space-decoder/blob/v0.3.0/docs/movement-generation.md).

## What happens after a prompt

Frozen MiniLM encodes the sentence into 384 numbers. A diffusion planner starts from a repeatable draw of random noise and refines a 32-number plan over eight steps. A recurrent decoder writes eight successive groups of weights. Each step receives a learned summary of the previous group's prediction. The groups cover pickup normalization and basis, five pickup layers, transfer and a second wrist correction. In total the generator writes 25,576 values across 21 tensors. It receives no scene IDs or stored task policies at inference.

The planner has 75,646,592 trainable parameters and the decoder has 24,353,408. Both start from fresh weights. The total of 100,000,000 excludes MiniLM's 22,713,216 frozen parameters and fixed buffers. The movement targets come from simulation. This is a standalone movement model for MuJoCo. No physical robot was tested.

## Generate a file

Use the v0.3.0 source and Python dependencies, with the eight Python files from this branch's `weight_space_decoder/` added to the package. From the project root, with the Python environment active, download the frozen encoder and checkpoint once.

```sh
hf download sentence-transformers/all-MiniLM-L6-v2 --revision 1110a243fdf4706b3f48f1d95db1a4f5529b4d41 --include 'config.json' 'model.safetensors' 'tokenizer*' 'special_tokens_map.json' 'vocab.txt'
hf download yuyanghu06/weight-space-decoder generator.pt --revision diffusion-ar-100m --local-dir .runs/hybrid/public
HF_HUB_OFFLINE=1 python -m weight_space_decoder.hybrid_generator .runs/hybrid/public/generator.pt 'put a cube in a tray on the right' .runs/hybrid/right.safetensors
```

Use a new output filename each time. The generator file has SHA-256 `eee0b56746f753f3e4e54b67f1fabb2e48c535e941b90df442622e885b8fe167`. The output uses the same standalone policy format as v0.3.0.

## Training and stopping

Use the [movement dataset](https://huggingface.co/datasets/yuyanghu06/weight-space-decoder/tree/9be36792c9c99bf673a27ada2ca8add7bdb8531a) with its documented file layout and the [v0.3.0 setup](https://github.com/yuyanghu06/weight-space-decoder/blob/v0.3.0/README.md) for the scene catalog, MuJoCo and arm files. The training split has 144 policies, 7,200 demonstrations and ten descriptions per task. Only training examples determine the plan targets, weight scaling, text normalization and wrist correction targets.

First the generator learned to reconstruct policy weights from the plan and denoise noisy plans. Next it learned from the difference between demonstrated joint commands and those produced by its own generated weights. Each stage selected the best movement score on 24 tuning layouts, each with two wordings and 50 demonstrations. The score adds twice the mean absolute pickup error to the mean absolute transfer error in radians. This check uses the first observation. The simulator also exercises the second wrist correction.

| Stage | Best epoch | Stopped | Best tuning error | Final tuning error |
| --- | ---: | ---: | ---: | ---: |
| Weight prediction | 29 | 47 | 0.05177 | 0.06508 |
| Joint commands | 16 | 34 | 0.03765 | 0.04497 |

Both stages stopped after 18 epochs without meaningful improvement. Training losses kept falling while tuning errors worsened. We restored the best checkpoint each time. The thresholds for resetting the wait were 0.00005 and 0.00002 radians respectively.

Finally, 192 training simulations compared paired plan changes. A closer miss earns a smaller penalty and every failure earns a negative reward. Only the last 17,952 planner parameters were updated in this phase. Completion on the 24 tuning starts went from 18 to 20. Update 3 gave the best result. The run stopped at update 8 after five updates without improvement.

## Independent simulation checks

Each trial used the requested task's layout. A wrong-prompt control rotated the generated policies halfway around each split while keeping initial conditions fixed. These are previously benchmarked layouts excluded from this model's training and selection. Several object and destination combinations are familiar.

| Layouts | Research generator | Wrong prompt | v0.3.0 |
| --- | ---: | ---: | ---: |
| 24 diagnostic, five starts each | 105/120 | 27/120 | 106/120 |
| Six test, five starts each | 18/30 | 12/30 | 23/30 |

The research generator lifted the object at least 3 cm on 147 of 150 starts, completed 123 and needed no joint clipping. The six test layouts still gave 18/30 with 450 steps instead of 150. The green block on the white target and yellow banana on the blue plate both failed all five starts. On a separate fresh start for each of the 144 training tasks it completed 137. Those training results do not measure new layouts.

On the same tray layout and seed, “put a cube in a tray” lifted the cube 5.85 cm but missed the tray. “Put a cube in a tray on the right” succeeded. The short clip for this model shows the second trial. Prompt wording and scene retrieval matter. These measurements do not establish reliability on arbitrary prompts.

## Reproduce the experiment

Use fresh output directories. Set the Python path for the project's simulation dependencies. The reported supervised training used Apple Silicon with MPS. CPU training is also available. Numerical results can vary across devices.

```sh
export PYTHONPATH=.:.runs/policy-eval-mujoco HF_HUB_OFFLINE=1
python -m weight_space_decoder.hybrid_text
python -m weight_space_decoder.hybrid_train --device mps --output .runs/hybrid/first
python -m weight_space_decoder.hybrid_reward --checkpoint .runs/hybrid/first/action.pt --output .runs/hybrid/reward
for split in diagnostic test
do
  python -m weight_space_decoder.hybrid_evaluate --checkpoint .runs/hybrid/reward/best.pt --split "$split" --frames 150 --starts 5 --mismatched --output ".runs/hybrid/$split.json"
done
```
