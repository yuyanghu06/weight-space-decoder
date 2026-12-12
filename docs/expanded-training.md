# SmolVLA retraining with the additional LoRAs

Keep the original hackathon model as the default. Both expanded models pass the centered cube demo, but neither improves the average weight prediction on the two held-out groups. The original model and its evaluation files are unchanged.

[17-addition model](../.runs/expand/plus17/generator.pt) · [45-addition model](../.runs/expand/plus45/generator.pt) · [Cleaned descriptions](../examples/lora-cleaned.jsonl) · [Watch a new placement](../.runs/expand/live45/replay.mp4)

## What the model read

The [source catalog](../examples/lora-candidates.jsonl) had 73 rows. I rewrote the 64 documented rows as descriptions of what the policy was trained to do, which objects it handles and what it sees. The demonstration commands, cameras, source revisions and file hashes remain separate. I left nine undocumented rows out and reserved 12 relatives of validation tasks and seven relatives of test tasks.

For [the bread adapter](https://huggingface.co/chy626/bread_plate_smolvla_lora/tree/1b098544274bb09e27acbea84a52e521d925dddc) the command was “Pick the bread and place it in the plate”. The generator now reads “A policy for picking up bread and placing it on a plate with an SO-101 using two camera views.” Both models also matched a reworded version to this example. I generated the [bread weights](../.runs/expand/plus17/bread.safetensors) from the cleaned description. The cube simulator cannot test the bread task.

I trained both models from scratch in the [Quadrillion workspace](https://app.quadrillion.ai/) under `so101-study/clean-dec12`. Each kept the original 31 public training examples and two simulator skills. The first added 17 adapters from 13 other datasets. The second included those 17 and another 28 trained on existing datasets. Both used the same 40 distinct descriptions, up from 33. Only seven new descriptions were unique relative to training. Identical descriptions share a single EmbeddingGemma 2 vector.

## Results

The entries below measure squared error in the actual changes to the 37 layers, divided by each target's squared size. Lower is better. Making no weight change scores 1. The public tests feed the written description directly into the generator without matching it to a saved training description.

| Measurement | Original | Added 17 | Added 45 |
|---|---:|---:|---:|
| Training examples including simulation | 33 | 50 | 78 |
| Original 31 training examples only | 0.60821 | 0.79659 | 0.81750 |
| All public training examples in each run | 0.60821 | 0.76007 | 0.71395 |
| Five validation tasks used to set scales | 0.96834 | 0.96689 | 0.96809 |
| Six original test tasks | **0.98139** | 1.00893 | 0.99787 |
| Four additional test tasks | **2.53712** | 3.10013 | 3.17980 |
| Median over all ten test tasks | **0.98452** | 1.00090 | 0.98822 |
| Two simulated training targets | 0.000309 | 0.000090 | 0.000153 |

The four-task average is dominated by the clip-in-container task. Its error rose from 7.15 to 9.39 and 9.57. The scaled average of the original training weights scored 0.98060 on the six tasks and 2.10692 on the four. This is one run per setup with the same seed. The test descriptions have been evaluated in earlier experiments.

**Why repetition matters.** The larger run has 20 different purple-cube weight files for a single identical description. With fixed noise, the model produces one answer. Even the best answer for those 20 targets would average at least 0.4083 error, and the model scored 0.4791. This bound comes from allowing each layer to output the unrestricted weighted average of its target matrices, weighting by inverse squared target size. It explains some training error. It does not prove why performance changed on unseen tasks.

## SO-101 simulation

Both models used the same saved movement data and the same settings as the [original demo](../DEMO.md). The local update through SmolVLA reduced the first training reach's mean squared angle error to 0.000380 and 0.000372 rad² respectively. No new robot demonstrations were collected.

| Simulation | Original | Added 17 | Added 45 |
|---|---:|---:|---:|
| Centered hold | 3.10 s | 3.03 s | 3.10 s |
| Centered placement, time settled in tray | 0.93 s | 0.90 s | 1.00 s |
| Shifted starts, hold | 18/20 | 18/20 | 17/20 |
| Shifted starts, place | 16/20 | 15/20 | 12/20 |

These are the same 20 starts per skill as before. Both skills were trained. These results tell us about the simulated cube task only.

All 80 shifted trials reproduced the recorded outcomes on replay. No joint targets required clipping. The [independent audit](../.runs/expand/eval/expanded-audit.json) also reproduced all 34 generated weight files exactly.

## Use the new models

From this checkout, run the following with a fresh output directory. Set `plus17` in place of `plus45` to try the smaller training set. Omitting the checkpoint variable keeps the original demo.

```sh
HF_HUB_OFFLINE=1 GENERATOR_CHECKPOINT=.runs/expand/plus45/generator.pt \
  bash examples/hackathon.sh 'In simulation, carry the red block to the tray on the right and let go.' .runs/new-place
```

To generate new weights directly from a description, use

```sh
HF_HUB_OFFLINE=1 .venv/bin/python -m weight_space_decoder.demo generate \
  .runs/expand/plus17/generator.pt --direct \
  --description 'A policy for picking up bread and placing it on a plate with an SO-101 using two camera views.' \
  --output .runs/new-bread.safetensors
```

## Repeat the experiment

The [preparation script](../examples/prepare-expanded.py) uses the earlier local data, the [converted public adapters](more-loras.md) and the cleaned labels. These commands use the installed environments and keep the existing checkpoints. Choose a new output folder for each run.

```sh
export PYTHONPATH=. HF_HUB_OFFLINE=1
.venv/bin/python examples/prepare-expanded.py
for n in 17 45; do
  data=.runs/expand/plus$n
  out=.runs/replica-$n
  .venv/bin/python -m weight_space_decoder.demo train "$data" .runs/skills/varied "$out/direct" --cache "$data/train-text.pt"
  PYTHONPATH=.:.runs/policy-eval-mujoco .runs/policy-env/bin/python -m weight_space_decoder.reach "$out/direct/generator.pt" "$out/reach"
  .venv/bin/python -m weight_space_decoder.demo calibrate "$out/reach/generator.pt" "$data" "$out/generator.pt"
  .venv/bin/python .runs/expand/eval/eval.py "$out/generator.pt" "$out/metrics" --data "$data"
  bash .runs/expand/sim/check.sh "$out/metrics/sim" "$out/grid" --varied
done
```

[Comparison and repeated-label analysis](../.runs/expand/comparison.json) · [17-run scores](../.runs/expand/plus17/metrics/summary.json) · [45-run scores](../.runs/expand/plus45/metrics/summary.json) · [17-run simulations](../.runs/expand/plus17/grid/summary.json) · [45-run simulations](../.runs/expand/plus45/grid/summary.json)
