# Training until validation stopped improving

**Keep the [original hackathon demo](../DEMO.md) for the stage.** All six new runs stopped after three learning-rate cuts and a final stall. More training could still improve a different objective or dataset. These runs tell us when the two schedules stopped helping on the five validation examples.

[Learning curves](../.runs/converge/learning-curves.svg) · [Replay a placement](../.runs/converge/live/replay.mp4) · [150 sets of joint angles](../.runs/converge/live/targets.json) · [Checkpoints and evidence](../.runs/converge/continuations.zip)

## What changed

I started both rounds from the same three [earlier generators](expanded-training.md) on [Quadrillion](https://app.quadrillion.ai/), under `so101-study/validation-dec12`. The 33, 50 and 78 examples include two simulated skills each. They contain 33, 40 and 40 distinct descriptions. Every public task got one vote split among all its checkpoints. For instance, twenty copies of the purple-cube task collectively count as much as a task with a single example.

I continued the diffusion planner, the recurrent layer decoder and all 37 weight writers with fresh optimizer state. At each check, I corrected the writers to reproduce the two learned simulated outputs as closely as possible. No motion lookup was added to the generator. The hackathon runner still matches a typed request to a known skill before generating weights. Public evaluation passes the description directly.

- **Round 1** used the full text vectors. For each of five validation adapters, the other four determined how much to rescale the output of each layer. The average of these five errors selected the checkpoint.
- **Round 2** randomly hid 90% of the coordinates in each centered public training vector. This made exact descriptions harder to memorize. Simulation and evaluation always used full vectors. I selected by raw validation error before rescaling. I chose 90% after short 75% and 90% trials on the 50-example model. This round was exploratory. Changing both the masking and the selection rule means we cannot isolate the effect of masking.
- Both rounds checked every 25 updates, including the starting point. Four checks without a cumulative improvement greater than 0.0002 reduced both learning rates to 30% of their previous values. A fourth stall stopped training. I saved the lowest measured error even if it was a small improvement. All six ran to this rule, well before their 2,000-step limits. The final weights are separate on Quadrillion.

## Where learning stopped

These errors compare the generated change to each layer with the actual change made by its LoRA. Each squared error is divided by the target's squared size. A model that changes nothing scores 1. Lower is better. Training error gives each public task equal weight. We tracked the two simulation skills separately. Round 1 and round 2 selected with different validation measures.

| Round | Examples and checkpoint | Best step | Stop | Training at start → best → stop | Validation at start → best → stop |
|---|---|---:|---:|---|---|
| 1 | [33](../.runs/converge/fit-original/best.pt) | 0 | 400 | 0.6082 → 0.6082 → 0.4551 | 0.9766 → 0.9766 → 0.9772 |
| 1 | [50](../.runs/converge/fit-plus17/best.pt) | 50 | 450 | 0.7964 → 0.6906 → 0.5685 | 0.9814 → **0.9702** → 0.9758 |
| 1 | [78](../.runs/converge/fit-plus45/best.pt) | 475 | 750 | 0.8162 → 0.4772 → 0.4623 | 0.9798 → 0.9718 → 0.9721 |
| 2 | [33](../.runs/converge/mask-original/best.pt) | 25 | 425 | 0.6082 → 0.6412 → 0.9611 | 1.1048 → 1.1027 → 1.6250 |
| 2 | [50](../.runs/converge/mask-plus17/best.pt) | 25 | 425 | 0.7964 → 0.8061 → 0.8728 | 1.0431 → **1.0106** → 1.2833 |
| 2 | [78](../.runs/converge/mask-plus45/best.pt) | 25 | 425 | 0.8162 → 0.8400 → 0.8486 | 1.1110 → 1.0302 → 1.2543 |

The first round shows overfitting most clearly on the 50-example run. It kept fitting its training examples for another 400 steps while validation got worse. Its raw validation error at step 50 also rose from 1.0431 to 1.1435. The 78-example model rose from 1.1110 to 1.7112 without rescaling. The second round partly corrected this early on, then training and validation errors both rose.

## Predicting weights from descriptions outside training

The 50-example run won each round on validation. I recorded [round 1](../.runs/converge/selection.json) and [round 2](../.runs/converge/masked-selection.json) before scoring each round's ten test tasks. We have inspected these tasks before, so this is a repeated check. All saved models use the five validation examples to rescale new outputs for deployment.

| Model | Six original tests | Four more tests | Median over ten |
|---|---:|---:|---:|
| Original demo | 0.98139 | 2.53712 | **0.98452** |
| Earlier 50 | 1.00893 | 3.10013 | 1.00090 |
| Earlier 78 | 0.99787 | 3.17980 | 0.98822 |
| Round 1, 33 | 0.98139 | 2.53712 | 0.98452 |
| Round 1, 50 | 1.01395 | 3.18633 | 0.98719 |
| Round 1, 78 | 0.98548 | 3.29115 | 0.99007 |
| Round 2, 33 | **0.97987** | **2.04135** | 0.99000 |
| Round 2, 50 | 1.00231 | 2.48665 | 0.99829 |
| Round 2, 78 | 0.99996 | 2.63409 | 0.98873 |

The round 2 model with 33 examples has the lowest test averages. It was not the validation winner. Nearly the entire change in the four-task average came from one task, putting a clip into a container, where error fell from 7.15 to 5.18. A scaled average of the original training weights scored 0.98060 and 2.10692. We have little evidence that the model can reliably write a new skill.

## Did the predicted movements improve?

I loaded each generated adapter into the same frozen SmolVLA. For each of six public tasks I used 12 recorded camera observations, commands and starting joint positions. I compared the first ten predicted targets for all six joints against recorded movements. The five tasks with 50 recorded targets also allow a longer comparison. These are mean absolute errors in radians, with equal weight per task. The public recordings omit unit labels, so the [joint conversions](policy.md) rely on inferred units. The simulator uses radians directly.

| Model | First 10 steps, six tasks | All 50 steps, five tasks |
|---|---:|---:|
| Original demo | 0.12136 | 0.27166 |
| Earlier 50 | 0.12117 | 0.25092 |
| Earlier 78 | 0.11702 | 0.26717 |
| Round 1, 50 | 0.10875 | 0.25468 |
| Round 1, 78 | 0.11011 | 0.25501 |
| Round 2, 33 | 0.12140 | 0.27574 |
| Round 2, 50 | 0.10907 | 0.25499 |
| Round 2, 78 | 0.12003 | 0.27362 |
| Base SmolVLA | 0.15595 | 0.35408 |
| Original public policies | 0.04681 | 0.10336 |
| Repeat the current joint positions | 0.05064 | 0.10113 |

The round 1 model with 50 examples improved the ten-step error by 10.25% over its own starting model. Four tasks improved. The green-block task accounted for about 81% of the net gain. At 50 steps its average got slightly worse. The 78-example model improved on both comparisons in round 1. Repeating the current joint positions still beats every generator on both averages. Small movements in the recordings make that a strong comparison. No public-task completion rate can be inferred from these measurements.

[Movement checks](../.runs/converge/behavior/README.md) · [Per-task results](../.runs/converge/behavior/paired.csv) · [Longer comparison](../.runs/converge/behavior/full.json)

## SO-101 simulation

All six saved generators passed both centered cube tasks. I also ran each validation winner from the same 20 shifted starting positions per task used in earlier work. The cube and arm moved according to SmolVLA's predictions. All 92 traces replayed with the same scores. No angle was clipped. The two skills were part of training.

| Generator | Lift and hold | Place in tray |
|---|---:|---:|
| Original hackathon demo | 18/20 | **16/20** |
| Earlier 50 | 18/20 | 15/20 |
| [Round 1, 50](../.runs/converge/fit-plus17/check/summary.json) | 16/20 | 9/20 |
| [Round 2, 50](../.runs/converge/mask-plus17/check/summary.json) | 18/20 | 14/20 |

Even tiny differences in the simulated skills' weights coincided with different results when the cube was moved. I haven't isolated which differences caused those failures. For the typed placement request the round 1 winner generated 150 sets of six absolute radian targets. They matched the centered evaluation exactly. The cube lifted 4.88 cm and settled in the tray for 0.97 seconds. No physical robot was used.

## Reproduce from this checkout

The archive contains the six best generators, both hosted training packages, manifests, curves, verification code, scores and simulation traces. It relies on the existing local model caches, previous generators and training data for reruns. The original generators and demo scripts remain unchanged. Run from the project root and use a fresh output directory.

```sh
export HF_HUB_OFFLINE=1
d=.runs/converge
p=.runs/expand/plus17
.venv/bin/python -m weight_space_decoder.continue_training "$p/reach/generator.pt" "$p" .runs/skills/varied "$d/val.pt" .runs/repeat-50
.venv/bin/python -m weight_space_decoder.continue_training "$p/reach/generator.pt" "$p" .runs/skills/varied "$d/val.pt" .runs/repeat-masked-50 --dropout 0.90 --select val_raw
GENERATOR_CHECKPOINT="$d/fit-plus17/best.pt" bash examples/hackathon.sh 'In simulation, carry the red block to the tray on the right and let go.' .runs/repeat-placement
```

For the 78-example run use `.runs/expand/plus45`. For the 33-example run use `.runs/demo-dev/tuned/generator.pt` with `.runs/quad-so101/varied-data`. The original weight files had no saved optimizer state. I repeated each continuation with the same seed of 17. Local CPU results may differ slightly from the hosted CPU. The [audit](../.runs/converge/audit.json) covers 121 validation checks including step zero. The [trainer](../weight_space_decoder/continue_training.py) and [tests](../tests/test_continue_training.py) show the exact comparisons and stopping logic.

The most useful next experiment is to train against recorded movement errors across more public tasks, then judge success on untouched tasks and starts. The ten-step improvement and the loss of tray placements show why matching the weights more closely is insufficient.
