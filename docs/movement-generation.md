# Generate all SO-101 movement weights from a description

The local training run produced a generator at `.runs/weightgen/generator.pt`. Give it a sentence and it writes a standalone model for a simulated arm. The generator never sees a scene name, a direction flag, a joint hint or an example policy at inference. The simulator supplies observations to the resulting model after generation.

The [v0.3.0 Mac app](../app/info.md) uses this generator for every new prompt. Its installer fetches [the pinned checkpoint](https://huggingface.co/yuyanghu06/weight-space-decoder/tree/generated-movement-v2) and verifies the file hash. The app writes the weights before looking up a simulation layout. Both preview and download use that file. The older v0.2.0 desktop release packages one of three trained movements. Both versions have only been tested in simulation.

## Generate a policy

From the project root with the pinned EmbeddingGemma 2 encoder in the local cache, choose a fresh output file.

```sh
export HF_HUB_OFFLINE=1 PYTHONPATH=.:.runs/policy-eval-mujoco
.venv/bin/python -m weight_space_decoder.movement_generator \
  .runs/weightgen/generator.pt \
  'A model that can pick up orange cubes on a plain table and put them in a red bowl on the right.' \
  .runs/weightgen/my-orange-cube.safetensors
```

The generator has 946,568 trainable parameters, excluding the frozen text encoder. It maps 768 text features through a continuous 32-number representation to 25,576 values across 21 tensors. This includes all five pickup layers, the pickup movement basis, input and output scales, the 88-command follow-through and the second camera correction. The two learned output projections always run together. The checkpoint contains no task catalog or stored specialist weights.

## Run the example

The following test uses the saved file above and the scene that corresponds to the description. Choosing a scene here sets up physics only. This run needs the local arm meshes and MuJoCo. The policy needs neither the generator nor the text encoder to act.

```sh
.venv/bin/python - <<'PY'
import json
from pathlib import Path
from weight_space_decoder.generated_movement import load_policy
from weight_space_decoder.movement_trials import trial

rows = Path(".runs/synthetic/expanded/capabilities.jsonl").read_text().splitlines()
task = next(r for r in map(json.loads, rows) if r["id"] == "synth-orange-cube-red-bowl-right-plain")
weights = load_policy(".runs/weightgen/my-orange-cube.safetensors")
print(trial(task, 154000000, weights, frames=450))
PY
```

The policy reads six joint angles and a 256 × 256 RGB wrist image, then predicts 62 pickup commands followed by 88 commands to complete the task. Every request gets the same second observation after command 88. The generated correction layer reads the measured angles, planned turn and a smaller wrist image. Its adjustment is limited to 0.30 radians and introduced over 13 commands. The 450-step check holds the last command for another ten seconds. The saved schema includes joint order, units, camera format and control rate.

## Results on December 13, 2026

| Check | Generated models | Comparison |
| --- | ---: | ---: |
| 144 training skills, one new start each | 139/144 | 141/144 using each fitted specialist |
| 24 separate diagnostic skills, five starts each | 106/120 | 25/120 with mismatched descriptions |
| Six separate test skills, five starts each | 23/30 | 15/30 with mismatched descriptions |
| Six new phrasings of training tasks, one start each | 5/6 | 5/6 with the original descriptions |

The generator was selected before evaluating either held-out set. The two groups use different tasks. Each mismatched control rotates the prompts by half the list and keeps the physical starting conditions identical. A wrong request can still require a similar movement. These tests use the correct simulator layout for each trial. They do not measure the desktop scene search or novel robot skills beyond the tested tabletop families.

The six-task test completed five of five for the orange cube into the red bowl, the orange cube into the gray box, the banana onto the blue plate and the screwdriver onto the black mat. The green stick was held in three of five. The green block was lifted every time, but missed the white target five times. The count stayed at 23/30 after extending all 30 runs to 450 steps. No commands needed joint clipping on the independent tests.

The sandbox check blocked access to the specialist files, previous movement bundle, training examples and network. Each of six descriptions produced a distinct version of every tensor. All six saved files reproduced the original commands in isolation. Separate checks found 144 distinct versions of every tensor across the 144 training descriptions. Similar pickups can still have very similar weights.

[Trial results](https://github.com/yuyanghu06/weight-space-decoder/releases/download/v0.3.0/generator-trials.json) include seeds, pickups, task outcomes and the matched controls. Across the two held-out groups the generator grasped and lifted the object at least 3 cm in 147/150 starts and completed 129/150. The six-task 450-step check repeats the same 30 starts and is excluded from this total.

## How wording affects the desktop app

We used the 273 installed layouts twice, with identical starting conditions in each pair. First we tested the detailed scene descriptions. After observing poor placement we repeated the check using the first capability description for each layout. The short prompts include training examples. Each prompt was already in the scene index. This measures sensitivity to wording on known layouts. Free-form prompts can also retrieve the wrong scene.

| Prompt source | Holds | Placements | Total completed |
| --- | ---: | ---: | ---: |
| [Capability descriptions](https://github.com/yuyanghu06/weight-space-decoder/releases/download/v0.3.0/capability-sweep.json) | 39/42 | 186/218 | 225/260 (86.5%) |
| [Detailed scene descriptions](https://github.com/yuyanghu06/weight-space-decoder/releases/download/v0.3.0/catalog-sweep.json) | 37/42 | 56/218 | 93/260 (35.8%) |

For each case we passed the normalized cached text embedding to the generator, saved and reloaded the resulting model, then matched the scene using cosine similarity. The simulation ran at 30 Hz for 450 steps. Seeds were 110000000 plus the zero-based position in the catalog. Both runs retrieved all 273 intended scenes. Thirteen scenes lack success criteria. On the 260 scored layouts the arm lifted the object in 253 trials with the capability descriptions and 254 with detailed prose. Placement was much less reliable with detailed wording. Each group had one run with commands limited to the simulated joint range.

## Training and stopping

- Used 7,200 successful recordings, 50 per task. Each of two other groups contained 24 entire tasks. One group determined when to stop, and the other was reserved for diagnostic tests. Six additional test tasks came from the original simulation study.
- Trained the pickup network from scratch on the training set, keeping epoch 74 of 89. Starting each specialist from this shared fit kept the internal units aligned. Each task then updated all ten neural weight and bias tensors independently and fitted its own follow-through. A 40/10 split within the training tasks favored two specialization updates. A second run reproduced all 144 files byte for byte.
- Trained the generator against the complete weight files. Continued by comparing the actions produced by its predicted weights to the demonstrations and backpropagating the error through the predicted model. Both stages monitored all 1,200 tuning recordings and stopped after 45 epochs without a reduction of 0.00002 in twice the pickup error plus the follow-through error. The first stage kept epoch 27 of 72 and the second kept epoch 88 of 133.
- Added eight descriptions per training task, yielding 1,296 descriptions including the originals. Input noise scales of 0.20, 0.55 and 0.90 produced 37, 42 and 37 completions out of the same 48 tuning starts with camera correction. Selected 0.55. No prompt parsing is used at inference.
- Fit the second output projection on 864 simulated training starts. Random deviations during transport taught the alignment layer to recover from turn errors. Only the training labels used the simulator's reference movement. Four folds of complete training tasks selected the regularization.
- The final reinforcement stage tried opposite perturbations on 240 paired starts, covering all 144 fit tasks. Every failure earned a negative reward. The score also reflected contact, lift, closeness and time held or settled. This stage updated the learned prompt-to-code network with the output projections fixed. It stopped after ten rounds, including eight without a meaningful gain. Round four had the highest reward among equally successful checkpoints. Tuning success stayed at 20/24. Diagnostic success changed from 105 to 106 out of 120, and test success stayed at 23/30. The observed benefit was small.

## Reproduce from the original project data

Use a fresh run directory in a separate copy of this project with the original episode files, accepted manifest, expanded dataset, text cache and meshes. The scripts refuse to overwrite completed artifacts. The v0.3.0 installer supplies runtime files only. Full reproduction requires the accepted manifest and original demonstrations in addition to the app. All paths below are relative to the project root.

```sh
export HF_HUB_OFFLINE=1 PYTHONPATH=.:.runs/policy-eval-mujoco OMP_NUM_THREADS=2
D=.runs/weightgen
P=.venv/bin/python
"$P" -m weight_space_decoder.movement_data .runs/multilayer/results/accepted.jsonl .runs/synthetic/expanded/episodes "$D/data"
"$P" -m weight_space_decoder.movement_text
"$P" -m weight_space_decoder.movement_phrasing
"$P" -m weight_space_decoder.movement_specialists
"$P" -m weight_space_decoder.movement_trials "$D/data/fit.pt" "$D/teachers" "$D/specialists.jsonl" --seed 191300000
"$P" -m weight_space_decoder.movement_train --output "$D/supervised"
"$P" -m weight_space_decoder.movement_feedback_data
"$P" -m weight_space_decoder.movement_train --augment --noise .55 --output "$D/smooth"
"$P" -m weight_space_decoder.movement_feedback --checkpoint "$D/smooth/action.pt" --output "$D/smooth/late"
"$P" -m weight_space_decoder.movement_reward --dataroot "$D" --checkpoint "$D/smooth/late/feedback.pt" --output "$D/smooth/reward" --fit-size 24 --patience 8
cp "$D/smooth/reward/best.pt" "$D/generator.pt"
for split in diagnostic test; do
  "$P" -m weight_space_decoder.movement_benchmark --split "$split" --starts 5 --mismatched \
    --checkpoint before_reward="$D/smooth/late/feedback.pt" --checkpoint generated="$D/generator.pt" \
    --output "$D/$split.json"
done
```
