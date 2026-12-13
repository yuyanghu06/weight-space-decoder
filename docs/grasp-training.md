# Measuring where a grasp fails

When an arm reaches the cube but closes too late, its average joint error can still look small. These experiments check contact, lift and task completion in MuJoCo. The generator comparisons use the same frozen SmolVLA base and 150 actions per trial as the [full-policy study](full-policy-training.md). All tests run in simulation.

The [v0.2.0 Mac app](../app/info.md) uses the [learned pickup and placement](#learning-the-entire-pickup-and-placement) with a color filter and a second wrist view for placements. The app selects the direction from the prompt or the matched layout. It runs 300 additional steps at the final target to check for drops.

The [public experiment data](https://huggingface.co/datasets/yuyanghu06/weight-space-decoder/tree/grasp-study) includes the expanded scene descriptions, pilot weights and paired trial records. Pilot weights include unsuccessful attempts. Only specialists that pass the simulation screen supply targets for weight matching.

The [final test](#testing-on-six-separate-settings) gave the reinforced generator eight successes in 90 attempts across six tasks. Every success came from holding a green stick.

## Matched trials on familiar tasks

The [original billion-parameter model](full-policy-training.md) was trained on 192 specialists. We selected four training settings per family by a hash of their IDs. Each of 24 settings had three fresh starts. All six runs for a start used the same initial joint angles, object and destination. The ordinary 50-action interval gave these results.

| Weights used by the simulator | Both jaws touched | Lifted 3 cm | Finished |
| --- | ---: | ---: | ---: |
| Original specialist | 71/72 | 69/72 | 51/72 |
| Specialist reconstructed from 32 scores per matrix | 68/72 | 62/72 | 35/72 |
| Generated from the description | 68/72 | 54/72 | 29/72 |

Reconstruction lost 22 previously successful attempts and gained six. Replacing the reconstructed scores with predicted ones lost 14 and gained eight. The two decreases are separate measurements of where performance changed. These starts test familiar skills.

Simply switching those same three policies to a new prediction every ten actions gave zero completions in each set of 72. We also trained six specialists at each interval using 32 ordinary and 18 corrective demonstrations per setting. After two epochs the 50-action versions completed 25 of 30 fresh trials. Four of six met the four-of-five requirement. The 10-action versions completed none. Each 10-action policy made 132 optimizer updates versus 28 for the 50-action policies, so this comparison matches recordings and epochs but has different amounts of computation.

We repeated the reconstruction step using more scores for each matrix. This uses the trained specialist weights directly. It tests compression alone.

| Scores per matrix | Both jaws touched | Lifted 3 cm | Finished | Gained over 32 | Lost from 32 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 32 | 68/72 | 62/72 | 35/72 | — | — |
| 64 | 66/72 | 62/72 | 36/72 | 14 | 13 |
| 96 | 70/72 | 70/72 | 43/72 | 15 | 7 |

Each gain or loss compares the exact same scene and start. To repeat the last row after running the comparison below, run `python -m weight_space_decoder.grasp_basis "$A" "$E" "$D/compare" "$D/basis96" --width 96 --profile "$P" --device cuda`. For a 96-score generator, use a fresh output directory and replace `--decoder-width 64` in the supervised command below with `--basis-width 96`. The decoder then uses 96 values as well.

## Separate three sources of error

Start with a skill the robot has already learned. Run three sets of weights from the same object positions, starting joints and noise samples.

1. Run the original specialist trained for that setting.
2. Express its weights using the directions available to the generator and run the result. A drop here shows how much this compression can cost.
3. Let the generator choose those directions from the description alone. This measures the additional cost or benefit of predicting the weights.

These settings belong to the training set. Fresh starts here test repeatability on familiar tasks. Reserve the six validation tasks for model selection and the six test tasks for the final comparison.

Use the pinned policy environment, inputs and selected specialists from [the training sequence](full-policy-training.md#reproduce-the-training-sequence). Keep each manifest with the adapter files it references. The paths below assume the same directory structure as that example.

```bash
E=.runs/synthetic/expanded
R=.runs/full-policy
A="$R/retries/round-2/accepted.jsonl"
P=.runs/skills/varied/profile.json
D=.runs/grasp
mkdir -p "$D"
python -m weight_space_decoder.grasp_compare "$A" "$E" "$R/generator/supervised.pt" "$D/compare" \
  --profile "$P" --device cuda --per-family 4 --starts 3 --actions-per-observation 50 10
```

Each prediction contains 50 actions. With a 10-action interval the simulator normally executes only the first ten and then requests another prediction using a fresh wrist image and measured joints. A specialist trained to produce 50 actions may repeat the approach instead of finishing the grasp. The optional `grasp_blend` comparison can keep the original jaw plan and blend in new arm movements. Full retention reproduces the original plan. Zero retention with a fresh jaw prediction replaces it.

## Compare 10 and 50 actions on six familiar settings

The pilot used one training setting from each family. Record these six settings separately. The larger collection below only covers approved specialists, so it leaves out one of the six. Run the examples in the same Bash session with the paths defined above. Use fresh output and scratch directories.

```bash
set -eu
python - "$E/tasks.jsonl" "$A" "$D" <<'PY'
import json
import sys
from pathlib import Path
from weight_space_decoder.multilayer_study import read_rows, select_tasks

tasks, accepted, out = map(Path, sys.argv[1:])
pilot = [task for _, task in select_tasks(read_rows(tasks))[:6]]
admitted = {row["id"] for row in read_rows(accepted)}
shared = [task["id"] for task in pilot if task["id"] in admitted]
assert len(shared) == 5, "The reported comparison used five approved pilot settings"
(out / "pilot.jsonl").write_text("".join(json.dumps(task) + "\n" for task in pilot))
(out / "pilot-ids.txt").write_text(" ".join(shared) + "\n")
PY
read -r -a pilot_ids < "$D/pilot-ids.txt"

python -m weight_space_decoder.synthetic_collect "$D/pilot.jsonl" "$D/normal" \
  --scratch "$D/record-normal" --workers 6 --episodes 32 --recovery-stride 10
python -m weight_space_decoder.synthetic_collect "$D/pilot.jsonl" "$D/recovery" \
  --scratch "$D/record-recovery" --workers 6 --episodes 18 --recovery-stride 10 --recovery

for interval in 10 50; do
  python -m weight_space_decoder.grasp_fit --source-root "$E" --initial-manifest "$A" \
    --normal-root "$D/normal" --recovery-root "$D/recovery" --output "$D/pilot$interval" \
    --profile "$P" --device cuda --limit 6 --epochs 2 --batch-size 10 --focus 2 \
    --actions-per-observation "$interval"
done
```

`--recovery-stride 10` saves a wrist image every ten actions in both collections. Only the second collection scripts a missed approach and a correction. Both fits use the same recordings and the same five fresh starts per task. For the one setting without an approved specialist, both start from the original fit. Compare `pilot10/summary.json` with `pilot50/summary.json`. The blend and score tests below use only the five IDs shared with the approved list.

## Record a normal grasp and a recovery

The training set contains six families. Each of 240 training settings gets ten physical variants. The changes include where the object starts, its size and orientation, table colors and the destination. Each description states what a model can do. The original robot command stays separate. Only the variants of approved specialists supply action targets to this generator.

```bash
python -m weight_space_decoder.grasp_diversity "$E/tasks.jsonl" "$D/pool"
python -m weight_space_decoder.grasp_variants "$D/pool/tasks.jsonl" "$E/tasks.jsonl" "$A" \
  "$D/examples" --workers 8
```

Each pair includes a successful ordinary demonstration and one in which the gripper approaches off center and then corrects its position. Training excludes the first 50 actions of the recovery because copying them would teach the mistake. The camera and joint state always come from immediately before the movement. Each saved example records the start seed. The number of simulated layouts is separate from the number of trained specialists.

For another round of the six-setting pilot, repeat `grasp_fit` with the pilot recordings and the same interval, set `--continue-from` to the previous output, pass a new output folder and add `--weak-only`. Five fresh starts screen each round. A score of at least four is required to enter the training pairs. The `grasp_scale train` command collects and trains one new layout at a time. It saves the repeated input matrices once and stores the changes separately. Use `--retry-epochs` for a second round and `--keep-pending` to retain the latest weak weights separately. The restore command verifies the original bytes. Pass `--pending` when restoring unfinished models into a separate folder.

## Learn from the movement as well as the weights

The new generator starts with random weights. It learns to encode weight changes, plans with hints initially, then switches to plain skill descriptions. The wider decoder can write all 32 scores for each matrix without passing them through the previous 21-number layer code.

```bash
G="$D/generator"
python -m weight_space_decoder.multilayer_convergence supervised "$A" "$E" "$G" \
  --profile "$P" --device cuda --scratch "$D/scratch" --decoder-width 64
for interval in 50 10; do
  python -m weight_space_decoder.grasp_generator "$A" "$E" "$G/supervised.pt" "$G/imitate$interval.pt" \
    --profile "$P" --device cuda --scratch "$D/scratch" --actions-per-observation "$interval" \
    --normal-root "$D/examples/normal" --recovery-root "$D/examples/recovery" \
    --view-count 2 --grasp-views --noise-draws 2 --behavior-weight 40 --check-every 48 --patience 3
done
```

Each update compares the generated weight changes with a specialist. It also loads a demonstration and predicts the next joint movements with those generated changes applied to SmolVLA. The error in those movements flows back through the frozen policy to train the generator. One view always contains jaw closure. Training averages two predictions for each view. Simulation averages eight. The report records how strongly each error affects the update and whether the two errors push the prediction in the same direction.

The starting checkpoint competes with the later ones. In the example, every 48 updates, the generator runs 18 validation trials. More completions win. For ties, a reward gain of at least 0.01 counts as improvement. Three consecutive checks without improvement stop the run. A selected step of zero means the original weights won. Keep the matching `space` directory with each checkpoint.

For an update with one task from each family, use `--tasks-per-update 6`. Each of the six contributes one sixth of its gradient before clipping and taking one optimizer step. The number in `--check-every` still counts individual examples, so use a multiple of six. During specialist training, `grasp_scale train --prefetch` can collect the next layout while the current model trains.

The optional `grasp_probe` command takes the text generator out of the update and fits only the scores per matrix for one training task at a time. This checks whether the saved directions can express a better grasp. Its results cannot establish whether the generator understands a new description.

## Reward the outcome and test the selected weights

Use only validation results to choose the parent and how often to check the camera. Match the settings in the selected run's JSON report. The example uses the 50-action run above. By default, validation, reinforcement and evaluation request a new plan every 50 actions. For the plain 10-action run, change the filename to `imitate10.pt` and the interval to 10.

For a run that blended plans, reuse the exact validation options in both later commands. For example, `rollout=(--actions-per-observation 10 --plan-retention .9 --retain-gripper)` keeps 90% of each arm target and all of the original jaw movement. Add `--aligned-refresh` only if validation used it. Without those flags the ten-action run takes the first ten predictions each time and replaces the jaw plan too. The same options apply to `grasp_generator` validation and to both stages of `multilayer_convergence`.

```bash
parent="$G/imitate50.pt"
rollout=(--actions-per-observation 50)
F="$D/final"
mkdir "$F"
cp "$parent" "$F/supervised.pt"
ln -s "$(cd "$G/space" && pwd)" "$F/space"
python -m weight_space_decoder.multilayer_convergence reinforced "$A" "$E" "$F" \
  --profile "$P" --device cuda --scratch "$D/scratch" --grasp-focus "${rollout[@]}"
for name in supervised rl; do
  for split in val test; do
    python -m weight_space_decoder.multilayer_generator export "$F/$name.pt" \
      "$E/capabilities.jsonl" "$E/capabilities.pt" "$F/exports/$name" --device cuda --split "$split"
  done
done
python -m weight_space_decoder.multilayer_evaluate "$E/tasks.jsonl" "$F/exports" "$F/eval" \
  --candidate supervised --reinforced "$F/rl.pt" --profile "$P" --device cuda \
  "${rollout[@]}" --test-seed-base 90000000 --v3-actions-per-observation 50 \
  --original-v3 "$E/continued/comparison/original_v3" --original-v3-result "$E/continued/result.json"
```

The reinforced history records the parent at step zero. Only later checks can win the reinforced checkpoint. With `--grasp-focus`, bringing open jaws closer, closing near the object, touching it with both jaws and lifting it reduce the penalty for a failed attempt. Only completing the task earns positive reward.

The parent, reinforced model, mean weights and unrelated descriptions use the selected camera settings. The original v3 control always uses 50 actions in this comparison. The test uses the earlier six settings with new starts shared across all methods.

## What happened when the wrist camera updated sooner

At action 20 an arm can already be approaching a cube. Taking actions 0–9 of a new plan can send it back to the start of the approach. We tested keeping the original timing for opening and closing the gripper. We also kept part of the original arm movement and used the fresh camera prediction for the rest. For example, at 90% retention a joint receives 90% of its original target and 10% of the new one.

We tested five previously admitted specialists on five fresh starts each. The same starts and noise were used within each row.

| Specialist weights | Replace arm plan | Mix old and fresh arm targets | Keep old arm plan |
| --- | ---: | ---: | ---: |
| Original | 0/25 | 24/25 at 90% retention | 22/25 |
| Trained for ten-action updates | 0/25 | 19/25 at 75% retention | 9/25 |

These are small experiments on familiar skills. Neither row measures generation from a new prompt. Use the original approved weights for the first row and the first ten-action pilot fit for the second.

`grasp_blend` defaults to retention fractions of 0, 0.75 and 1 and applies them to all joints. Both commands below use `--retain-gripper` to keep the original jaw movement, including at zero arm retention. The optional `--aligned-refresh` uses positions 20–29 from the fresh prediction at action 20. The table uses the ordinary first ten predictions.

```bash
python -m weight_space_decoder.grasp_blend "$E/tasks.jsonl" "$A" "$D/blend-original" \
  --task "${pilot_ids[@]}" --profile "$P" --device cuda --starts 5 --retain-gripper --retention 0 .9 1
python -m weight_space_decoder.grasp_blend "$E/tasks.jsonl" "$D/pilot10" "$D/blend10" \
  --task "${pilot_ids[@]}" --profile "$P" --device cuda --starts 5 --retain-gripper --retention 0 .75 1
```

## What the generator can represent

For five familiar tasks we froze the original billion-parameter generator and adjusted its 32 output scores per matrix separately for each task. We fitted them to the recorded arm actions for 32 updates per task. On three new starts each, the unchanged predictions finished 0/15 trials. The adjusted scores finished 11/15 and lifted the object in all 15. This experiment used task demonstrations after generation. It shows that the 32-score representation can express more successful behavior than the generator produced on these five tasks.

```bash
python -m weight_space_decoder.grasp_probe "$A" "$E" "$R/generator/supervised.pt" "$D/probe50" \
  --task "${pilot_ids[@]}" --profile "$P" --device cuda --normal-root "$D/normal" \
  --actions-per-observation 50 --starts 3 --steps 32 --view-count 2 --noise-draws 2 --lr .05
```

The fresh wider generator has 1,014,589,440 trainable parameters. The encoder stopped after 580 updates and the planner after 1,800, including 100 with hints. The best weight-matching checkpoint completed 1/18 validation trials at update 125. Training stopped at 200. With the 50-action interval, the next stage backpropagated errors in demonstrated actions through the frozen robot model. Its first three checks at 48, 96, and 144 examples scored 1, 0 and 0 successes. The original checkpoint won the tie on reward. The action gradient at the output scores was on average 246–366 times the size of the weight gradient over these intervals. That imbalance motivates testing a smaller multiplier and averaging updates across tasks.

With the same five tasks and a fresh prediction every ten actions, task-specific fitting lowered average error in the recorded joint movements on every task. Neither version ever made contact with both jaws in the 15 trials. Lower joint error alone did not establish that the grasp worked.

## Testing the movement objective

The [32-score generator](https://huggingface.co/yuyanghu06/weight-space-decoder/tree/grasp-32-supervised) is available with its matching reconstruction files. We compared four ways of updating it on the 1,920 training layouts with approved anchors. Each layout has one ordinary and one recovery recording. The experiments sampled from those recordings. They did not train 1,920 new models.

| Training run | Examples processed | Selected example | Validation completions | Lifts at selection |
| --- | ---: | ---: | ---: | ---: |
| Full 50-action prediction, including recovery | 144 | 0 | 1/18 | 4/18 |
| New prediction every 10 actions | 144 | 0 | 0/18 | 0/18 |
| Arm corrections every 10 actions with original grip timing | 336 | 192 | 1/18 | 6/18 |
| Average six ordinary examples per update | 576 | 0 | 1/18 | 4/18 |

Example zero means the unchanged starting model with the indicated camera timing. The mixed arm run used `--actions-per-observation 10 --plan-retention .9 --retain-gripper --anchor-weight 1`. It learned from both the original plan and the refreshed predictions. At the selected update the arm moved a screwdriver into a box once. Neither of the other two starts for that task succeeded.

For the last row, omit `--recovery-root`, use `--behavior-weight .24 --tasks-per-update 6 --check-every 192` and keep the 50-action interval. This produced 96 optimizer updates in total. The mean ratio between action and weight gradient magnitudes fell to 1.06–1.23 across the three intervals. This fixed the numerical imbalance without improving completions.

## Starting additional specialists

For a new layout, `grasp_scale train` can start with the full adapter for the original setting. Provide the original training folder and accepted manifest with their matching receipts. Each accepted anchor must have the same skill, command and working side. A layout without a passing specialist starts from its original fit. Each round uses five starts and the same four-of-five requirement.

```bash
python -m weight_space_decoder.grasp_scale train --pool "$D/pool" --source-root "$E" \
  --initial-manifest "$A" --profile "$P" --output "$D/extra" --scratch "$D/scratch" \
  --offset 24 --limit 24 --normal 32 --recovery 18 --epochs 2 --batch-size 10 \
  --actions-per-observation 50 --retry-epochs 3 --retry-lr 0.000003 --keep-pending \
  --prefetch --device cuda
```

## Why we stopped the wider generator early

The [96-score generator](https://huggingface.co/yuyanghu06/weight-space-decoder/tree/grasp-96-supervised) started from random weights. It has 1,018,061,920 parameters and uses the same 192 qualified specialists. Pretraining stopped after 580 encoder updates and 1,950 planner updates. The first 100 planner updates included hints. The remaining prompts described capabilities alone.

| Weight training epochs | Weight error | Completed on validation | Lifted 3 cm |
| ---: | ---: | ---: | ---: |
| 25 | 0.2371 | 3/18 | 7/18 |
| 50 | 0.2357 | 0/18 | 7/18 |
| 75 | 0.2346 | 2/18 | 7/18 |
| 100 | 0.2336 | 2/18 | 8/18 |

The lowest weight error would have selected epoch 100. Epoch 25 finished one more task and won the simulation comparison. Three successes came from two settings, one bread placement and two toy holds. All checks reuse the same six validation settings and three starts per setting.

The [movement-trained checkpoint](https://huggingface.co/yuyanghu06/weight-space-decoder/tree/grasp-96-imitation) started at epoch 25. We used the six-example averaging setup above. At 384 examples (64 optimizer updates), it lifted eight objects and finished the same three trials. Its mean reward improved from −0.5158 to −0.5037. Three more checks through 960 examples did not beat that result. These generator checkpoints stayed experimental.

## Learning from corrections on training settings

The unchanged 96-score generator finished **44/72 trials on training settings**. We took four settings per family, adjusted the scores separately for each prompt using ten ordinary demonstrations and ten updates, then compared both versions on three identical starts per setting. Both learning rates used the same 240 recordings and the same 50-action interval.

| Scores used | Both jaws touched | Lifted 3 cm | Finished | Gained over unchanged | Lost from unchanged |
| --- | ---: | ---: | ---: | ---: | ---: |
| Unchanged | 68/72 | 65/72 | 44/72 | — | — |
| Adjusted at 0.05 | 38/72 | 31/72 | 21/72 | 8 | 31 |
| Adjusted at 0.005 | 70/72 | 67/72 | 45/72 | 8 | 7 |

The smaller adjustment gained one completion overall. Only one prompt and its three starts overlapped the earlier five-task 32-score probe. The recordings and update counts also differed, so the two probes cannot isolate the effect of using more scores.

We then trained only the part of the generator that turns a plan into scores. A prompt supplied corrected scores only if movement error fell and completions held steady or rose. The other selected prompts kept their original scores. A smaller penalty discouraged changes on the remaining 168 training prompts.

| Score learning rate | Corrected prompts | Generator learning rate | Validation at step 0 | Step 25 | Step 50 | Step 75 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.05 | 8/24 | 0.001 | 3/18 | 1/18 | 2/18 | 0/18 |
| 0.005 | 20/24 | 0.0001 | 3/18 | 2/18 | 3/18 | 2/18 |

**Neither correction run beat the unchanged generator.** At step 50 the second run tied on completions and gained only 0.00086 in mean reward, below the required 0.01. The separate [mixed arm run](#testing-the-movement-objective) with the 96-score generator finished 2, 2, 2 and 1 of 18 validation trials at steps 0, 48, 96 and 144. It also kept step zero. Test tasks stayed separate.

To repeat both correction runs, use the 96-score `supervised.pt` from epoch 25 and its matching `space` directory in `$D/generator96`. Reuse the 24 IDs from the comparison above and the ordinary variant recordings. Each fit must use the exact checkpoint that produced its probe.

```bash
G96="$D/generator96"
read -r -a probe_ids < <(python -c 'import json, sys; print(*json.load(sys.stdin)["selected_ids"])' < "$D/compare/summary.json")
for rates in '.05 .001' '.005 .0001'; do
  read -r rate fit_rate <<< "$rates"
  python -m weight_space_decoder.grasp_probe "$A" "$E" "$G96/supervised.pt" "$D/probe96-$rate" \
    --task "${probe_ids[@]}" --profile "$P" --device cuda --normal-root "$D/examples/normal" \
    --actions-per-observation 50 --starts 3 --steps 10 --view-count 2 --noise-draws 2 \
    --lr "$rate" --focus 2 --seed 17
  python -m weight_space_decoder.grasp_distill "$A" "$E" "$G96/supervised.pt" \
    "$D/probe96-$rate" "$G96/distilled-$rate.pt" --profile "$P" --scratch "$D/scratch" \
    --device cuda --batch-size 24 --regularizer .1 --lr "$fit_rate" --check-every 25 --patience 3
done
```

## Measuring what the wrist image adds

In “put yellow cubes in a green bowl on the left,” the word “left” describes the bowl. The cube can start on either side of the arm. We checked all 192 training prompts by leaving each one out and finding its closest remaining text vector by cosine similarity. Using that neighbor’s nominal pickup position predicted the correct side 99 times. The median sideways error was 21.0 mm, compared with 19.0 mm for always aiming at the center. We used the original 211.2 mm pickup radius and the sine of each start angle, before adding random variation. This only measures what a text neighbor can tell us about the scene.

The paired experiment gives the model two examples of the same command with different wrist images and initial joints. For the second example it chooses the normal recording whose base angle at frame 32 differs most from the first. It uses the same random draws for both views. In addition to matching the individual actions, the generator learns how much the first five joints should change **between** the examples during approach and closure, at frames 18–43. Only the training demonstrations supply these targets. Generation still takes a capability description.

To compare these two experiments, put the movement-trained checkpoint and its matching `space` directory in `$G96` and name the checkpoint `teach96.pt`. Both experiments average eight predictions for the first camera image. Each optimizer step averages six tasks. A task in the paired experiment uses two demonstrations.

```bash
for run in grip8 paired8; do
  option=()
  if [[ "$run" == paired8 ]]; then option=(--paired-reach-weight 1); fi
  python -m weight_space_decoder.grasp_generator "$A" "$E" "$G96/teach96.pt" "$G96/$run.pt" \
    --profile "$P" --device cuda --scratch "$D/scratch" --normal-root "$D/examples/normal" \
    --actions-per-observation 50 --view-count 1 --grasp-views --noise-draws 8 \
    --tasks-per-update 6 --behavior-weight .24 --lr .00003 --check-every 48 --patience 3 "${option[@]}"
done
```

## Comparing simulation rewards

Four runs started from the same [movement-trained model](https://huggingface.co/yuyanghu06/weight-space-decoder/tree/grasp-96-imitation). At each round, the generator proposed two opposite changes to a plan. Each proposal generated a set of weights and ran on the same two starts as its counterpart. Every success earned +1. Every failure earned a negative score. The two trials for a proposal were averaged, and a tie skipped the update.

| Random change | Learning rate | Rounds | Updates | Rewarded wins | Penalized misses | Selected round | Validation success |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.5 | 0.001 | 72 | 72 | 35 | 253 | 36 | 5/18 |
| 0.05 | 0.001 | 60 | 44 | 141 | 99 | 24 | 4/18 |
| 0.15 | 0.001 | 72 | 62 | 131 | 157 | 36 | 4/18 |
| 0.5 | 0.0003 | 72 | 70 | 48 | 240 | 36 | 3/18 |

Smaller changes preserved more skills during exploration. On the repeated validation starts, a random change of 0.5 and a learning rate of 0.001 kept all three prior successes and added one bread placement and one screwdriver placement. All four runs stopped after three checks without improvement. To repeat each run, use the reinforcement command above with `--grasp-focus --actions-per-observation 50`. Set `--exploration-scale` and `--reinforcement-lr` to the first two columns. Use a fresh output folder with the movement checkpoint named `supervised.pt` and its matching `space` directory each time.

## Checking new starting positions

The same 18 starts kept deciding which weights to save. To check how well that choice carried over, we placed the objects at ten new positions per validation setting. Every model saw the same starts. Each trial allowed 150 actions.

| Checkpoint | Both jaws touched | Lifted 3 cm | Finished |
| --- | ---: | ---: | ---: |
| Weight matching | 27 | 21 | 8/60 |
| Movement training | 26 | 22 | 10/60 |
| [Extra training on the first wrist image](https://huggingface.co/yuyanghu06/weight-space-decoder/tree/grasp-96-grip) | 26 | 21 | 9/60 |
| Rewards, 0.05 exploration | 27 | 22 | 7/60 |
| Rewards, 0.15 exploration | 29 | 21 | 9/60 |
| Rewards, 0.5 exploration | 27 | 21 | 12/60 |

The 0.5 version gained four successes and lost two compared with the movement model. It placed bread seven times, placed the screwdriver three times and held the toy twice. Over 30 cube and block attempts, both jaws touched the object together only once. None of these attempts produced a lift.

We then compared the two learning rates at 0.5 exploration on another 60 starts. We chose the one with more completions. A tie required at least 0.01 higher mean reward to replace the first choice. To repeat the comparison, put all checkpoints next to their matching `space` folder and supply the original training sources.

```bash
python -m weight_space_decoder.grasp_confirm "$E" "$D/ratecheck" \
  --checkpoint "$G96/teach96.pt" "$G96/rl96.pt" "$G96/rlrate.pt" \
  --profile "$P" --scratch "$D/scratch" --device cuda --seed-base 86000000
```

Both rates and the movement model finished 10/60 on this second set. Mean rewards were −0.5290 at 0.001, −0.5320 at 0.0003 and −0.5179 for the movement model. The smaller learning rate gave no reason to switch. We froze [the model at round 36](https://huggingface.co/yuyanghu06/weight-space-decoder/tree/grasp-96-rl) and the movement model before opening the test results.

## Testing on six separate settings

**The new model completed 8 of 90 attempts. All eight successes were lifting and holding the green stick.** It failed all 75 placement attempts. The v0.1.0 desktop release kept v3.

These are the same six test settings used in the [previous study](full-policy-training.md). Each run gave every method five fresh starts per setting. We chose the three groups of starts before testing and used identical model files across all three. The table shows 90 distinct starts per method, across six descriptions.

| Method | First 30 | Next 30 | Last 30 | Both jaws touched | Lifted 3 cm | Finished |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Movement training | 1 | 2 | 3 | 30 | 12 | 6/90 |
| After simulation rewards | 2 | 3 | 3 | 32 | 15 | 8/90 |
| Movement model with an unrelated description | 2 | 1 | 1 | 30 | 13 | 4/90 |
| Mean weights | 0 | 0 | 0 | 55 | 24 | 0/90 |
| Original v3 | 0 | 0 | 0 | 0 | 0 | 0/90 |

Reward training kept all six prior successes and added two on the same task. The wrong-description comparison uses the movement model. These results give little evidence of reliable control by text across tasks.

### Why the arm misses

We replayed the recorded actions for the reinforced model locally and matched all 90 contact, lift and completion outcomes. The script used to record demonstrations completed 88/90 from the same starts, including all 75 placements. That script knows the exact object and destination coordinates. Its score only checks that the scenes and time limit allow success.

The reinforced arm never touched the object with both jaws on 58 starts. On another 17 it made contact without a 3 cm lift. On seven more it lifted the object but failed the final goal. At the first closing command the median absolute miss was 13.5 mm sideways and 2.8 mm forward. In the orange cube to gray box task it closed on the wrong side of the arm's centerline on all 15 starts, missing sideways by a median 30.8 mm. For the banana, the median closing position was 34.7 mm too high.

These distances use the measured joints immediately before the first jaw command below 0.40 radians after an open command. We reconstruct the gripper point from the loaded arm geometry and subtract the object's position with a 1 mm vertical offset. A miss at this instant helps locate the problem. Final success always comes from the full simulation.

### Repeating the comparison

The [test reports and traces](https://huggingface.co/datasets/yuyanghu06/weight-space-decoder/tree/grasp-study/grasp/results) record the exact starts and file checksums. Save the movement and reinforced generator files as `teach96.pt` and `rl96.pt` with the matching reconstruction files in `$G96/space`. Use the original v3 exports and their receipt as in the earlier study.

```bash
for model in teach96 rl96; do
  for split in val test; do
    python -m weight_space_decoder.multilayer_generator export "$G96/$model.pt" \
      "$E/capabilities.jsonl" "$E/capabilities.pt" "$D/exports/$model" --device cuda --split "$split"
  done
done
for seed in 90000000 91000000 92000000; do
  python -m weight_space_decoder.multilayer_evaluate "$E/tasks.jsonl" "$D/exports" \
    "$D/test-$seed" --candidate teach96 --reinforced "$G96/rl96.pt" --device cuda \
    --profile "$P" --original-v3 "$E/continued/comparison/original_v3" \
    --original-v3-result "$E/continued/result.json" --test-seed-base "$seed" \
    --actions-per-observation 50 --control-actions-per-observation 50
done
```

## Continuing a weak specialist

Keep the complete output folder from `grasp_scale train --keep-pending`, including the compact weights, task records and traces. Each retry reconstructs the latest pending weights and regenerates the same recordings, verifying their checksums before training. The following example adds four epochs at a smaller learning rate.

```bash
python -m weight_space_decoder.grasp_retry --prior "$D/extra" --pool "$D/pool" \
  --profile "$P" --output "$D/retry" --scratch "$D/scratch" --epochs 4 --lr .000001 --device cuda
```

The old and new policies see the same five fresh starts. Admission requires four successes on a separate five starts. A verified rescue additionally requires moving from below four to at least four in the paired comparison. A lower training error alongside fewer paired successes is a warning about overfitting. Keep those weights and traces for review.

### How many specialists qualified

We now have **240 passing specialists**. The generator above learned from 192. We added the other 48 afterward. The [specialist report](https://huggingface.co/datasets/yuyanghu06/weight-space-decoder/blob/grasp-study/grasp/results/specialists.json) and compact weights are available for the next training run.

We tried 126 additional layouts. The first 120 used 32 ordinary demonstrations and 18 corrections each. The last six used 41 ordinary and 23 corrections each. One of those six qualified. Different layouts prevent a direct comparison of the two demonstration counts. The report verifies 6,384 recording hashes. The extra recordings themselves are unavailable.

After two epochs, 28 specialists passed. Further training for one, three or five epochs led to 15 more passing results on different starts. We continued 36 of the remaining specialists at a lower learning rate and compared them before and after training on identical starts. Nine improved, ten declined and seventeen tied. Completions fell from 66 to 64 out of 180. The ten declines came with falling training error, a warning about overfitting.

Five of those 36 qualified on a separate admission check. None both crossed the four-of-five threshold on matched starts and passed again on independent starts. We cannot credit the extra epochs alone for those five. The other 78 layouts remain pending.

## Teaching the arm where to close

The generated arm often missed the object by moving too far sideways. We trained two small models on the initial wrist image and six initial joint angles. They measure the positions and spread of colored pixels in the upper 172 rows of a 256-pixel image. The original tables have neutral backgrounds. A colored table or a second object could confuse these measurements. The models get no exact object or target position during execution.

We divided the 192 original training skills into 144 for fitting, 24 for choosing when to stop and 24 for checking predictions. Each skill has 50 recordings. This keeps every recording of a skill together. The project's six validation and six test settings remain separate.

- [Sideways position](https://huggingface.co/yuyanghu06/weight-space-decoder/tree/grasp-wrist-position) reduced the median absolute error on the 1,200 reserved recordings from 22.21 mm with joint angles alone to 0.13 mm with the image. The best epochs were 18 and 45 respectively.
- [Four joint angles](https://huggingface.co/yuyanghu06/weight-space-decoder/tree/grasp-wrist-reach) predicted the demonstrated arm pose at command 33. At its best epoch, 107, median absolute errors were 0.00044, 0.00078, 0.00096 and 0.00028 radians in joint order.

The arm still received a fresh prediction from SmolVLA every 50 actions. We gradually applied the first-image correction while approaching the object and reduced it as the arm moved away. The validation below uses six settings with ten starting positions each per group. Numbers are completed tasks.

| Seed base | Generated policy | With sideways correction | With four-angle correction |
| --- | ---: | ---: | ---: |
| 87000000 | 12/60 | 14/60 | 18/60 |
| 88000000 | 12/60 | — | 15/60 |
| 89000000 | 7/60 | — | 21/60 |
| All distinct starts | 31/180 | — | 54/180 |

The four-angle model gained 28 completions and lost five. Contact rose from 98 to 133 and lifts rose from 73 to 100. It held the toy 30 times, placed bread 20 times and placed the screwdriver four times. It still finished none of the 90 cube and block placements.

We checked 540 saved trials locally, including repeated controls. All primary contact, lift and success outcomes matched. A separate experiment smoothed the change to the second movement plan. Its original score was 21/60 and local replay gave 20/60. One bread placement changed at seed 89005109. The [validation records](https://huggingface.co/datasets/yuyanghu06/weight-space-decoder/blob/grasp-study/grasp/results/camera-validation.json) include both readings.

### Repeating the wrist experiments

Use the original 192-skill accepted manifest and the exports from the comparison above. To use a published model directly, save its `model.pt` as the corresponding checkpoint below and skip that training command.

```bash
for model in wrist reach; do
  python -m weight_space_decoder.grasp_camera train "$model" "$A" "$E/episodes" "$D/$model.pt"
  python -m weight_space_decoder.grasp_camera evaluate "$model" "$A" "$E/episodes" \
    "$D/$model.json" --checkpoint "$D/$model.pt"
done
for mode in wrist reach refresh; do
  model=reach
  seeds=(87000000 88000000 89000000)
  if [[ "$mode" == wrist ]]; then model=wrist; seeds=(87000000); fi
  if [[ "$mode" == refresh ]]; then seeds=(89000000); fi
  for seed in "${seeds[@]}"; do
    python -m weight_space_decoder.grasp_camera_evaluate "$mode" "$E/tasks.jsonl" \
      "$D/exports/rl96" "$P" "$D/$model.pt" "$D/camera-$mode-$seed" --device cuda --seed-base "$seed"
  done
done
```

## Learning the entire pickup and placement

We trained the [50-command](https://huggingface.co/yuyanghu06/weight-space-decoder/tree/grasp-wrist-pickup50) and [62-command](https://huggingface.co/yuyanghu06/weight-space-decoder/tree/grasp-wrist-pickup62) models from the same first view and joints. Both predict all six joints throughout the movement by combining 16 movement patterns learned from the training recordings. We kept epochs 75 of 96 and 93 of 118 respectively.

In one fresh start for each of the 24 reserved training skills, the 50-command model had both jaws on the object 23 times at command 50. Even the demonstration script had not lifted an object 3 cm that early. At command 62, the longer model and demonstration script each held all 24 objects at least 3 cm up. The average training path alone achieved 2/24, and the average path with the four-angle correction achieved 23/24. This short test stopped before placement.

### What the generated weights contribute

In the combined experiment the pickup model plans the first 62 commands. After the first 50, the arm gets a fresh camera image. SmolVLA with the generated weights predicts commands 51 through 100. We use its average shoulder turn for commands 90 through 100 to choose **left, right or hold**. These predictions are available before the arm takes command 51. No future measurements enter the decision.

A [separate placement model](https://huggingface.co/yuyanghu06/weight-space-decoder/tree/grasp-wrist-transfer) supplies the last 88 commands. We fitted three linear models on 7,200 demonstrated paths, one for each direction. Each reads predicted joint angles from pickup commands 33 and 62. A shoulder turn of at least 0.25 radians chooses right, at most −0.25 chooses left, and the rest choose hold. The arm relies on typical target distances in these scenes. It cannot aim at an arbitrary location from this choice alone.

We decoded the same frozen generator checkpoint on CPU. The resulting files have different checksums from the earlier GPU exports. All CPU methods for a given task used the same local file. Results in this section are separate from the 90 earlier test starts.

| Validation method on 30 new starts | Both jaws touched | Lifted 3 cm | Finished |
| --- | ---: | ---: | ---: |
| Generated policy alone | 16 | 11 | 3 |
| With four-angle correction | 22 | 18 | 10 |
| Learned pickup, then generated policy | 30 | 30 | 11 |
| Learned pickup and placement, generated turn choice | 30 | 30 | 30 |
| Same models with left and right swapped | 30 | 30 | 5 |

These six validation settings put the destinations at similar angles. For the last two rows we replayed the learned pickup and used the unchanged turn predictions recorded during the preceding run. Reversing the turn left only the five holds successful.

For a further check we kept the original arm command, the pickup and the placement model fixed. We asked the unmodified SmolVLA base to choose a direction from the same wrist view at step 50. That combination completed 14/30. Using weights generated for an unrelated task completed 20/30. The unrelated task follows the same half-list rotation across families as the earlier wrong-description comparison. Some unrelated tasks still require the same turn.

### Fresh starts with the combined system

Before evaluating, we fixed both helper models, the 0.25-radian threshold and a new group of five starts per test task. The six task descriptions had already appeared in earlier experiments. The [paired CPU results](https://huggingface.co/datasets/yuyanghu06/weight-space-decoder/blob/grasp-study/grasp/results/transfer-test.json) cover 30 new starts. Each method used the same simulator, tasks and initial conditions.

| Method | Both jaws touched | Lifted 3 cm | Finished |
| --- | ---: | ---: | ---: |
| Generated policy alone | 11 | 5 | 1/30 |
| Learned pickup and placement, generated turn choice | 30 | 30 | 23/30 |
| Same helpers, direction read directly from the arm command | 30 | 30 | 30/30 |
| Same helpers, generated left and right swapped | 30 | 30 | 5/30 |

The generated turn picked hold for all five banana placements and two screwdriver placements. That accounts for all seven failures. The command comparison recognizes the literal left, right and hold instruction templates in this simulator. It needs no generated weights. **The movement models account for most of the improvement.** This experiment provides no evidence that the generator beats a simple direction rule on these six tasks. The five placement settings have nominal turns of 0.68–0.72 radians and the same nominal radius of 211.2 mm.

The 30/30 result applies only to those starts with the original arm commands. It predates the two changes below and did not measure the app’s text matching or its performance across the 273 scenes.

### Checking different layouts

We kept the command-based choice fixed for the following checks. These are separate training-pool experiments. Neither change affected the comparison above.

- On the 48 additional passing specialist layouts the colored tables confused the original foreground detector. It finished 0/48 twice under the simulator's joint limits. Keeping pixels whose color spread was above 24 and at least 61% of the brightest channel raised that to 38/48 and 41/48. The resulting commands stayed within the joint limits on all 96 starts. On 120 neutral-table starts the change went from 105 to 106 completions.
- The [late wrist adjustment](https://huggingface.co/yuyanghu06/weight-space-decoder/tree/grasp-wrist-aim) reads a 16 × 16 color image and joint angles after action 88 to correct the final turn. We fitted it on 339 starts from 113 training skills. It reduced tuning completions from 52 to 51 out of 60. On two groups of 120 starts across the same 24 reserved training skills, completions rose from 105 and 106 to 113 each. The bread placement on the white plate got worse both times. The results are mixed.

We also [checked the two changes together](https://huggingface.co/datasets/yuyanghu06/weight-space-decoder/blob/grasp-study/grasp/results/combined-wrist.json). Both methods used the saturation filter and read the direction from the command. Adding the late wrist correction raised completions from 78 to 92 of 96 fresh starts on the colored tables and from 43 to 46 of 48 on the neutral tables. For this check we sorted each group by ID and ran two starts per skill. Seeds were 101000000 for colored layouts or 102000000 for neutral layouts, plus ten times the zero-based skill index and the start index. These are familiar settings, and the generated weights played no role.

### Reproducing the combined experiments

The pickup training uses the same 192-skill manifest as the camera models. Keep that file byte-identical across all stages. Use the CPU export for the following comparisons, in a new directory. Published helper checkpoints are named `model.pt` on their respective branches. Rename them to the paths used below if skipping training.

```bash
python -m weight_space_decoder.grasp_pickup train "$A" "$E/episodes" "$D/reach.pt" "$D/pickup"
python -m weight_space_decoder.grasp_pickup evaluate "$A" "$E/episodes" "$D/reach.pt" "$D/pickup"
python -m weight_space_decoder.grasp_transfer "$A" "$E/episodes" "$D/transfer.pt"
pickup="$D/pickup/pickup-curve62.pt"
for split in val test; do
  python -m weight_space_decoder.multilayer_generator export "$G96/rl96.pt" \
    "$E/capabilities.jsonl" "$E/capabilities.pt" "$D/cpu-exports" --device cpu --split "$split"
  option=()
  if [[ "$split" == val ]]; then option=(--reach "$D/reach.pt"); fi
  python -m weight_space_decoder.grasp_transfer_evaluate "$split" "$E/tasks.jsonl" \
    "$D/cpu-exports" "$P" "$pickup" "$D/transfer.pt" "$D/combined-$split" "${option[@]}"
done
python -m weight_space_decoder.grasp_aim "$A" "$pickup" "$D/transfer.pt" "$D/late-wrist"
python -m weight_space_decoder.grasp_table neutral "$pickup" "$D/transfer.pt" "$D/neutral.json" "$A"
```

For the two colored checks use `original` and `repeat` instead of `neutral`, choose a new output JSON for each, and replace the final manifest argument with the paths to all `compact.jsonl` files under the dataset's `grasp/specialists` directory. The [public reports](https://huggingface.co/datasets/yuyanghu06/weight-space-decoder/tree/grasp-study/grasp/results) give the exact task IDs, seeds and measured results.
