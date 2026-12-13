# Training a new SO-101 generator from scratch

The [v0.2.0 Mac app](../app/info.md) runs a movement model. This earlier experiment starts a SmolVLA weight generator from random weights. The command for training the generator takes no parent checkpoint. The existing SmolVLA robot policy and the text encoder remain fixed. V3 exports appear only in the final comparison.

The [December 13 follow-up](grasp-training.md#testing-on-six-separate-settings) measures a new generator with more values per matrix, movement training and simulation rewards on fresh starts.

## December 12 results

**Neither stage completed any of the 30 held-out trials.** The v0.1.0 app kept [v3](https://huggingface.co/yuyanghu06/weight-space-decoder/tree/v3). V3 also completed none here. Its earlier two successful reference demos only show how it handles those particular settings.

We initialized the 1,012,467,605-parameter generator from scratch and trained on 192 qualifying specialist LoRAs. The weight encoder leveled off at 520 updates. Planning and layer prediction leveled off at 1,300 updates, including 100 with scene hints. Both later stages stopped after three consecutive validation checks with no meaningful improvement. Neither used a fixed epoch count or hit a spending deadline.

| Stage | Last update | Selected update | Validation completions | Mean reward at selection |
| --- | ---: | ---: | ---: | ---: |
| [Weight matching](https://huggingface.co/yuyanghu06/weight-space-decoder/tree/full-1b-supervised) | 150 | 75 | 1/18 | −0.7888 |
| [Reinforcement learning](https://huggingface.co/yuyanghu06/weight-space-decoder/tree/full-1b-rl) | 48 | 12 | 1/18 | −0.7969 |

Both checkpoints completed the same validation attempt, moving a purple cube into a brown box on the right. Weight error fell from 0.6059 at update 75 to 0.6014 at update 150 while validation completions fell to zero. Reinforcement tried 48 distinct training settings, eight per family. It rewarded all 39 successful attempts and penalized all 153 misses. One pair of plans tied, so 47 of 48 rounds changed the generator.

### Where the test failed

We used five starts for each of six held-out settings. Every method got the same layouts, commands and 150-action limit. Contact means both jaws touched the object at once. A lift requires both jaws to be in contact while the object is at least 3 cm above its starting height.

| Method | Contact | Lift | Completed |
| --- | ---: | ---: | ---: |
| Weight matching | 5/30 | 1/30 | 0/30 |
| After reinforcement | 6/30 | 0/30 | 0/30 |
| Weight matching with unrelated descriptions | 10/30 | 1/30 | 0/30 |
| Mean weights | 18/30 | 7/30 | 0/30 |
| Original v3 | 0/30 | 0/30 | 0/30 |

The main failure occurred before placement. The reinforced policy missed a two-jaw grasp in 24 trials. In the other six it never lifted the object high enough while grasping it. Even the mean weights lifted more often. This small test gives no evidence that the generator can reliably turn a new description into the requested skill.

The [dataset and trial records](https://huggingface.co/datasets/yuyanghu06/weight-space-decoder/tree/full-policy) include the demonstrations, selected LoRAs, training histories, rewards and saved simulation traces. A worker reset after the first five test runs. We restored the frozen checkpoints, reproduced all four export manifests byte for byte and resumed the missing trials. The final audit checked all 150 test attempts across the five methods against their saved starts and traces. These are simulated results. No physical arm was involved.

### Which LoRAs qualified?

The first 240 LoRAs completed 882 of their 1,200 simulations. Each row below covers 40 policies trained for one family of tasks. To pass, a policy had to complete at least four of five trials in the same round.

| Task family | First screen | Passed later | Total admitted |
| --- | ---: | ---: | ---: |
| Put objects into containers | 20 | 11 | 31 |
| Place objects on targets | 15 | 11 | 26 |
| Match colors to boxes | 33 | 7 | 40 |
| Handle food and drinks | 18 | 3 | 21 |
| Handle tools | 24 | 11 | 35 |
| Grasp and hold | 36 | 3 | 39 |
| **All families** | **146** | **46** | **192** |

All 94 policies below the threshold got a third epoch. Of these, 36 passed. Another 10 of the remaining 58 passed after a fourth epoch. The other 48 stayed out of generator training. We saved 47 of those for further work. One policy, moving a yellow banana onto a blue plate on the left of a checkered table, showed the two rounds of worsening performance on unseen recordings required for retirement. Its simulation results were 3/5, 3/5 and 2/5.

A policy getting a second chance sees new starts, so the number of later passes cannot tell us how much extra training alone helped. The 192 policies are the teaching examples. The generator has to produce new weights for a different set of six test settings.

## Which examples teach the generator?

Each of six families has 40 training settings and two separate settings reserved for validation and testing. The simulator records 50 successful demonstrations per setting. Each training setting gets one specialized LoRA. The original detailed arm command controls the simulation. A description such as “A model that can pick up purple cubes on a checkered table and put them in a white bowl on the left” conditions the generator.

Each specialist begins with the setting’s 37-matrix fit from the [earlier study](synthetic-training.md). It expands to rank 32 and uses backpropagation through the robot’s predicted joint movements. The base policy and each LoRA's input factor stay fixed. Two epochs over 150 wrist observations per setting give 30 updates in batches of ten. Five fresh simulations decide whether to use the weights. At least four must succeed.

The study compares each merged policy with the initial fit. The saved adapter covers 305 matrices and must change all 12 vision blocks, 16 language blocks and 16 action blocks. Five matrices in the last language block have no path to the predicted actions. Its keys and values do contribute. The training check requires effective changes in the other 300 matrices.

A weak specialist continues from its last saved factors for another epoch. Each continuation restarts the optimizer and advances the example order and noise. Four separate recordings measure whether it is losing accuracy on new examples. Each retry gets five more fresh simulations. A passing specialist stops immediately. Two consecutive epochs of falling training error, rising error on those four recordings and fewer than four successes retire a specialist. At the run limit the rest stay pending, with their weights saved. The generator only learns from passing specialists. Screening on repeated attempts can favor lucky outcomes, so the generator gets a separate test.

## What the new generator learns

At 32 coordinates per matrix, the generator has 1,012,467,605 trainable parameters. Most are in the network that processes the description. This count excludes SmolVLA, the fixed text encoder, the training-only weight encoder and the saved directions used to reconstruct weights.

**Pretraining** follows the order of the [original training code](../weight_space_decoder/demo.py). A fresh weight encoder learns compact representations of admitted LoRA changes. It stops after four consecutive 20-update windows without a meaningful drop in average error. The improvement threshold is 0.5%, with a minimum absolute decrease of 0.00001. The planner learns to remove noise from the resulting 32-number plans. A recurrent decoder predicts a code for each matrix in sequence. The first 100 planning updates use scene hints from the training settings. The remaining updates use plain descriptions. On this second portion, four 25-update windows without a 1% improvement in plan, layer code and coordinate error end pretraining. The same absolute minimum applies. Both checks accumulate small improvements against the last meaningful best. Only plain descriptions enter the later training stages, validation and test.

This version uses compact per-matrix directions calculated from the training examples. It computes similarities between effective matrix updates for the encoder and gives extra weight to the action output. The decoder writes coordinates along those directions. This limits the changes it can express. V3 used 37 separate writers that emitted factor entries directly.

**Stage 1 trains against the weights.** Two different LoRA factor pairs can make the same change to a model. The loss compares the resulting products of the factors, called BA. Each varying matrix contributes equally after scaling by the variation among its teachers. The loss includes weight error outside the retained directions. The implementation computes the same quantity using smaller matrices. Tests compare both the value and its gradient with direct multiplication. Every 25 updates the model faces the same three starts on each of six separate validation settings. It saves a new best when it completes more tasks, or when completions tie and the average reward increases by at least 0.01. Three checks in a row without improvement end this stage.

**Stage 2 trains through simulation.** The selected generator reads a training description. For each update, the trainer tries two opposite random changes to its plan. It turns both plans into actual LoRAs and runs them on identical fresh starting conditions. Each attempt lasts 150 actions. Each success earns +1. Every failure earns between −1 and −0.1. A grasp and lift earn partial credit. Placement also measures how far the object moved toward the target and how long it settled. Holding measures height near the pickup point and time held. An object knocked into the air without a grasp earns no lift credit.

The trainer uses each signed reward to adjust the probability of the sampled plan. Better outcomes become more likely relative to worse ones. Equal scores skip the update. The text network and planner learn during this step. The layer decoder, weight directions and robot policy stay fixed. Reward updates rotate through the six training families. The trainer records the unmodified parent at step zero and evaluates every 12 updates, two cycles through the training families. It uses the same validation settings and three-check stopping rule. The best reinforced checkpoint represents at least one actual round of training. Its result can still be worse than the supervised parent. No validation or test result supplies a gradient. The final comparison runs the supervised generator, its reinforced version, a mean adapter, unrelated descriptions and v3 on the same 30 test starts. This measures simulated behavior only.

## Reproduce the training sequence

Use the prepared expanded files and pinned policy environment from the [synthetic study](synthetic-training.md). The example below uses a single training folder and a CUDA device. The generator has no fixed epoch count. Its four phases stop independently. The two-round example limit applies only to individual robot skills. It assumes the original 50-demo fits, both cached text files, a wrist profile, simulator assets and the original v3 comparison exports are present. Run in a fresh directory under `.runs`. The study itself also supports disjoint groups through `--offset` and `--limit`.

```bash
set -eu
E=.runs/synthetic/expanded
R=.runs/full-policy
P=.runs/skills/varied/profile.json
python -m weight_space_decoder.multilayer_study --device cuda --profile "$P" \
  --source-root "$E" --output "$R/study" --limit 240 --epochs 2 --batch-size 10
for round in 1 2; do
  python -m weight_space_decoder.multilayer_retry --device cuda --profile "$P" \
    --source-root "$E" --study "$R/study" --probes "$R/probes" \
    --output "$R/retries" --round "$round"
done
A="$R/retries/round-2/accepted.jsonl"
for stage in supervised reinforced; do
  python -m weight_space_decoder.multilayer_convergence "$stage" "$A" "$E" "$R/generator" \
    --device cuda --profile "$P" --scratch "$R/temporary"
done
for name in supervised rl; do
  for split in val test; do
    python -m weight_space_decoder.multilayer_generator export \
      "$R/generator/$name.pt" "$E/capabilities.jsonl" "$E/capabilities.pt" \
      "$R/exports/$name" --device cuda --split "$split"
  done
done
python -m weight_space_decoder.multilayer_evaluate "$E/tasks.jsonl" \
  "$R/exports" "$R/eval" --candidate supervised --reinforced "$R/generator/rl.pt" \
  --device cuda --profile "$P" --original-v3 "$E/continued/comparison/original_v3"
```

Keep the accepted manifest and the files it references unchanged. Preserve the `space` directory beside the generator checkpoints. A checkpoint by itself cannot produce a full adapter. The histories in `supervised.json` and `rl.json` distinguish the last step from the selected step. A plateau here means these checks stopped showing useful improvement. It does not establish that no better policy is possible.

Each reinforcement update has a record under `rl.rollouts` with the training ID, seeds, sampled plans, rewards and simulator traces. The optional `--deadline` is a Unix timestamp for stopping at a validation check. This is recorded separately as a budget stop. It does not switch off rental billing or interrupt the two pretraining phases.

## Follow-up

The [grasp experiments](grasp-training.md) test why the arm misses, whether it can use earlier camera updates and whether learning from recorded movements improves generated weights.
