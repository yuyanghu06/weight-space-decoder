# Training a new SO-101 generator from scratch

The desktop app uses v3. This experiment starts a separate generator from random weights. The command for training the generator takes no parent checkpoint. The existing SmolVLA robot policy and the text encoder remain fixed. V3 exports appear only in the final comparison.

## Which examples teach the generator?

Each of six families has 40 training settings and two separate settings reserved for validation and testing. The simulator records 50 successful demonstrations per setting. Each training setting gets one specialized LoRA. The original detailed arm command controls the simulation. A description such as “A model that can pick up purple cubes on a checkered table and put them in a white bowl on the left” conditions the generator.

Each specialist begins with the setting’s 37-matrix fit from the [earlier study](synthetic-training.md). It expands to rank 32 and uses backpropagation through the robot’s predicted joint movements. The base policy and each LoRA's input factor stay fixed. Two epochs over 150 wrist observations per setting give 30 updates in batches of ten. Five fresh simulations decide whether to use the weights. At least four must succeed.

The study compares each merged policy with the initial fit. The saved adapter covers 305 matrices and must change all 12 vision blocks, 16 language blocks and 16 action blocks. Five matrices in the last language block have no path to the predicted actions. Its keys and values do contribute. The training check requires effective changes in the other 300 matrices.

A weak specialist continues from its last saved factors for another epoch. Each continuation restarts the optimizer and advances the example order and noise. Four separate recordings measure whether it is losing accuracy on new examples. Each retry gets five more fresh simulations. A passing specialist stops immediately. Two consecutive epochs of falling training error, rising error on those four recordings and fewer than four successes retire a specialist. At the run limit the rest stay pending, with their weights saved. The generator only learns from passing specialists. Screening on repeated attempts can favor lucky outcomes, so the generator gets a separate test.

## What the new generator learns

At 32 coordinates per matrix, the generator has 1,012,467,605 trainable parameters. Most are in the network that processes the description. This count excludes SmolVLA, the fixed text encoder, the training-only weight encoder and the saved directions used to reconstruct weights.

**Pretraining** follows the order of the [original training code](../weight_space_decoder/demo.py). A fresh weight encoder spends 240 updates learning compact representations of the admitted LoRA changes. The planner learns to remove noise from the resulting 32-number plans. A recurrent decoder predicts a code for each matrix in sequence. Of 520 planning updates, the first 100 use scene hints from the training settings and the last 420 use plain descriptions. Only plain descriptions enter the later training stages, validation and test.

This version uses compact per-matrix directions calculated from the training examples. It computes similarities between effective matrix updates for the encoder and gives extra weight to the action output. The decoder writes coordinates along those directions. This limits the changes it can express. V3 used 37 separate writers that emitted factor entries directly.

**Stage 1 trains against the weights.** Two different LoRA factor pairs can make the same change to a model. The loss compares the resulting products of the factors, called BA. Each varying matrix contributes equally after scaling by the variation among its teachers. The loss includes weight error outside the retained directions. The implementation computes the same quantity using smaller matrices. Tests compare both the value and its gradient with direct multiplication. The run saves checkpoints after 10, 30 and 80 updates. Each faces three fresh starts on each of six validation settings. The checkpoint with the most completions wins, with ties going to the earlier one.

**Stage 2 trains through simulation.** The selected generator reads a training description. For each update, the trainer tries two opposite random changes to its plan. It turns both plans into actual LoRAs and runs them on identical fresh starting conditions. Each attempt lasts 150 actions. Each success earns +1. Every failure earns between −1 and −0.1. A grasp and lift earn partial credit. Placement also measures how far the object moved toward the target and how long it settled. Holding measures height near the pickup point and time held. An object knocked into the air without a grasp earns no lift credit.

The trainer uses each signed reward to adjust the probability of the sampled plan. Better outcomes become more likely relative to worse ones. Equal scores skip the update. The text network and planner learn during this step. The layer decoder, weight directions and robot policy stay fixed. Reward updates rotate through the six training families. No validation or test result supplies a gradient. The final comparison runs the supervised generator, its reinforced version, a mean adapter, unrelated descriptions and v3 on the same 30 test starts. This measures simulated behavior only.

## Reproduce the training sequence

Use the prepared expanded files and pinned policy environment from the [synthetic study](synthetic-training.md). The example below uses a single training folder and a CUDA device. It assumes the original 50-demo fits, both cached text files, a wrist profile, simulator assets and the original v3 comparison exports are present. Run in a fresh directory under `.runs`. The study itself also supports disjoint groups through `--offset` and `--limit`.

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
python -m weight_space_decoder.multilayer_generator train \
  "$A" "$E/capabilities.jsonl" "$E/capabilities.pt" "$R/generator" \
  --device cuda --size billion --width 32 --hints "$E/text.pt" \
  --encoder-steps 240 --warm 520 --epochs 10 30 80
export_split() {
  python -m weight_space_decoder.multilayer_generator export \
    "$R/generator/$1.pt" "$E/capabilities.jsonl" "$E/capabilities.pt" \
    "$R/exports/$1" --device cuda --split "$2"
}
compare_models() {
  python -m weight_space_decoder.multilayer_evaluate "$E/tasks.jsonl" \
    "$R/exports" "$R/eval" --candidate epoch-0010 epoch-0030 epoch-0080 \
    --device cuda --profile "$P" \
    --original-v3 "$E/continued/comparison/original_v3" "$@"
}
for name in epoch-0010 epoch-0030 epoch-0080; do export_split "$name" val; done
compare_models --validation-only
winner=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["selected_candidate"])' "$R/eval/summary.json")
python -m weight_space_decoder.multilayer_reinforce \
  "$R/generator/$winner.pt" "$A" "$E/capabilities.jsonl" "$E/capabilities.pt" \
  "$R/generator/rl.pt" --device cuda --profile "$P" --tasks "$E/tasks.jsonl" \
  --starts 2 --steps 60
export_split rl val
export_split "$winner" test
export_split rl test
compare_models --reinforced "$R/generator/rl.pt"
```

The reinforcement step limit includes completed steps. Before testing, rerun the same command with a larger limit to continue. Keep the supervised checkpoint, the accepted manifest and its referenced files unchanged. Preserve the `space` directory beside each generator checkpoint. A checkpoint by itself cannot produce a full adapter. Each reinforced step has a matching record under `rl.rollouts` with the training ID, seeds, sampled plans, rewards and simulator traces. The 60-step limit above is an example.
