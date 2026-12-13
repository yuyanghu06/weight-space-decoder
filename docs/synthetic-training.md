# Synthetic SO-101 training

The [Mac app](../app/info.md) still uses the [original v3 checkpoint](https://huggingface.co/yuyanghu06/weight-space-decoder/tree/v3). The [expanded study](https://huggingface.co/datasets/yuyanghu06/weight-space-decoder) tests whether a description alone can produce useful weights for new settings. Everything runs in simulation.

The [full-policy experiment](full-policy-training.md) trained a fresh billion-parameter generator on 192 qualifying LoRAs across all 44 SmolVLA blocks. Both weight matching and reinforcement learning reached a validation plateau. Each selected model completed 0 of 30 held-out trials. The study includes a [breakdown of the missed grasps and lifts](full-policy-training.md#where-the-test-failed). The v3 continuation results below belong to the earlier experiment.

## Extended training and release choice

The [public model branches](https://huggingface.co/yuyanghu06/weight-space-decoder) include v3, both v3 continuations and both stages of the full-policy experiment. The [dataset](https://huggingface.co/datasets/yuyanghu06/weight-space-decoder) includes both types of descriptions and the original robot commands. The Mac app uses v3.

A new run from v3 with a 3,600-epoch maximum stopped at epoch 1,675. It used 100 epochs of hints and 1,575 epochs of plain descriptions. All 240 training adapters contribute to each update. After the hints end, the trainer checks validation movement error every 25 epochs. Eight checks without a cumulative 0.1% drop stop training. Any new minimum is saved. The best checkpoint at epoch 1,475 reached 0.003313 radians squared, compared with 0.004158 in the 600-epoch run. Verification regenerated all 48 comparison exports from local inputs.

On the same two red-cube demo starts, v3 completed both 450-action trials. The longer run completed neither. Applying its training scale factors to those prompts also failed both. The original v3 training emphasized these two tasks and tuned its outputs on their trajectories. Both models failed the first 20 paired attempts in the interrupted comparison on unseen layouts. These results describe simulation only. The table below covers the separate completed 600-epoch experiment. Pass `--steps 600` to use the original schedule.

## Results on new layouts

Keep the current two red-cube demos on v3. The new generator predicted the recorded joint targets more closely but failed all 30 tests on new layouts. On validation its three successes were tied by the control that used unrelated descriptions. The run does not establish that the generator can give the arm a new skill from a prompt.

| Input used to produce weights | Validation successes | Test successes |
| --- | ---: | ---: |
| Original v3 with the requested description | 0/30 | 0/30 |
| Continued generator with the requested description | 3/30 | 0/30 |
| Continued generator with an unrelated description | 3/30 | 0/30 |
| Head fitted directly on 50 demonstrations for that layout | 24/30 | 18/30 |

Each split used six settings, one per field, and five fresh starts per setting. The four methods shared the same starting conditions and arm command. Only the last method had training demonstrations for the specific held-out setting. Its result shows what the dedicated policy could do when it was given examples for that exact setting.

The [test breakdown](../.runs/synthetic/expanded/breakdown.json) points to the grasp and lift as the first place to investigate. In 14 of 30 attempts the continued generator never got both jaws on the object. In 12 more, both jaws touched it but the arm failed to lift it 3 cm. The remaining four lifted the object and failed later. The directly fitted policies failed after lifting in 10 of their 12 misses.

The [training record](../.runs/synthetic/expanded/continued/result.json) and [local export check](../.runs/synthetic/expanded/generator-audit.log) cover all 48 comparison files. Recomputing the text vectors and weights changed individual weight factors by at most 0.00000052. [Replaying the saved actions on the Mac](../.runs/synthetic/expanded/replay-audit.json) reproduced all 240 outcomes and matched the reported joint target errors within rounding. Simulated object positions differed by up to 2.75 cm between machines. This checks the recorded actions. It does not test new starting positions or a physical arm.

The [selected model](../.runs/synthetic/expanded/continued/best.pt) and [final model](../.runs/synthetic/expanded/continued/last.pt) both came from update 600. The [validation curve](../.runs/synthetic/expanded/continued/curve.jsonl) reached its lowest eligible prediction error at the last check. That criterion only measures predicted angles. It does not measure how often the gripper closed on the object and put it in the right place.

## What each model learns

Suppose a gripper should close but the base policy predicts that it will stay open. The [fitter](../weight_space_decoder/synthetic_fit.py) records the difference and the numbers the policy supplied to its last layer just before the prediction. After reading the demonstrations once, it solves for the weights that best correct those errors across all six joints. A small penalty discourages large changes. That is ridge regression. It requires no backpropagation or epoch count. Repeating the same observations would add no new evidence and would change the relative strength of the penalty.

Each result is one rank-16 SmolVLA LoRA file. The first 36 updates are identical to those in the purple-cube-in-box source. Only the six used rows of the last action layer vary. Each file includes the base, revision and ordered layer shapes. These fits share most of their weights. They do not establish 240 independent robot skills.

The [generator](../weight_space_decoder/synthetic_train.py) learns a different job. It starts from v3, reads a description and produces weights. It first fits the output layers to the examples. Then it uses backpropagation to adjust its predictions over 600 updates. Its error combines the difference in the final weight updates with the error in predicted joint targets on recorded observations. The base robot policy stays fixed.

## Default for a new head

| Setting | Standard run | Small comparison |
| --- | --- | --- |
| Accepted demonstrations per setting | 50 | 16 |
| Wrist views per demonstration | 3 | 3 |
| Actions after each view | 50 at 30 Hz | Same |
| Predictions with different noise per view | 8 | 8 |
| Views processed together | 6 | 6 |
| Noise seed and prediction steps | 17 and 1 | Same |
| Fit | One direct solve, penalty 1.0 | Same |

The [SmolVLA guide](https://huggingface.co/docs/lerobot/main/smolvla) recommends around 50 demonstrations as a starting point. Its example used ten repeats at each of five positions and found 25 insufficient. A [published SO-101 LoRA](https://huggingface.co/chohyeongju/so101_smolvla_lora) also used 50. Those examples use different training methods. The number here is a baseline to test, without a guarantee of success.

The [baseline module](../weight_space_decoder/synthetic_baseline.py) prints the recipe. Keep a copy with a run. When changing a setting, pass the same override to the actual collector or fitter and to the recipe command. Record why it changed and compare from the same fresh starts.

```sh
python -m weight_space_decoder.synthetic_baseline
python -m weight_space_decoder.synthetic_baseline --episodes 16
```

## Data and descriptions

The original [60 settings](../.runs/synthetic/tasks.jsonl) produced 960 successful demonstrations from 980 attempts. Their 2,880 wrist images and 960 distinct target paths were verified locally. The [expansion](../weight_space_decoder/synthetic_expansion.py) preserves the first 60 rows and adds 192 training rows. The six fields are placing objects in containers, placing blocks on flat targets, sorting colored cubes into boxes, moving food to plates, grasping objects and putting away screwdrivers. Each field has 40 training settings, one validation setting and one test setting. These are variations of single-object scenes, with simplified shapes.

The [local check](../.runs/synthetic/expanded/dataset-audit.json) counted 12,858 attempts and 258 rejections. The 12,600 accepted demonstrations include 12,000 for training, 300 for validation and 300 for test. All 12,600 target paths and all 12,600 measured paths are distinct. They include 37,800 wrist images and preserve the original 960 recordings byte for byte. Rejected attempts stay in the logs. They never become training examples. Each simulated demonstration supplies 150 sets of six joint targets and measured states in radians. A script chooses a path for that layout. MuJoCo measures lift, grip, release and settling. Placement requires a 3 cm lift and 0.3 seconds at rest on the goal after release. A hold requires both jaws, lift and a full second in the air near the starting point.

The robot gets its [original command](../.runs/synthetic/expanded/tasks.jsonl), for example “Pick up the purple cube and move it into the white bowl on the arm's left.” The generator starts with scene descriptions containing start and goal angles. It switches after 100 updates to [plain descriptions](../.runs/synthetic/expanded/capabilities.jsonl) like “A model that can pick up purple cubes on a checkered table and put them in a white bowl on the left.” Joint targets are labels. The text never includes target joint sequences.

All validation, test and comparison prompts omit the angles. Selection starts at update 125, after 25 updates using plain descriptions. Keep the checkpoint with the lowest validation movement error, plus the final checkpoint. The text vectors are from the same pinned pooled EmbeddingGemma 2 encoder as v3.

## Run and checks

The initial run used one L4 for about 78 minutes. The extended training run used an Apple Silicon CPU.

The original policy, profile, 125 installed package versions and parent were checked. The v3 SHA-256 is `392b110a56cecd09a6196cf7ee2dd31cade46478bbfdff5ee5c7cefbad7dcfc0`. The GPU uses node-local Python and an offline model cache. The CPU and GPU use the same Mesa software renderer. Reproduction requires the saved assets and environments. Run from a fresh output directory, keeping original episodes separate.

```sh
source .runs/dec12/env.sh
E=.runs/expanded
# g is 0, 1, 2 or 3. Keep the full ordered list and offset for each group.
python -m weight_space_decoder.synthetic_collect "$E/group$g.jsonl" "$E/episodes" \
  --scratch "/tmp/so101-expansion-group$g" --original "$D/episodes" \
  --episodes 50 --workers 7 --seed-offset "$((g*100000))"
# On the L4, TMPA is the node-local job directory.
python -m weight_space_decoder.synthetic_stream "$E/tasks.jsonl" "$E/episodes" \
  "$TMPA/fit" "$E/fit" --source "$SOURCE" --profile "$PROFILE" \
  --episodes 50 --batch-size 6 --draws 8 --device cuda
python -m weight_space_decoder.synthetic_train "$D/generator.pt" "$E/capabilities.jsonl" \
  "$E/capabilities.pt" "$E/fit" "$E/continued" --simulation-tasks "$E/tasks.jsonl" \
  --hints "$E/text.pt" --source "$SOURCE" --profile "$PROFILE" --device cuda --steps 600
for split in val test; do
  python -m weight_space_decoder.synthetic_rollout "$E/tasks.jsonl" "$E/continued/comparison" \
    "$E/rollout-$split" --split "$split" --starts 5 --profile "$PROFILE" --device cuda
done
```

The four groups have 63 settings each and separate seed ranges. The [collector](../weight_space_decoder/synthetic_collect.py) copies existing successful episodes and logs before continuing with the next unused seed. The [streaming fitter](../weight_space_decoder/synthetic_stream.py) processes complete folders in any order with one loaded policy. After 26 fits the hosted run continued with a [temporary runner](../.runs/synthetic/dec12/group1/overlap.py) that also copied files while the policy was busy. Both use the same fitting code. It saves weights and measurements to shared storage before publishing each manifest row.

The [fresh simulation comparison](../weight_space_decoder/synthetic_rollout.py) evaluates the original generator, its continuation, an unrelated description and the task-specific fit. Each policy acts on its own wrist images from the same starting conditions. Evaluation seeds start at 9,000,000. The cached error measures only the action head on fixed features. In particular, it cannot measure the effect of v3's different earlier layers. Fresh trials measure the actual controller and separately report path error and completion.

## Saved action heads

The [recipe audit](../.runs/synthetic/expanded/recipe-audit.json) found 252 distinct files across the six fields. The 240 training policies supplied the generator's targets. Six validation and six test policies serve as comparison points. The three pilot fits used the same first 16 demonstration files and original commands as their 50-demonstration counterparts. The [recalculation](../.runs/synthetic/expanded/fit-audit.json) verified every episode hash, the source file, all unchanged layers and each final fit. On the same recorded states used for fitting, mean squared joint error dropped from 0.044843 to 0.000725 radians squared. A trial on a fresh start can still miss the object or drop it.

## Three paired skills

The [full comparison](../.runs/synthetic/expanded/pilot-combined.json) covers the same 60 starts with each set of policies. All 120 saved trials replayed locally with the same outcomes. The larger set of demonstrations helped in 10 cases and hurt in 11. Neither size won consistently. The three tasks came from the training split.

| Task | 16 demonstrations | 50 demonstrations |
| --- | ---: | ---: |
| Purple cube into white bowl | 16/20 | 13/20 |
| Red block onto white target | 9/20 | 10/20 |
| Hold red toy | 19/20 | 20/20 |
| Total | 44/60 | 43/60 |

The [first 15 matched starts](../.runs/synthetic/expanded/pilot-audit.json) gave the 16-demo heads 14 completions and the 50-demo heads 10. The 16-demo cube head dropped the object before reaching the bowl once. The 50-demo heads missed twice at the bowl and three times on the flat target. Every failed trial reached the 3 cm lift. Both toy heads passed all five starts. The [local replay audit](../.runs/synthetic/dec12/group2/pilot-provenance-audit.json) checked contact and placement. The models make their own decisions from fresh wrist images.

The [standard fit](../.runs/synthetic/expanded/recipe.json) and [small fit](../.runs/synthetic/expanded/pilot-recipe.json) use the same batch size, draws and seed. The first 16 successful demonstrations in the larger fit are the original pilot recordings.

## Earlier checks

A [physics audit](../.runs/synthetic/physics-audit/summary.json) found 300 distinct paths and four rejected drops. All 60 stationary controls failed. [Replaying stored targets](../.runs/synthetic/physics-audit/float32.json) preserved all outcome decisions but could change the final object position by up to 11.34 mm. The [early fitter smoke test](../.runs/synthetic/fit-dev/rollout/summary.json) had zero successes in six attempts on a different task. These checks predate the expanded run.
