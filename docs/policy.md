# Running a SmolVLA adapter in simulation

Give the runner an adapter, a camera and unit profile, and a short robot command. The runner loads the pinned SmolVLA base, adds the adapter once, then reads rendered images and six joint positions. It sends absolute radian targets to [the SO-101 simulator](so101.md). After the specified number of steps it reads the new images and state and predicts again. The saved JSON also works with the standalone replay command. These programs never connect to an arm.

The long description used to generate weights is separate from the robot command. The latter uses SmolVLA's own 48-token tokenizer setting. A new generated policy still needs a profile for its environment. The generator does not infer camera order, units or the demonstration statistics from text.

## Environment

Run from the repository root. LeRobot 0.5.1's SmolVLA extra requires Transformers 5.3.0, so keep it separate from the generator's environment. For a fresh install use the following commands.

```sh
uv venv --python 3.12 .runs/policy-runtime
PY=.runs/policy-runtime/bin/python
uv pip install --python "$PY" 'lerobot[smolvla]==0.5.1' 'mujoco==3.17.0' 'av==15.1.0' pyarrow
"$PY" -m weight_space_decoder.so101 fetch
```

The existing local checkout can use its tested environment with these settings instead.

```sh
PY=.runs/policy-env/bin/python
export PYTHONPATH=.runs/policy-eval-mujoco
```

The first run needs the base model, tokenizer and video files. Once cached, `HF_HUB_OFFLINE=1` disables Hugging Face requests. Use `--device cpu` for CPU inference, `--device mps` on Apple Silicon or `--device cuda` for NVIDIA GPUs. The comparisons here used Apple Silicon.

## Test a generated adapter

The public data must be prepared first. The corpus command downloads and verifies the original adapters in a fresh directory. Skip it if `.runs/corpus/peft` already contains them. The second command downloads the first shard of the red-block demonstrations, builds the profile and saves sample observations and the original reference adapter.

```sh
"$PY" -m weight_space_decoder.corpus examples/grouped.jsonl .runs/corpus
"$PY" -m weight_space_decoder.policy_eval prepare red-block-in-slot
```

Set `ADAPTER` to the generated safetensors file. Omit `--adapter` to run the base alone. Use `.runs/policy-eval-data/red-block-in-slot/reference.safetensors` to run the original adapter.

```sh
ADAPTER=.runs/quad-so101/public/adapters/red-block-in-slot.safetensors
"$PY" -m weight_space_decoder.policy \
  --profile .runs/policy-eval-data/red-block-in-slot/profile.json \
  --adapter "$ADAPTER" --scene red --device mps \
  --command 'Pick up the red block and place it in the red target slot.' \
  --frames 360 --replan 20 --seed 17 --output .runs/red-rollout.json
"$PY" -m weight_space_decoder.so101 replay .runs/red-rollout.json
```

The red scene uses top, wrist and belly cameras in that order. The purple scene uses the `purple-cube-in-box` profile with its single view labeled `front` in the recordings. The simulator approximates these views. Actual camera calibration and motor endpoints were unavailable.

## Reproduce the simulation-specific pick and place

This run uses weights generated for a task included in the separate simulation training set. Its profile uses a wrist image and six angles already expressed in radians. Keep the seed, action noise and timing fixed when checking the original run.

```sh
"$PY" -m weight_space_decoder.policy \
  --profile .runs/sim-fit/profile.json \
  --adapter .runs/quad-so101/simulation/generated.safetensors \
  --command 'Pick up the red cube and place it in the red tray.' \
  --scene red --device cpu --seed 17 --fixed-noise --num-steps 1 \
  --frames 150 --replan 50 --output .runs/sim-pick-and-place.json
"$PY" -m weight_space_decoder.so101 replay .runs/sim-pick-and-place.json
```

The policy receives three separate observations during the five-second run. Repeating the initial angles or the initial image caused the placement to fail in otherwise identical tests. [Feedback comparisons](../.runs/policy-eval-results/feedback.json)

The [merged simulation model](../.runs/policy-eval-results/merged-sim/) produced the same 150 targets when loaded with this profile and settings. The exported base configuration alone lacks this profile. [Weight and target comparison](../.runs/policy-eval-results/merged-sim.json)

## What the six numbers mean

The ordering in `joint_names` is shoulder pan, shoulder lift, elbow flex, wrist flex, wrist roll and gripper. Each row of `targets_rad` gives their desired positions for one timestep. At 30 Hz the runner applies one row per 1/30 second of simulated time. The speed of the computer can make the wall-clock duration longer.

1. The profile converts the observed angles into the original recording units. The five arm positions use either degrees or a linear scale from −100 to 100. The gripper uses a 0–100 opening percentage. Each calibrated range maps to the corresponding MuJoCo limits. Simulation profiles marked `radians` use radians for all six positions directly.
2. The runner uses the training camera order and converts RGB bytes to channel-first tensors in [0, 1]. LeRobot resizes and pads these images, adds the command and standardizes the six positions with the source adapter's means and standard deviations.
3. LeRobot reverses action standardization using the source adapter's action statistics. The profile converts those positions to radians. For simulation, the runner clips each joint to its actuator range, records the number of clipped values and saves the actual commands sent to MuJoCo. Recorded-data comparisons use the raw predictions before clipping.

[LeRobot's SO follower implementation](https://github.com/huggingface/lerobot/blob/main/src/lerobot/robots/so_follower/so_follower.py) defines the two arm conventions and gripper range. The public datasets omit explicit unit labels. On the first data shard, all five arm columns in the six degree profiles line up with the half-tick grid from LeRobot's 4,096-position encoder conversion. The other four use calibrated ranges by inference from the values and recording method. See the [measurement record](../.runs/policy-eval-results/source-check.json). This is a simulation approximation of those calibrations.

The pinned base sidecars contain only prefixed SO-100 action statistics and no matching state statistics. The runner builds fresh LeRobot processors using each task's published preprocessor state statistics and postprocessor action statistics. All compared policies share those numbers for a given task. This avoids the [missing normalization problem](https://github.com/huggingface/lerobot/issues/4415). It also gives the runner information about the target environment beyond the generation description.

## Compare to recorded movements

Run the following to reproduce the ten-task comparison. The `prepare` command reads the [pinned sources](../examples/grouped.jsonl), verifies the original adapter hashes, and extracts the first three episodes of each dataset. Each episode provides four evenly spaced observations from the first frame to the last full chunk. Each sample pairs the exact video timestamps and observed positions with its original training command. An adapter's source demonstrations may have been seen by that adapter during training. Held-out tasks here are held out from the weight generator.

```sh
set -- purple-cube-in-box red-block-in-slot grab-brain yellow-purple-target \
  matchbox-on-box stack-wipes insert-peg green-beige-box wipe-spilled-water orange-on-plate
"$PY" -m weight_space_decoder.policy_eval prepare "$@"
"$PY" -m weight_space_decoder.policy_eval score "$@" --device mps \
  --output .runs/policy-eval-results/base
"$PY" -m weight_space_decoder.policy_eval score "$@" --device mps \
  --reference --output .runs/policy-eval-results/original
"$PY" -m weight_space_decoder.policy_eval score "$@" --device mps \
  --adapters .runs/quad-so101/public/adapters --output .runs/policy-eval-results/generated
```

Each score measures the average absolute gap between predicted and recorded angles in radians. Lower is better. All models get the same sequence of random noise with seed 17. Full predictions cover 50 steps except for `grab-brain`, whose original horizon is 10 steps. Use `first_10_mae_rad` to compare all tasks at one horizon. The results also show the errors from holding the observed positions constant and from always returning the training mean. An accurate recording prediction does not demonstrate that the policy can lift or place an object on its own.

For the public comparison, the runner uses the usual ten SmolVLA denoising steps. The separate simulation fit uses `--num-steps 1 --fixed-noise --replan 50` with its own radian profile. Those settings repeat the same initial action noise for every prediction.

## Average repeated action predictions

For simulation policies trained to work with one denoising step, add `--num-steps 1 --draws 4` to average four predictions before moving the arm. The runner encodes each observation once and uses independent noise streams seeded at the chosen seed plus 0, 1000, 2000 and 3000. It averages the resulting positions after reversing the training standardization and before clipping to the simulator limits. `--fixed-noise` starts each stream over at every observation. Without that flag each stream advances to a new sample. The default `--draws 1` calls LeRobot's normal prediction function. All recorded-data comparisons used that default.

## Reproduce the separate four-task comparison

These additional tasks are listed in [the second manifest](../examples/grouped-extra.jsonl). The recordings use the same sampling rules as the first comparison. The pen task's first three episodes all request blue. The annotated-object task uses the annotated and front images from the recording. The five-block task's measured joints follow the degree grid, while some commanded positions fall between encoder ticks. The clip recording uses calibrated ranges. See the [unit and reference checks](../.runs/policy-eval-extra/source-check.json) and [separate scores](../.runs/policy-eval-extra/summary.json).

The commands below use the additional public files in `.runs/corpus-extra/peft`. To recreate that directory on a fresh checkout, run `"$PY" -m weight_space_decoder.corpus examples/grouped-extra.jsonl .runs/corpus-extra` first.

```sh
E=.runs/policy-eval-extra
set -- clip-in-container pick-pen-by-color marked-object-in-bin sequence-five-blocks \
  --manifest examples/grouped-extra.jsonl --peft .runs/corpus-extra/peft --data "$E/data"
"$PY" -m weight_space_decoder.policy_eval prepare "$@"
"$PY" -m weight_space_decoder.policy_eval score "$@" --device mps --output "$E/base"
"$PY" -m weight_space_decoder.policy_eval score "$@" --device mps --reference --output "$E/original"
"$PY" -m weight_space_decoder.policy_eval score "$@" --device mps \
  --adapters .runs/quad-so101/extra/adapters --output "$E/generated"
"$PY" -m weight_space_decoder.policy_eval score "$@" --device mps \
  --adapters .runs/quad-so101/transfer --output "$E/transfer"
```

The [local comparison script](../.runs/policy-eval-extra/compare.py) runs all four conditions in one process, restores all 37 base weights between conditions and reuses the unchanged image encoder's output for identical images. Run it with `PYTHONPATH=. "$PY" .runs/policy-eval-extra/compare.py` after preparing the data. An uncached repeat for [the clip task](../.runs/policy-eval-extra/repeat/clip-in-container.json) matched every score field for the experimental adapter.

## Local evaluation records

- [First comparison](../.runs/policy-eval-results/summary.json) covers two training tasks, two validation tasks and all six original test tasks. [Previous generator script](../.runs/policy-eval-data/previous.py) uses the generator environment and the pooled40 checkpoint. Score its outputs with `--adapters .runs/policy-eval-data/pooled40`. [Summary script](../.runs/policy-eval-data/summarize.py) checks the input indices, noise seeds and adapter hashes before averaging.
- [Text-free comparison](../.runs/policy-eval-results/mean-comparison.json) applies the same weighted mean adapter to all six test tasks. [Build script](../.runs/policy-eval-data/mean.py) reads the saved validation scales, writes the six identical adapters and verifies their matrix errors. Score those files with `--adapters .runs/policy-eval-data/scaled_mean` and `--output .runs/policy-eval-results/scaled_mean`, then run [the comparison script](../.runs/policy-eval-data/mean_compare.py).
- [Public simulation script](../.runs/policy-eval-data/run_sim.py) accepts `base`, `original` or `generated`. It uses 600 purple frames and 360 red frames at 30 Hz, requesting new predictions every 20 frames. No run completed a placement. The [recorded actions themselves](../.runs/policy-eval-data/demonstrations.py) also missed the cube in all six trials from the recorded starting angles. These layouts differ from the demonstration scenes. [Replay results](../.runs/policy-eval-results/replay.json)

For local scripts under `.runs/`, run from the repository root with `PYTHONPATH=.:.runs/policy-eval-mujoco` so the interpreter sees both this package and the local simulator. Use the generator environment for generating weights and the policy environment for inference.

### Implementation references

[LeRobot](https://github.com/huggingface/lerobot) and [MuJoCo Playground](https://github.com/google-deepmind/mujoco_playground) are Apache-2.0 projects. LeRobot supplies the trained PyTorch policy, tokenization and numerical conversions. Playground provides a separate training framework for simulated agents. For this checkpoint the runner uses LeRobot with the project's direct MuJoCo scene, keeping the policy's original six outputs and avoiding a second training framework.
