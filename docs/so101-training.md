# Train and run the SO-101 weight generator

Start with the [handoff](../HANDOFF.md) for saved models and results. This guide explains how to rerun the study. The earlier 32-layer pilot uses different commands and checkpoints.

## What the model learns

One example is a written description paired with one adapter file. A description might specify a red cube, a tray to its right and a wrist camera. Only the description goes into the weight generator. The short command, recorded action sequence and camera profile are separate. The [two source lists](corpus.md) group the policies by task and pin their model and dataset revisions. Group names organize the study. They are not extra inputs.

1. The text part of [Google EmbeddingGemma 2](https://huggingface.co/google/embeddinggemma-2) reads the description. The frozen model returns one 768-number vector. Each batch pads to its longest input. The limit is 8,192 tokens including the prefix and markers. Over-limit inputs raise an error. The earlier 48-example [long-input check](../.runs/quad-so101/all-known/long.json) changed the final words of 303- and 306-token descriptions and measured changes in all 37 matrix updates. This confirms the suffix reaches the generator. It does not test whether the arm follows it.
2. The trainer reads the actual LoRA changes. For each projection they are a matrix product `B @ A`. Different pairs can express the same product. The code balances the two factors, then rotates both together to align training examples without changing their product. It derives a set of directions for each layer and one for the full plan using training rows only. The default number of coordinates equals the number of training adapters. That choice favors faithful reproduction and leaves a large output matrix in the checkpoint.
3. The first stage learns to recover the clean plan from the description and a plan corrupted by noise. At inference it starts with seeded Gaussian noise and takes eight deterministic denoising steps. The second stage is a recurrent network. It reads the plan, the layer position and its previous prediction. The 37 steps cover query and value in 16 action blocks, then state, action input, two time projections and action output. Each step's coordinates expand to two rank-16 matrices. The output contains all 74 tensors plus the base revision, layer order, shapes and ranks.
4. The first part of training fits both stages on clean plan targets. Joint training runs the entire sequence from text and penalizes the difference in matrix products on a rotating subset of layers, plus one quarter of the coordinate loss. [The log](../.runs/quad-so101/varied-run/epochs.jsonl) records a nonzero gradient in each stage. Finally, a least-squares correction to each output head fits the training descriptions at seed 17, using the previous corrected predictions. Near-perfect recovery of these examples is expected. It says little about a new task.

The implementation uses PyTorch. The [Diffusers sampler](https://github.com/huggingface/diffusers/blob/main/src/diffusers/schedulers/scheduling_ddim.py) provides a reference for deterministic diffusion sampling. The [PEFT merge guide](https://huggingface.co/docs/peft/main/en/developer_guides/model_merging) describes ways to combine low-rank weights. For this study the sampler operates on short vectors. The code fits and scores actual matrix changes, avoiding meaningless comparisons between equivalent factorizations. [Weight representation](../weight_space_decoder/layer_generator.py) · [Training](../weight_space_decoder/study.py) · [Matrix operations](../weight_space_decoder/calibration.py)

## Rebuild the public evaluation

Run from the project root, choosing a new working directory. The generator uses a different Transformers version from LeRobot. The first environment needs the pinned Google model. The second needs the SmolVLA base and its tokenizer and config. The local checkout already has both. For a new machine use the [policy environment instructions](policy.md#environment) as well as the following setup.

```sh
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e .
```

The following commands show the equivalent training sequence in one directory. On Quadrillion we transferred the prepared weights and schema, checked the hashes, trained on CPU and brought the learned checkpoints back. We rebuilt the large output matrices locally from the original hashed inputs. The [hosted launch files](../.runs/quad-so101-submit/) record the original filesystem layout. The model code checks the manifest, training file hashes and weight transform when assembling a checkpoint. Use the same prepared files for assembly. Different machines can choose different signs for equivalent matrix factors.

```sh
G=.venv/bin/python
R=.runs/reproduction
mkdir "$R"
OMP_NUM_THREADS=1 "$G" -m weight_space_decoder.corpus examples/grouped.jsonl "$R/data"
OMP_NUM_THREADS=1 "$G" -m weight_space_decoder.corpus examples/grouped-extra.jsonl "$R/extra"
"$G" -m weight_space_decoder.study train "$R/data" "$R/aligned"
"$G" -m weight_space_decoder.study train "$R/data" "$R/unaligned" --unaligned
"$G" -m weight_space_decoder.study train "$R/data" "$R/compact" --width 16
"$G" -m weight_space_decoder.benchmark select "$R/data" "$R/public" \
  "$R/aligned" "$R/unaligned" "$R/compact"
"$G" -m weight_space_decoder.benchmark evaluate "$R/data" "$R/public"
"$G" -m weight_space_decoder.transfer "$R/data" "$R/public" "$R/transfer" "$R/extra"
```

The first 31 adapters teach the generator. Five validation adapters select the checkpoint and how strongly to scale unfamiliar predictions. We fit on four validation tasks at a time and score the fifth. Models must have less than 0.05 training error to compete. The width-16 version missed this threshold with 0.433 after refinement. Within 0.001 of the best validation score, prefer a refined model. The [selection file](../.runs/quad-so101/public/selection.json) records the chosen generator's hash. The six test adapters enter scoring only after selection. For the follow-up blend the six become development data alongside the five validation examples. The blend fits two nonnegative scales per layer for the generated matrix and a weighted training average. Only the four additional examples are independent of that fit.

To generate without known-description matching, use the public checkpoint. This works with arbitrary text, including tasks the model cannot perform.

```sh
"$G" -m weight_space_decoder.study generate .runs/quad-so101/public/generator.pt \
  --description 'A wrist-camera policy for moving a red cube to a tray on the right.' \
  --output "$R/new-policy.safetensors"
```

## Teach the two simulated skills

The simulated scene does not match the public demonstrations. The [scripted control](../weight_space_decoder/so101.py) supplies 150 training targets. The hold version stays at target 64. The place version carries the cube right and opens the gripper. Both use the same command. The arm starts in 13 configurations including the centered one. Eight sampled noise inputs per configuration give the action expert practice with different noise.

The collector runs the public purple-cube policy on the wrist views and measured states. With one action denoising step, the change needed in the six output rows can be fitted by regularized least squares. The collector saves the two small matrices needed to solve that problem per task. Quadrillion fitted that final projection, left the other 36 projections from the public policy intact, and trained the two-stage weight generator on those new examples alongside public ones. The controller at test time sees the actual wrist image and measured state. It does not receive the demonstration, object coordinates or the score.

```sh
P=.runs/policy-env/bin/python
export PYTHONPATH=".:.runs/policy-eval-mujoco"
"$P" -m weight_space_decoder.sim_skills collect "$R/data" examples/simulation-profile.json "$R/observations" --varied
"$G" -m weight_space_decoder.sim_skills prepare "$R/data" "$R/observations" "$R/varied-data"
"$G" -m weight_space_decoder.study train "$R/varied-data" "$R/varied-run"
"$G" -m weight_space_decoder.study assemble "$R/varied-run/refined.pt" "$R/varied-data" "$R/varied-run/generator.pt"
SO101_GENERATOR="$R/varied-run/generator.pt" POLICY_PYTHON="$P" bash examples/run-so101.sh hold "$R/hold"
```

For a fresh installation set `P=.runs/policy-runtime/bin/python` after installing LeRobot and MuJoCo. The runner uses the stock LeRobot policy with each adapter merged once. It reads new observations three times and averages eight single-step predictions per observation. The noise is fixed. Changing those choices can change contact and placement.

## Refit all known examples after evaluation

```sh
"$G" -m weight_space_decoder.catalog "$R/data" "$R/extra" "$R/varied-data" "$R/catalog"
"$G" -m weight_space_decoder.study train "$R/catalog" "$R/deploy" --all-known --warm 1300 --joint 500
"$G" -m weight_space_decoder.study assemble "$R/deploy/refined.pt" "$R/catalog" "$R/deploy/generator.pt"
"$G" -m weight_space_decoder.plan_prior "$R/deploy/refined.pt" "$R/deploy/prior.pt"
"$G" -m weight_space_decoder.study assemble "$R/deploy/prior.pt" "$R/catalog" "$R/deploy/empirical.pt"
for model in generator empirical; do
  "$G" -m weight_space_decoder.language_eval "$R/catalog" "$R/deploy/$model.pt" "$R/deploy/$model" \
    examples/reworded.json examples/blind-descriptions.json
done
```

The alternate planner restricts clean predictions to mixtures of its 48 learned plans. In either version `--match-known` asks the text encoder to choose the closest stored description by cosine similarity first. The generator then processes the chosen vector. It always picks a candidate, even if the input is unrelated. Inspect the reported choice. The runner stops before simulation for any selection outside the two supported simulated skills.

## Export and reload smaller controllers

For the two checked adapters, the matching merged controllers are already in [hold](../.runs/policy-size/hold/) and [place](../.runs/policy-size/place/). For a fresh export, use the policy environment.

```sh
"$P" -m weight_space_decoder.specialist export .runs/quad-so101/checked-place/adapter.safetensors "$R/place-compact"
"$P" -m weight_space_decoder.specialist run "$R/place-compact" "$R/place-targets.json"
"$P" -m weight_space_decoder.so101 replay "$R/place-targets.json" --output "$R/place-replay.json"
```

The exporter removes the unused next-word predictor and keeps only eight embedding rows for the saved command, padding and required markers. It stores a 32-bit tensor in 16 bits only if restoring it gives exactly the original values. The loader uses the saved config, profile and weights with the LeRobot architecture and cached tokenizer and vision-language config. It builds that architecture before trimming it, so the reported reduction is in weight-file size and final parameter storage. Peak memory and inference speed are separate measurements. Keep the ordinary adapter for other commands.

## Checks

```sh
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 PYTHONPATH=.runs/policy-eval-mujoco \
  .venv/bin/python -m unittest discover -s tests -v
```

See the [simulation verification](../.runs/so101/final-test/README.md) to regenerate each trajectory and the [recorded-action guide](policy.md) for the public comparisons. The [simulator guide](so101.md) defines the output format. No command contacts a physical arm.

## Standard Hugging Face adapter files

The runner accepts the single SafeTensors file from the generator. The additional export writes the two files expected by PEFT. Each original source scale has already been applied, so the exported `lora_alpha / r` is one. The base revision and all target modules are explicit.

```sh
"$G" -m weight_space_decoder.export_peft .runs/quad-so101/checked-place/adapter.safetensors "$R/place-peft"
export PYTHONPATH=.:.runs/peft-test:.runs/policy-eval-mujoco
"$P" examples/check-peft.py "$R/place-peft" .runs/quad-so101/checked-place/targets.json "$R/place-checked.json"
```

The second command uses PEFT 0.19.1 in the policy environment. For a new environment, install it with `uv pip install --python "$P" 'peft==0.19.1'`. The [example](../examples/check-peft.py) checks every loaded tensor. It promotes the 37 target layers to 32 bits before merging and then restores each original type. This keeps rounding in the same place as the simulation runner. Both unmodified PEFT merges completed their center tasks but their target angles differed by up to 0.034 and 0.071 radians. PEFT's offline vocabulary check issued a warning. The adapter leaves the vocabulary untouched.
