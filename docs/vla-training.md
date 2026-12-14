# Per-turn VLA training

[Current individual results](../milestones/generated-vla/results.md) separate actual task completion from errors on recordings.

The generator takes a description such as “I want an arm that can put two cubes on matching pads.” It writes one complete policy before a table is chosen. The policy sees the scene camera, wrist camera, a system prompt and the current instruction. It predicts the next six absolute joint angles. The simulator applies joint limits, runs 1/30 second of physics and returns fresh images. The policy maintains its own neural memory. Every new trial starts with empty memory.

This research stays under `.runs/vla/`. Keep the beta, earlier checkpoints and the [original handoff](vla-training-handoff.md) for reference. The handoff's separate SmolVLA image and MiniLM text features are incompatible with this run.

## Shared input model

The frozen [TinyCLIP checkpoint](https://huggingface.co/wkcn/TinyCLIP-ViT-8M-16-Text-3M-YFCC15M/tree/a2a8c6eaa2549ad66eb7c31b85022bf58273a26c) has 23,446,017 parameters including its vocabulary. Both the weight generator and the policy use its 512-value text representation. The generator never sees the cameras. The policy receives an eight-by-eight grid per camera from the same checkpoint. For 128-pixel images, TinyCLIP interpolates its patch positions. A fixed projection learned from 120 training starts reduces each patch from 256 to 32 values. The policy file includes the projection, encoder identity, six-joint order, units, layer order and all 65,838 trainable values.

Download the shared model once with `.venv/bin/python -m weight_space_decoder.vla_encoder`. The following commands use the existing offline simulator and training archives. Use separate output paths for new experiments so earlier evidence remains available.

```sh
export PYTHONPATH=.:.runs/policy-eval-mujoco HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
P=.venv/bin/python
```

## 1. Individual policies

Re-render both cameras before each demonstration action, keeping the action array from the original archives. The first 15 behaviors use the six columns of `y` in `.runs/general/data` for training. Box layouts use the matching box teacher. Only the offline demonstration code uses a solver. Ignore the original numeric scene descriptions, joint readings and old controller inputs. The first training pass uses 32 sequences and eight separate recordings for validation per skill. These are starting samples from the archive. A validation plateau on recorded frames cannot establish that a policy works in simulation.

```sh
"$P" -m weight_space_decoder.vla_cache --dense --groups hold --count 32 --batch 48
"$P" -m weight_space_decoder.vla_cache --dense --groups hold --split guard --start 15000 --count 8 --batch 48
"$P" -m weight_space_decoder.vla_train --groups hold
"$P" -m weight_space_decoder.vla_validate --groups hold
```

The pad sorting runs use 16 generic training layouts, eight more with both orders, four generic validation layouts and two more with both orders. This pairs identical starting images with opposite commands. The scorer uses measured lift order for explicit instructions. Generic requests accept any correct order.

```sh
"$P" -m weight_space_decoder.vla_cache --dense --groups sort sort_three --count 16
"$P" -m weight_space_decoder.vla_cache --dense --groups sort sort_three --paired --start 16 --count 8
"$P" -m weight_space_decoder.vla_cache --dense --groups sort sort_three --split guard --start 15000 --count 4
"$P" -m weight_space_decoder.vla_cache --dense --groups sort sort_three --paired --split guard --start 15004 --count 2
```

The individual trainer shuffles episodes and varies the system and control instructions. It preserves turn order, clears memory between recordings and saves the lowest validation mean squared joint error. After 15 epochs without a 0.3% improvement it restores the best weights and divides the learning rate by four. Two reductions followed by another stall end the fit. An explicit pause before that point cannot qualify a policy.

Simulation uses the same saved bytes for at least five new validation layouts starting at 230000. The first screen follows the [earlier individual-policy rule](full-policy-training.md) of at least four successes per five starts. Hashes must agree between training, simulation and the saved file. The generator requires all 16 policies to pass. Keep the unmodified simulation measurements, including failures.

When the arm follows its own position instead of the object, collect recovery examples with `"$P" -m weight_space_decoder.vla_recovery`. On training layouts 32–63 this adds opposite disturbances to the first 24 applied demonstration commands while retaining the original desired angles as labels. Each record contains 48 consecutive observations. The trainer includes only episodes where the full demonstration still succeeds. The disturbances never run in evaluation. Fit into a different directory with `--output .runs/vla/recovery` and check with `--teachers .runs/vla/recovery`.

### Broad tasks and individual settings

The agreed training set has 608 individual VLAs. Sixteen learn across randomized tables. The other 592 learn one documented setting each, such as putting a blue cube in the gray box on the left. The two collections share the same policy, frozen encoder and schema. The 592 come from 144 original tasks and 448 later tasks. They cover 13 of the 16 families. Ball rolling, three-cube pad sorting and matching items to boxes have broad policies only.

Run `"$P" -m weight_space_decoder.vla_archive_train` to cycle through families, or supply `--ids synth-blue-cube-gray-box-left-plain` to check one. The current run uses two workers, with the second also filling in the stronger motion fits on earlier settings. Workers using the same output directory now lock each setting while collecting, training and checking its fits. Another worker skips that setting until the lock is released. The collector rebuilds each table from the original task and seed and captures both views before each recorded action. Two-pad sorting joins both segments in time. The trainer sees the same clean task instructions as the broad runs, with explicit color order for the two-pad task. It receives no geometry, arm state or original controller.

The first 40 of each setting’s 50 demonstrations train the network. The last 10 guide convergence. Five new starts check completion on that same setting. Passing requires four successes and a matching file digest. A specialist passing these checks establishes repeatability near its own setting. Broader transfer needs separate trials. The work directory `.runs/vla/archive/` keeps the training logs, weights, demonstration IDs and physical results. Intermediate views are temporary because the full collection would take about 81 GB before overhead. All the original labels and seeds remain available.

For each specialist the first fit penalizes errors in joint positions and their changes. If it misses the physical threshold, a second fit in `archive/position/` uses joint positions alone. A third attempt in `archive/steady/` increases the penalty on movement errors from 8 to 64 if both earlier attempts fail. All three use the same split and initialization. Each runs to its own plateau. The first passing file with its evidence goes under `archive/selected/`. This screen uses the same five starts across retries. Reserve separate starts for the final comparison.

The local run uses `.runs/vla/resume/confirm-queue.py` to recheck each qualifying specialist on ten more starts. These start after its five screening seeds. The checker verifies the policy file, simulator outcomes and seed separation, then saves the ten rows to `.runs/vla/archive/confirmation/<id>.json`. Counts in `.runs/vla/resume/confirm-queue.log` cover passing settings only. These are extra development measurements. They do not replace the comparison after the generator is frozen.

`"$P" -m weight_space_decoder.vla_hold_train --group box` tests a second command on the same table. The existing demonstrator lifts a cube, then either holds on or completes the transfer. Each pair keeps the first 62 actions and observations identical. Only successful pairs enter this experiment. `vla_hold_eval` tests both instructions from the start and both changes of mind at turn 25 on five new tables. All four trials on a table use the same model, physical layout and camera setup. It scores actual holds and completed placements. Run the same training command with `--add-lifts` after the paired run to include the successful broad lift demonstrations and corrections. Both passes use the original paired validation set. The extra fit and its independent command-switch evidence go under `two_goals/with_lifts/`.

The box correction study uses `vla_hold_train.add_redirects` on the paired training pickups. Each replay follows the other command for twelve turns after the two goals diverge, then attempts the requested goal. Only successful corrections enter training. The cached observations stop immediately before the first correcting action. The new labels come from the requested demonstration, while the synchronized inputs come from the path actually taken. These assisted outcomes measure data collection only. No demonstration is available during a scored trial.

To reproduce the strongest two-goal fit, complete the broad corrections first. Run `"$P" -m weight_space_decoder.vla_hold_train --group box --paired-fit`. This uses one initialization, with both instructions, their switches, prior pickup corrections and wrong-goal examples from the first epoch. It weights errors in the changes between successive joint targets by 64. The saved policy, original score and live instruction changes stay together in `.runs/vla/two_goals/redirect/fresh/`. The same command accepts bowl, food, target and screwdriver. The placement and hold requests use the same table. In the two switch conditions only the current instruction changes after 25 turns.

The follow-up experiment in `.runs/vla/two_goals/redirect/language` uses `vla_train.train` with `vary_live=True`. It continues the two-goal box weights with 31 commands for placing and 29 for holding. Each goal uses its original wording and two reserved variants across the validation examples. Separate the phrasing of these per-turn commands from the 32 capability descriptions used later to train the generator. Neither step trains on the final generation requests. The comparison in `redirect/instruction/` uses the same new phrases with `--instruction-only`. It updates only the VLA layer that reads the task. Both versions still train on demonstrated movements and save every tensor for the same VLA.

Repeat a paired experiment with `--switch-commands` to practice changed instructions during the pickup. This uses the already recorded pairs. Half the time, the training example begins with the other instruction and switches to the final goal at a random turn while both recordings are still identical. The trainer verifies both the images and the movement labels during the shared part. At runtime the model sees only the current images and language. This experiment adds no decision logic to the live model.

Use `--group bowl --setting synth-orange-cube-blue-bowl-right-plain` for the archived orange cube experiment. The paired research fits stay separate from the 608 candidates. Trial counts for each command are independent from paired successes, where the model must accomplish both goals on the same table.

On mixed lengths use `--frame-balanced` in `vla_train` to weight each observed turn equally within an update. This reduces the influence of short approach clips. Compare its physical results independently before choosing a fit.

Use `vla_stage1 --refine-failed` once the first fits and approach corrections are complete. For a failed behavior it mixes clips by real frame count. If that fit still fails the simulation check, use the highest-performing previous fit on the same starts to collect new offline examples through contact and placement. Each 150-turn movement includes three brief periods where the neural policy acts. The remaining turns follow the archived actions for supervision. The trainer only uses successfully recovered episodes. The separate trial code runs the neural policy alone throughout.

If the previous rounds still fail, `"$P" -m weight_space_decoder.vla_expand --groups drawer` keeps the earlier recordings and adds 64 full training examples. Other groups can be requested in order. The first extra index is 128, or 192 for the ball task which already used more examples. Pad tasks include both generic and opposite-order pairs. Placement tasks also include successful training examples from the broad lift run. The validation tables and inputs are unchanged. The fit runs to a plateau and must pass the same physical checks. Its separate work directory is `.runs/vla/diverse/`.

If the first expansion still fails, `vla_expand --groups sort --extended` fills in clean training sequences alongside the earlier corrections. It uses one family at a time with up to 512 training starts. The two pad sets use their full 256 and 192 starts, including the already recorded opposite orders. The temporary camera files are removed when fitting finishes. The original archives, validation views, fitted tensors, scores and logs remain available.

To test further training of the same policy, use `vla_train --resume-from` with the original teacher directory, fresh output directory, and new recordings. The trainer verifies the earlier policy identity, file hash and frozen projection. Epoch zero competes on the same validation examples. Both the original and continued weights remain available for matched simulations. The first independently verified file for a behavior stays in the selected directory. A later qualifying file remains in its experiment folder.

For a related-task experiment, run `"$P" -m weight_space_decoder.vla_train --groups bowl --extra-groups box hold --frame-balanced --motion-weight 8 --output .runs/vla/transfer`. This trains a bowl policy with additional pickup practice. Each related demonstration keeps its own instruction. Only bowl examples supply the validation error and only bowl tasks count in its simulation score.

For the separate two-pad training comparison use `--groups sort --root .runs/vla/diverse/dense --motion-weight 8 --label-pad-order --output .runs/vla/order`. The demonstration texts describe the true color order. The generic request is also used on clips that already move from lower to higher shoulder angles at pickup. This avoids opposing labels under the same words. No commands in the archive are changed. Validation examples, the simulator, the live instruction and the policy remain unchanged.

After the overnight expansion six behaviors still needed work. The local runner `.runs/vla/resume/repractice.py` starts from these six converged policies. One worker covers rotation, tool use and the two pad sorting tasks. The other covers pushing and box sorting. Each uses 64 training layouts. During data collection the policy moves for four turns in each 50-turn segment of the original demonstration. The recorded movements teach it how to recover. Only successful examples enter training. Pushing and box sorting also get 512 more full demonstrations each, using training indices 512 through 1023. No validation or final layouts are used as training examples.

Each fit continues the earlier weights with the original validation starts. If the fit falls below four completions in five unassisted simulations, the worker trains again from the shared initialization on the new data with a smaller penalty on changes in joint targets. Both fits use the same stopping rule. Read `.runs/vla/resume/practice.log` and `practice-more.log` for collection and training progress. The weight files and unassisted scores go under `.runs/vla/practice/`. Assisted completions do not count toward the simulation score.

The local follow-up `.runs/vla/resume/combined.py` restores the complete earlier recording set for each remaining behavior. The practice runs used a smaller subset of those recordings with new corrections. Before fitting, the follow-up verifies that all recording filenames from both training reports are present. The per-turn model and validation split stay the same. Separate reports go under `.runs/vla/combined/`. The log is `.runs/vla/resume/combined.log`.

## 2. Reconstruct policy weights

The first passing policies remain in `.runs/vla/selected/`. The generator training set in `.runs/vla/fit-teachers/` includes the instruction-tuned box policy, the paired screwdriver policy and the larger drawer fit. The drawer fit reached 8/10 on additional layouts, up from 7/10. The revised screwdriver file reached 9/10 on the same extra starts where the first file scored 5/10. It gained five successes and lost one. The earlier set is in `.runs/vla/fit-teachers-before-screwdriver/`. The first box file placed the cube on 7 of 10 extra layouts and its replacement on 9 of 10. The instruction-tuned file scored 39/40 across ten tables and four familiar commands or switches. The earlier paired file is also preserved under `.runs/vla/fit-teachers-paired/`. Once the first set is complete the runner fills the remaining entries with `"$P" -m weight_space_decoder.vla_validate --assemble .runs/vla/selected --teachers .runs/vla/fit-teachers`. This preserves the earlier files and rechecks every selected policy.

`"$P" -m weight_space_decoder.vla_fit --teachers .runs/vla/fit-teachers --archive .runs/vla/archive/selected --device mps` starts from the verified expanded 592-policy checkpoint. The generator has 100,454,310 trainable parameters. It reuses 76,660,920 values, initializes 23,793,390 for the new text input and policy outputs, and excludes the shared frozen encoder. Eight diffusion steps refine a 32-value plan. A recurrent decoder writes eight successive layers and takes a learned summary of each prediction into the next step. Each output uses two linear projections to stay within the parameter budget. All 18 trainable policy tensors are written.

Complete the 16 broad fits and 592 individual setting fits before training the generator. When using the archive, the generator waits for a passing file or evidence of all three unsuccessful fits for each setting. It stops on an incomplete result. The report includes the hashes and physical success counts of all three fits for every excluded setting. Only independent simulation successes count for admission. Each epoch shuffles every policy paired with all 32 of its training descriptions. Four other descriptions per policy guide stopping, with two learning rate reductions and a final stall. Six more per policy remain for the final comparison. Score reconstructed weights separately from physical outcomes. The generator can export standalone files with the teacher directory unavailable.

## 3. Improve the generator and check for regressions

`"$P" -m weight_space_decoder.vla_climb climb` compares 12 changes per group on eight matched training layouts per behavior per change. The first 15 behaviors form five trios. The box sorter is the final group. Success earns a positive reward. Failures earn a negative reward even when the arm made partial progress. Each side writes one policy per prompt before scene selection and reuses its bytes. The first check rejects lost successes and requires average improvement in the active group.

Every group triggers 16 separate validation starts for each of all 16 behaviors. Roll back any lost success or drop in any behavior's mean reward. A second set of 64 starts per behavior compares each full sweep to the previous retained model and the supervised starting point. This larger check addresses the late losses seen in the [beta](general-beta.md). After each stalled sweep halve the change size. Three consecutive sweeps without a new success or a mean gain above 0.000001 finish the search. A sweep limit pauses the run.

After freezing, `"$P" -m weight_space_decoder.vla_climb test --teachers .runs/vla/fit-teachers` compares familiar and six unseen requests per behavior on fresh layouts. The generator tests finish before the program opens the individual policies. Each original policy runs once per test layout, with the same instruction and system prompt used for all seven requests. The separate `individual-comparison.json` compares the original with both the supervised and hill-climbed files. `"$P" -m weight_space_decoder.vla_fit --teachers .runs/vla/fit-teachers --score-rollouts .runs/vla/climb/test-220000-64` measures the saved files' weight errors. Run `vla_evaluate` on the same exports with `--split test --manifest .runs/beta-extrapolation/manifest.jsonl` for the stored range shifts. Separately use `--interventions` for swapped or hidden cameras, changed commands and moved props. A changed joint angle establishes sensitivity only. Check actual completion and pickup order. The simulator supplies the correct family in these experiments, so they do not measure the app's scene selection.

## Recovery runs and evidence

The second correction pass lets the partially trained network choose the first 23 actions on new training layouts. After that, the demonstration supplies the remaining actions. The collector pairs each of the first 66 camera observations with the desired action from that training archive. It includes a clip for training only if the full assisted demonstration succeeds. This uses the idea of learning from the policy's mistakes, as in [LeRobot's correction data collection](https://github.com/huggingface/lerobot/blob/main/docs/source/hil_data_collection.mdx). Here the intervention comes from the recorded demonstrations. All reported policy trials run the neural network alone.

```sh
"$P" -m weight_space_decoder.vla_rollin --policy .runs/vla/recovery/hold.safetensors \
  --group hold --start 64 --count 32 --prefix 23 --length 66
"$P" -m weight_space_decoder.vla_train --groups hold --output .runs/vla/correction
"$P" -m weight_space_decoder.vla_validate --teachers .runs/vla/correction --groups hold
```

For the other behaviors replace `hold` with the behavior name, including `--group` on `vla_recovery`. Preserve the first pass by training it before adding these clips. The initial demonstrations, disturbed demonstrations and model-started demonstrations occupy distinct indices. The pad examples specify one of two opposite pickup orders. Recovery clips apply only to the first approach, so later transfers still rely on full demonstrations.

After the final comparison, run `"$P" -m weight_space_decoder.vla_selection .runs/vla/climb/test-220000-64` to measure which scene family the existing desktop index matches for each tested description. This comparison is separate from the neural model and uses the desktop's original text search. Lookup results never reach the generator or VLA. No deployment is part of this training run.

## Continue this run

During the current run, `.runs/vla/resume/later.py` waits for the 16 verified broad models and all 592 specialist decisions. It starts the supervised fit only after the records are present. The trainer verifies the actual fits and scores before using them. Then the local process runs hill climbing, evaluations and saved-file comparisons in sequence. Its output is `.runs/vla/resume/later.log`. It has no release or deployment step. This is local run state. Inspect running commands before restarting any job.


`"$P" -m weight_space_decoder.vla_stage1` runs the individual training sequence above for all 16 behaviors, skipping completed recordings and fits. The current parallel run uses the same steps in separate collector, first-fit and retry processes. Avoid starting a second copy on the same files. To resume a stopped run, first inspect the most recent logs under `.runs/vla/resume/`. The per-group logs, weights and simulation reports are under `teachers/`, `recovery/` and `correction/` within `.runs/vla/`. A fit interrupted mid-epoch restarts from its common initialization. The collection skips completed episodes.

Assemble the passing results with `"$P" -m weight_space_decoder.vla_validate --assemble .runs/vla/teachers .runs/vla/recovery .runs/vla/correction --teachers .runs/vla/selected`. This rechecks the reported seeds, source split, completed fitting and hashes. The first passing file for each skill is retained in this separate directory. A partial set does not get a verified manifest. For this multi-pass run, use the separately reviewed folder `.runs/vla/fit-teachers` for both `vla_fit` commands. `--motion-weight 8` on `vla_train` is a separate experiment which penalizes error in the change between consecutive predicted joint targets. It does not alter the policy or runtime. A follow-up run in `steady/` uses a weight of 64 and the same checks. The starting examples for drawer and pull come from `diverse/dense/`.

The explicit development setting `WSD_GENERATOR=vla` reads only `.runs/vla/climb/best.pt`. It fails if the file is missing. Its system prompt and instruction can be set via `WSD_VLA_SYSTEM` and `WSD_VLA_INSTRUCTION`, and are saved with the run. The default instruction is the original request. The desktop matches a simulator scene after saving the complete VLA. Replaying an existing VLA loads its saved weights and words. The normal desktop launch still selects the beta.

## Final comparisons

Use `"$P" -m weight_space_decoder.vla_description_test` once the generator is frozen. This keeps the live command and scene fixed while comparing the intended capability request with a different one. It measures how much the description used to generate the weights affects success.

`"$P" -m weight_space_decoder.vla_archive_test --count 5` compares each accepted specialist against its generated versions using a familiar request and six reserved descriptions. The same files run across five new starts. The program saves numerical weight errors separately. To split the runs, set `--shards` and use a distinct zero-based `--shard` number in each run.
