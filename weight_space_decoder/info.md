# Python source

The [beta](../docs/general-beta.md) uses general_generator for text input, general_policy for generated weights and repeated movement, general_observation for live simulator geometry, and general_motor for motion features. general_data and general_layouts build demonstration and validation scenes. general_climb checks earlier skills after each group. general_refine trains on noisy internal codes. general_evaluate replays saved files on fresh layouts.

[Reusable visual sorting](../docs/general-sorting.md) uses `sorting_generator` to write a complete policy, `sorting_policy` to choose successive pickups from RGB and joint readings, and `sorting_climb` to compare proposed generator updates using MuJoCo. The desktop uses `skill_ball` for rolling spheres and `probe_three` for three cubes on pads. Existing seven-behavior training seeds stay unchanged.

[The 103M development app](../app/info.md#try-the-103m-development-model) uses `desktop.generate` with `WSD_GENERATOR=103m` to call `paraphrase_generator`. It saves the policy before looking up the raw request in `desktop_research_scenes`. Rebuild `.runs/desktop-scenes/research-v2.pt` from the project root with `HF_HUB_OFFLINE=1 .venv/bin/python -m weight_space_decoder.desktop_research_scenes`. The first lookup also builds it when missing. This needs the existing scene catalog, `.runs/weightgen/text/augmented.pt`, `.runs/language263/train.pt` and the cached MiniLM encoder. Later lookups read only the index and encoder. The simulator uses the recorded task to reconstruct the scene and runs every movement from the saved policy.

[Simulation tests](../docs/generated-movement-tests.md) use `probe_eval` to export weights from each request, verify the files and run the arm. `probe_original` reconstructs the earlier benchmark. `probe_sort`, `probe_stack`, `probe_pull` and `probe_rotate` pair familiar and new tasks. `probe_three` tests three successive pickups in one scene.

[Training on varied descriptions](../docs/description-training.md) uses `language_data` and four task-specific description modules to build separate prompt sets. `paraphrase_generator` trains the language model, combines word scores and exports weights. `paraphrase_eval` runs both generators on matched starts and records the rewritten request.

[Targeted retraining](../docs/targeted-retraining.md) uses `retry_original`, `retry_demos` and `retry_prompts` for the per-task split. `retry_generator` fits the shared update. `retry_validation` checks tuning examples. `retry_eval` compares the frozen generators on fresh starts and tests alternate wording. Export through `expanded_generator`.

The [expanded generator](../docs/expanded-generator.md) uses `expanded_skills`, `expanded_tune`, `expanded_prompts` and `expanded_align` to prepare data for `expanded_inputs`. Run `expanded_train` and `expanded_reward` in order. Use `expanded_eval` for the paired benchmark, `expanded_trials` for physical success and rewards, and `expanded_generator` to export a one- or two-part policy.

[Seven new behaviors](../docs/skill-training.md) use `skill_scene` and seven task modules. `skill_collect` records successful demonstrations, `skill_train` fits one policy per setup, `skill_eval` runs new starts and `skill_audit` checks every result. `skill_control` replays a fixed demonstration on the same starts to measure how much training helps.

[The 100M experiment](../docs/hybrid-training.md) uses hybrid_text and hybrid_inputs for training data. hybrid_plan and hybrid_decoder implement diffusion and sequential writing. hybrid_generator exports a standalone policy. hybrid_train learns from weights and commands, hybrid_reward learns from simulation, and hybrid_evaluate checks separate layouts.

## Generate complete movement weights

[Training and results](../docs/movement-generation.md) covers the generator used by the v0.3.0 app. For inference, movement_generator.py turns the text into a complete policy. generated_movement.py reads that file and predicts both parts of the movement and the second wrist correction.

movement_data.py, movement_text.py and movement_phrasing.py prepare training inputs. movement_specialists.py fits individual policies. movement_train.py trains the generator on weights and on the resulting joint actions. movement_feedback_data.py and movement_feedback.py add the correction layer. movement_reward.py learns from paired runs, movement_trials.py executes the physics and movement_benchmark.py compares policies on identical starts.

## Mac app

[install_models.py](install_models.py) downloads and verifies the movement weights and scene lists for [the Mac app](../app/info.md). The app uses `.runs/weightgen/generator.pt` to generate a complete policy from one sentence embedding.

`desktop_catalog.py` lists 33 original settings and 240 from the expanded study. `desktop_original.py` and `desktop_expanded.py` describe the surface, object, destination and intended action. [desktop_environments.py](desktop_environments.py) builds the layouts in `.runs/desktop-scenes/` and ranks descriptions and shorter examples by cosine similarity to the request. Only the simulation reads the matched layout. `desktop_props.py` adds scenery. Each preview has one movable object. `desktop_scene.py` contains the earlier parser used in tests.

[generated_movement.py](generated_movement.py) runs all 21 tensors saved for the request. Six joint angles and the first wrist image guide the 150 commands. A second view after command 88 refines the shoulder turn. [movement.py](movement.py) still supports the older v0.2.0 file format.

[desktop.py](desktop.py) runs the exported model in MuJoCo. It keeps the last target for 300 more steps and records the measured arm and object positions. The `check-saved` command verifies a download against the original run and repeats that simulation in a fresh folder. Older v3 LoRAs use a separate SmolVLA replay path.

## SmolVLA research

`adapters.py` defines the ordered layer schema, weight token layout, singular value decomposition and update loss. `data.py` reads split manifests. `smolvla.py` imports standard PEFT checkpoints and exports a regular LeRobot policy. `text.py` encodes each description with the text model pinned in the checkpoint. `models.py` defines the planner and causal decoder. `training.py` runs warm-up, calls joint training, evaluates models and generates adapters. `joint.py` propagates adapter reconstruction error through both networks and retains the best checkpoint until validation loss rises. `cli.py` exposes these commands.

`rollout.py` generates an entire adapter from text and sampled noise while preserving its gradient. `text_training.py` trains on the error in the completed adapter and stops at the first increase in held-out prompt-only error.

The dataset selects capability descriptions for the public pilot and exposes the selected field to every trainer. The prompt-only trainer also logs a fixed-seed score over training examples before training and after every epoch.

The full-generation trainer can append command hints to progressively fewer training descriptions, scale both learning rates and save separate best and final weights after a fixed number of epochs.

`text.py` pads descriptions to the longest one in each batch and reports an error if one exceeds the encoder’s capacity. During warm-up, `training.py` stores each description’s real token vectors and pads them when assembling a planner batch.

The encoder refit restores the existing compressor and decoder, replaces the planner’s text projection and trains both heads against the original adapters. Full-generation training accepts an exact epoch count using plain capability descriptions.

`pretraining.py` runs weight reconstruction followed by diffusion training on frozen compact plans. It selects one pooled sentence vector per policy description. `sanity.py` runs the same training and generation path offline with a miniature Gemma encoder and synthetic state dictionaries, then verifies a merged forward pass.

For the 37-layer SO-101 study, `corpus.py` verifies and prepares public factors. `layer_generator.py` fits training-only weight coordinates, diffuses a continuous plan and decodes one factor pair per step. `study.py` trains and assembles that generator. `so101.py` runs a simulated arm. `policy.py` converts images and joint observations into radians. `sim_fit.py` fits the last layer on a simulated trajectory and `sim_study.py` adds it to a separate training set.

`calibration.py` measures actual matrix changes in double precision. `benchmark.py` selects a model on validation descriptions, saves its checksum before testing, and compares predictions with controls. `sim_skills.py` fits two final-layer updates using different movement examples for the same instruction.

`catalog.py` creates a training-only copy of the complete list. `plan_prior.py` fits a second planner that mixes known plans. `language_eval.py` checks whether the same tasks can be expressed in new words. `transfer.py` evaluates a blend of the generator and an average adapter on a second set of public tasks.

`policy_eval.py` scores radian targets against recorded actions. `specialist.py` saves and reloads merged controllers that keep only the tokens used by one fixed command. See [the training guide](../docs/so101-training.md).

`export_peft.py` converts the generated file into an adapter config and SafeTensors file for Hugging Face PEFT without changing the effective scale.

The [earlier v3 demo](../DEMO.md#earlier-v3-demonstration) uses direct.py to encode weight changes, diffuse a plan and predict both LoRA matrices in layer order. demo.py trains, calibrates and generates. behavior.py measures joint error from saved features or a full SmolVLA forward pass. reach.py uses that full pass to update the weight writers.

`continue_training.py` resumes the diffusion planner, layer decoder and weight writers from a movement-tuned generator. It gives each public task equal weight, preserves the two simulated skill outputs at each check, and saves the best and last models separately. See [the stopping rule and results](../docs/convergence.md).

[Simulated training](../docs/synthetic-training.md) starts with synthetic_tasks.py and synthetic_objects.py. They list the six task families and keep each policy description separate from the command given to the arm.

synthetic_scene.py records simulated trajectories and wrist views. synthetic_fit.py learns the last action layer of each task adapter. synthetic_rollout.py loads each adapter on a clean copy of the base weights and measures completion on fresh starts. [Setup and limitations](../docs/synthetic-training.md)

synthetic_expansion.py adds new settings while preserving the original 60. synthetic_baseline.py lists shared defaults. synthetic_collect.py extends each task to 50 successful episodes. synthetic_stream.py fits complete tasks as they arrive.

`synthetic_train.py` continues v3 on 240 training settings. In the 600-update study, the first 100 updates used scene hints and the last 500 used plain capability descriptions. The trainer selects by six validation settings and exports adapters for six test settings. The longer run could stop after eight validation checks without a cumulative 0.1% improvement.

[Full-policy training](../docs/full-policy-training.md) starts individual skills with `multilayer_study.py`. The injection and merge code in `full_inject.py` and `full_adapter.py` keeps the SmolVLA base unchanged. `multilayer.py` trains the factors. `multilayer_probe.py` and `multilayer_retry.py` measure overfitting on separate recordings and continue weak skills.

`multilayer_network.py` and `multilayer_pretrain.py` build a new description network, planner and layer decoder. `multilayer_generator.py` fits effective weight changes and exports adapters. `multilayer_reinforce.py` uses simulated trials and `multilayer_reward.py` to update the generator. `multilayer_evaluate.py` compares both stages with the controls on paired starts.

`multilayer_convergence.py` monitors both stages and saves the best weights. `multilayer_validation.py` runs the 18 validation starts without using the six test settings. The weight encoder and plan pretraining in `multilayer_pretrain.py` use their own rolling error checks.

The [grasp study](../docs/grasp-training.md) uses `grasp_compare` to separate compression losses from text prediction errors. `grasp_recovery`, `grasp_diversity` and `grasp_variants` record ordinary and corrective movements. `grasp_fit` and `grasp_scale` train and screen specialists. `grasp_blend` checks how often a wrist update should replace a plan.

`grasp_generator` combines weight matching with predicted movement error. `grasp_behavior` aligns measured joints and camera views. `grasp_decode` and `grasp_inject` let movement error flow through frozen SmolVLA. `grasp_objective` measures grasp quality, and `grasp_probe` tests direct score fitting on a single training task.

Use `grasp_basis` to repeat a reconstruction with 64 or 96 scores on matching starts. In `grasp_generator`, `--tasks-per-update 6` averages six tasks before each optimizer step. The interval between checks still counts individual examples.

`grasp_retry` continues a pending specialist from the latest saved weights. It compares the original and updated versions on matching starts, then checks qualification separately. `grasp_distill` trains the score decoder on verified changes from `grasp_probe`. It never uses test tasks to select a checkpoint.

`grasp_confirm` compares frozen generators on six validation settings. The first set uses seed base 85000000. Use a new output folder and `--seed-base 86000000` for a second set of 60 paired starts.

`grasp_camera` fits first-view position and joint predictions. `grasp_camera_evaluate` measures their effect on a generated policy. `grasp_pickup` learns the whole approach and lift. `grasp_transfer` fits the rest of the movement. `grasp_transfer_evaluate` compares the generated turn against the explicit arm command on matching starts. `grasp_table` checks the foreground detector on colored tables. `grasp_aim` checks a later wrist observation before release. These are offline [simulation studies](../docs/grasp-training.md#learning-the-entire-pickup-and-placement).
