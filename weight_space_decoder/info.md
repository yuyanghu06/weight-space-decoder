# Python source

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
- The [hackathon demo](../DEMO.md) uses direct.py to encode weight changes, diffuse a plan and predict both LoRA matrices in layer order. demo.py trains, calibrates and generates. behavior.py measures joint error from saved features or a full SmolVLA forward pass. reach.py uses that full pass to update the weight writers.

`continue_training.py` resumes the diffusion planner, layer decoder and weight writers from a movement-tuned generator. It gives each public task equal weight, preserves the two simulated skill outputs at each check, and saves the best and last models separately. See [the stopping rule and results](../docs/convergence.md).

[Simulated training](../milestones/synthetic/info.md) starts with synthetic_tasks.py and synthetic_objects.py. They list the six task families and keep each policy description separate from the command given to the arm.

synthetic_scene.py records simulated trajectories and wrist views. synthetic_fit.py learns the last action layer of each task adapter. synthetic_rollout.py loads each adapter on a clean copy of the base weights and measures completion on fresh starts. [Setup and limitations](../docs/synthetic-training.md)

synthetic_expansion.py adds new settings while preserving the original 60. synthetic_baseline.py lists shared defaults. synthetic_collect.py extends each task to 50 successful episodes. synthetic_stream.py fits complete tasks as they arrive.

synthetic_train.py loads the exact v3 checkpoint and continues it on 240 training settings. The first 100 updates use scene hints. The last 500 use plain capability descriptions. It selects by the six validation settings and separately exports adapters for the six test settings. desktop.py handles local generation and measured simulation for [the Mac app](../app/info.md). desktop_scene.py contains the earlier command parser used in test fixtures. The app now chooses a scene using embeddings. The simulator supplies the same scene to the wrist camera and the replay.

desktop_catalog.py lists the 33 v3 and 240 expanded training settings. desktop_original.py and desktop_expanded.py describe the work surface, object, destination and intended action. The index includes these descriptions and shorter examples. desktop_environments.py compares the prompt to each indexed phrase by cosine similarity. Its closest match supplies the layout and original arm command. desktop_environments.py builds the layouts in .runs/desktop-scenes and loads the matching layout when simulating. desktop_props.py adds display shapes for the more complex public scenes. Each preview has a single moving object. The red cube skills use the original simulator.

install_models.py checks and loads the pinned v3 generator and prepares the scene catalog. The desktop checks an exported file against the original adapter before replaying that setting in a fresh output directory. Desktop simulations use 450 actions. The research benchmark uses 150. The synthetic trainer can stop early after eight validation checks without a cumulative 0.1% improvement.

[Full-policy training](../docs/full-policy-training.md) starts individual skills with `multilayer_study.py`. The injection and merge code in `full_inject.py` and `full_adapter.py` keeps the SmolVLA base unchanged. `multilayer.py` trains the factors. `multilayer_probe.py` and `multilayer_retry.py` measure overfitting on separate recordings and continue weak skills.

`multilayer_network.py` and `multilayer_pretrain.py` build a new description network, planner and layer decoder. `multilayer_generator.py` fits effective weight changes and exports adapters. `multilayer_reinforce.py` uses simulated trials and `multilayer_reward.py` to update the generator. `multilayer_evaluate.py` compares both stages with the controls on paired starts.

`multilayer_convergence.py` monitors both stages and saves the best weights. `multilayer_validation.py` runs the 18 validation starts without using the six test settings. The weight encoder and plan pretraining in `multilayer_pretrain.py` use their own rolling error checks.

The [grasp study](../docs/grasp-training.md) uses `grasp_compare` to separate compression losses from text prediction errors. `grasp_recovery`, `grasp_diversity` and `grasp_variants` record ordinary and corrective movements. `grasp_fit` and `grasp_scale` train and screen specialists. `grasp_blend` checks how often a wrist update should replace a plan.

`grasp_generator` combines weight matching with predicted movement error. `grasp_behavior` aligns measured joints and camera views. `grasp_decode` and `grasp_inject` let movement error flow through frozen SmolVLA. `grasp_objective` measures grasp quality, and `grasp_probe` tests direct score fitting on a single training task.

Use `grasp_basis` to repeat a reconstruction with 64 or 96 scores on matching starts. In `grasp_generator`, `--tasks-per-update 6` averages six tasks before each optimizer step. The interval between checks still counts individual examples.

`grasp_retry` continues a pending specialist from the latest saved weights. It compares the original and updated versions on matching starts, then checks qualification separately. `grasp_distill` trains the score decoder on verified changes from `grasp_probe`. It never uses test tasks to select a checkpoint.

`grasp_confirm` compares frozen generators on six validation settings. The first set uses seed base 85000000. Use a new output folder and `--seed-base 86000000` for a second set of 60 paired starts.

`grasp_camera` fits first-view position and joint predictions. `grasp_camera_evaluate` measures their effect on a generated policy. `grasp_pickup` learns the whole approach and lift. `grasp_transfer` fits the rest of the movement. `grasp_transfer_evaluate` compares the generated turn against the explicit arm command on matching starts. `grasp_table` checks the foreground detector on colored tables. `grasp_aim` checks a later wrist observation before release. These are offline [simulation studies](../docs/grasp-training.md#learning-the-entire-pickup-and-placement).
