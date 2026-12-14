# Tests

Windows handoff tests cover restoration, device selection, smoke checks, distinct worker IDs, preservation of local Windows progress, extra simulation checks, transfer integrity and the checks before generator fitting. Windows and GPU verification still require the target PC. Follow [the handoff](../docs/windows-vla-handoff.md).

Run `PYTHONPATH=.:.runs/policy-eval-mujoco HF_HUB_OFFLINE=1 .venv/bin/python -m unittest discover -s tests -p "test_vla*.py"` for the [per-turn VLA](../docs/vla-training.md). These checks cover demonstrations, frozen inputs, saved policy tensors, weight generation, rollback decisions and live scoring. Only the separately recorded MuJoCo trials measure trained behavior.

`test_vla_train` and `test_vla_validate` check continued fits, unchanged actions and validation when labeling pad orders, separate commands and validation for related training tasks, and retention of the first qualifying weights. The `test_vla_hold*` checks cover changed commands on identical pickups, the last valid image before a corrective action and the examples used to train both goals together and the exact wording passed to the policy. Training tests keep additional live commands separate from the generator’s reserved prompts. `test_vla_expand` verifies additional demonstrations use fresh training indices and reuse the original validation files and reclaim temporary views. Trainer checks confirm instruction tuning preserves all other parameters. The `test_vla_archive*` checks cover source seeds and actions, time order across two pickups, separate validation starts, concurrent workers and matching saved weights with their physical trials. Generator tests reject an unfinished archive even if other settings passed. A synthetic hill-climb test checks that all seven descriptions use the same individual-policy results and that changed teacher weights are rejected.

Run `python -m unittest discover -s tests -p "test_general*.py"` for the beta. These tests cover tracked geometry, movements, simulation measurements, disjoint prompt and layout splits, and the frozen-file evaluation. Real model trials are separate.

For [color sorting](../docs/general-sorting.md), run `python -m unittest discover -s tests -p "test_sorting*.py"`. These checks cover all layouts, camera measurements, movement prediction, generated files, swapping box colors, physical scoring and saved replays. The desktop and skill suites cover scene matching and rolling-ball physics.

Run `python -m unittest discover -s tests -p "test_probe*.py"` for the [generated weight tests](../docs/generated-movement-tests.md). They check task pairing and overlap, file integrity, partial sequences and the physical completion criteria for three pickups.

The [language experiment](../docs/description-training.md) uses the `test_language*.py` and `test_paraphrase*.py` suites. They check prompt details, split isolation, attention and padding, loading the paired weights and scoring the same simulation starts.

Run `python -m unittest discover -s tests -p "test_retry*.py"` for the [targeted retraining checks](../docs/targeted-retraining.md). These cover cohort selection, split boundaries, independent task updates, wrist-view fitting, saving and loading, and paired scoring.

The [expanded model tests](../docs/expanded-generator.md) check both gradients, the text and movement order, the two file formats, the reward signs and the matched evaluation. Run `python -m unittest discover -s tests -p 'test_expanded*.py'` with the simulation dependencies available.

[Movement skill tests](../docs/skill-training.md) check independent physics replay, failed controls, distinct settings, data separation and saved movement weights.

The hybrid tests cover the [100M experiment](../docs/hybrid-training.md). They verify the exact parameter count, prompt embedding, training separation, denoising steps, feedback between weight groups, reward updates, simulator inputs and policy export.

The [full movement generation tests](../docs/movement-generation.md) check data separation, task-specific tuning, gradients from the simulated commands to the text network, camera correction, reward signs, validation stopping and standalone export. The benchmarks measure physical outcomes in MuJoCo separately from these calculation checks.

The desktop tests verify that policy generation finishes before scene selection, that each new policy uses both wrist views, and that older downloads still replay. The installer tests check the pinned generator and scene files. Run `node --test agentPrompt.test.ts` in `app/` for the four saved-model guides. The [native integration test](../app/src-tauri/src/info.md) checks one- and two-movement downloads and playback in development. The release version compares generated tensors for different requests in the same scene. `test_desktop_103m.py` checks the model switch, scene independence and two-cube replay. `test_desktop_research_scenes.py` checks the separate scene index. Run the simulation tests with MuJoCo and the pinned SO-101 meshes available.

Run `python -m unittest discover -s tests -v`. The tests cover canonicalization, the low-rank update loss, cached token generation, prompt masking and reproducible sampling. They also check the published rank-16 token shapes and verify a small checkpoint merge.

`test_joint_training.py` applies just the matrix-product error to both output heads and checks their actual weight changes. It checks that the reference encoder stays frozen and that equal validation scores keep the earliest best checkpoint until a strict rise stops training.

`test_text_training.py` compares gradient-enabled prompt-only generation with ordinary inference, checks both heads' derivatives by perturbing their weights and verifies checkpoint selection using an actual training step.

The capability-conditioning tests trace the text fed to the encoder during planner warm-up and held-out generation, check saved checkpoint metadata and exercise legacy manifests.

The hint curriculum test checks the training and scoring texts, the effective optimizer learning rates, progression through all epochs after a validation increase, and both checkpoint files.

`test_dynamic_text.py` builds a small BERT encoder offline. It checks padding in mixed-length batches, the encoder’s length limit, warm-up after shuffling and the effect of words beyond token 64 when loading an older checkpoint.

The EmbeddingGemma test checks the official prefix, normalized per-token features, frozen parameters and native length limit. The encoder refit test checks retention of the original compressor and planner weights, updates to both heads, checkpoint reload and fixed-duration training without hints.

The pooled conditioning and planner tests cover sentence averaging, truncation and the effect of a changed description at fixed noise. The pretraining CLI test trains both phases on synthetic pairs, reloads the generator, and compares merged predictions against applying the generated factors separately. The dataset tests check equivalent factor pairs produce the same training tokens.

The corpus tests cover source separation and LoRA rank conversion. The SO-101 tests use a local physics model, joint limits and scripted controls. The layer study tests exercise the continuous weight representation and generation.

`test_calibration.py` checks scaling, combining updates at fixed rank, preserving original splits, selecting a known description before sampling, half-precision export and gradients in the alternative planner. `test_policy.py` checks camera order, state scaling, seeding, output shape and closed-loop control. `test_specialist.py` checks the small vocabulary and exact repacking of model weights. Full physics evidence is linked in [the handoff](../HANDOFF.md).

The PEFT export test checks the complete layer set, base revision, scale and names of all 74 weights.
- test_direct.py checks shared layers, equivalent factor rotations, layer order and gradients. test_behavior.py compares the cached movement loss with direct angle error and verifies that gradients reach generated weights without changing the base model.

`test_continue_training.py` checks equal weight per public task, the error calculation against full matrices, masking of public text only, preservation of the two simulated outputs and the rate reductions before stopping.

The synthetic scene tests check repeatable grasps and exclude open-jaw drops. The fitter tests compare cached movement error and gradients with the direct calculation. The rollout test checks that every method starts from the same conditions and consumes fresh observations.

test_synthetic_train.py checks the parent hash, task order, exported scaling, and the saved action error against the individual calculation. test_desktop.py checks which movement is exported and how the measured poses and scores are returned to the window.

The expansion, collection, baseline and streaming tests check the split of 252 tasks, the preservation of original demonstration files and failed attempts, shared fitting settings and the ability to resume after changing machines.

test_desktop_scene.py tests the earlier command parser for object, color, destination, table, side and unsupported requests. The native command tests in app/src-tauri use the local cached models to check generated files and simulation outcomes.

test_desktop_catalog.py checks the original and expanded training IDs and their descriptions. test_desktop_environments.py checks that cosine similarity ignores vector length, the selected command survives, and compares saved layouts with newly created scenes from identical starting conditions. test_desktop_props.py checks that display props leave joint order, mass and initial positions intact.

The desktop tests check the 450-action app run, the unchanged benchmark, safe saved-file checks and separate outputs. The trainer tests check early stopping and the 3,600-epoch limit.

The `test_multilayer*` suite covers specialist screening, retries, direct weight-loss values and gradients, the billion-parameter shape count, pretraining, reward signs, interruption recovery and paired evaluation. The full sequence uses a reduced network in CPU tests. The physics checks exercise all six task families with MuJoCo.

`test_multilayer_convergence.py` checks that early hints cannot stop training, tied scores follow the improvement threshold, budget and plateau stops are distinct, and the chosen checkpoints reproduce the validation adapters.

The `test_grasp_*` checks cover how the camera lines up with the next action, how corrections exclude deliberate misses, and whether movement errors reach the generator through a frozen robot model. They check paired starts, gripper timing, layout separation, specialist retries and exact restoration of compressed weights. `test_wide_output.py` checks the new decoder and compatibility with saved checkpoints. Run the MuJoCo tests in the policy environment.

The timing checks compare both fresh and time-aligned wrist predictions with the original open-loop segment. The accumulation test compares a multi-task update against the average gradient computed directly.

`test_grasp_retry.py` checks continuation, pairing and admission. `test_grasp_distill.py` checks score and trace integrity, training-only selection, frozen parameters and early stopping.

`test_grasp_confirm.py` checks that each frozen model sees identical validation starts, records the requested seed range and rejects the original training check seeds.

The `test_grasp_camera*`, `test_grasp_pickup` and `test_grasp_transfer*` modules check that the new movement experiments keep skills separate, use only available observations, preserve the pickup before transferring control and measure the correct joints. The simulation results are in the [experiment guide](../docs/grasp-training.md#learning-the-entire-pickup-and-placement).
