# Documentation

[Windows VLA handoff](windows-vla-handoff.md) covers the private snapshot, native CUDA setup, updating an existing Windows session and finishing all training on the PC.

[Per-turn VLA training](vla-training.md) supersedes the older handoff's encoder and training commands. It describes how a prompt becomes a neural network, what the network sees and how the runs are scored.

[Generated VLA training handoff](vla-training-handoff.md) records the paused work, the camera and movement datasets, all 16 environments, and how to test each change to the generator.

[Testing the released beta outside its training ranges](beta-extrapolation.md) compares the same 16 generated files on matched layouts and breaks down failures by the change that was tested.

[General behavior beta](general-beta.md) covers the three-at-a-time training runs, regression checks and what each simulation input provides.

[Fixed prompt validation](fixed-prompt-validation.md) compares one file across fresh layouts, including shared tests of six box checkpoints.

[Visual color sorting](general-sorting.md) explains how a single generated file controls a fresh table of objects and how to compare the same file across 12,000 scenes.

[Testing generated movement weights](generated-movement-tests.md) compares 150 familiar and 150 held-out requests, isolates the learned movement corrections and tests longer sorting sequences.

[Generalizing across descriptions](description-training.md) reports how often a new opening or a full rewrite leads to successful movement, including order errors in sorting.

[Targeted retraining](targeted-retraining.md) explains how we trained on the 263 missed tasks one at a time, kept separate starts for each and tested the same request with different wording.

[Expanded 100M generator](expanded-generator.md) covers training on 592 policies, reproducing the benchmark and exporting generated movements.

[Seven simulated behaviors](skill-training.md) explains collection, fitting, evaluation and replay for 448 new movement policies.

[The 100M generator](hybrid-training.md) describes the separate diffusion experiment, stopping decisions, simulation results and export command.

[Full movement generation](movement-generation.md) covers training, exporting and checking the new simulation-only generator. It includes the results for held-out tasks and the path to each local model.

`design.md` describes the exact inputs, model shapes, losses, training order and offline export. `templates/history-entry.md` is the template for milestone history entries.

`pretraining.md` is the guide to the two-phase pretrainer, its task-description/weight-pair format, the three stages’ tensor shapes, and the offline sanity check.

[Corpus](corpus.md) describes the grouped public examples, split boundaries, source evidence and rank conversion.

[Training and reproduction](so101-training.md) covers the 37-layer Quadrillion run. [Inference](policy.md) explains converting camera frames and joint states into actions. [Simulation](so101.md) covers the physics, success checks and the target file format. [The handoff](../HANDOFF.md) links the current models, results and video.
- [more-loras.md](more-loras.md) links the additional public weights and distinguishes repeated training runs from new tasks.
- [Expanded training](expanded-training.md) compares the two new models with the original using the same public test tasks and simulator starts.

[Training to a validation plateau](convergence.md) compares the six continuations with their starting models, including weight errors, predicted joint movements and simulator replays.

[Synthetic SO-101 training](synthetic-training.md) records the 50-demo baseline, the comparison with 16 demos, the six task families, the 252 fitted files, the cost of continuing hackathon-v3 and the results on fresh starting positions.

[Full-policy training](full-policy-training.md) reports how 192 specialists qualified, when the billion-parameter generator stopped improving and where both stages failed on the 30 held-out trials.

[Grasp experiments](grasp-training.md) separate the effect of compression, camera timing, action imitation and simulation rewards on an SO-101 pickup.

[Pickup and placement](grasp-training.md#learning-the-entire-pickup-and-placement) shows which commands the wrist models supply, how the generated policy selects a direction and how that compares with reading the arm command directly.
