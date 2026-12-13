# Documentation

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
