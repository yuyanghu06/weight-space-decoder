# Generated vision-language-action models

Create a complete neural policy from a capability description. The policy reads the current scene and wrist images, system prompt and instruction at every active turn and predicts six joint targets.

Keep the 100M diffusion planner and autoregressive layer decoder, with one shared frozen TinyCLIP for images and language. Train each stage to a validation plateau. Require real simulation checks before advancing. Keep beta files and deployment unchanged.

[Measured validation results](results.md).

Acceptance requires successful per-turn simulation on fresh tables, verified use of both cameras and language, stable held-out scores and no lost successes after generator updates. Keep measurements of weight and action error separate.

The 1:08 PM Eastern snapshot has 219 completed decisions, 220 fresh Windows assignments and 153 remaining Mac assignments. The lists are disjoint. A local Mac process checks for the complete Windows return every 30 minutes and validates its evidence before merging. The private archive default branch and beta weights are unchanged. The shared generator has not started.

Next action — Verify the new Git branch in a clean clone. On the PC, sync global instructions after backup, check CUDA, run one assigned specialist, then start the reserved queue. Keep the Mac and PC tasks separate and never publish the beta.

[Latest pass](../history/2026-12-14_13-17-17-779404-orchestrator-vla-windows-package.md).
