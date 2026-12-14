# Generated vision-language-action models

Create a complete neural policy from a capability description. The policy reads the current scene and wrist images, system prompt and instruction at every active turn and predicts six joint targets.

Keep the 100M diffusion planner and autoregressive layer decoder, with one shared frozen TinyCLIP for images and language. Train each stage to a validation plateau. Require real simulation checks before advancing. Keep beta files and deployment unchanged.

[Measured validation results](results.md).

Acceptance requires successful per-turn simulation on fresh tables, verified use of both cameras and language, stable held-out scores and no lost successes after generator updates. Keep measurements of weight and action error separate.

Only Windows should train. The Mac jobs and 30-minute monitor are stopped. The Mac snapshot has 12/16 broad passes and 91/120 additional completions. Specialists have 135 passes, 89 below threshold, 368 unfinished and 1,132/1,350 additional completions on passing files. The interrupted tool refit needs restarting. Actual Windows progress might be newer. The generator and hill climb have no results yet.

Next action — On Windows follow docs/windows-vla-handoff.md in the existing checkout. Verify CUDA, schedule Windows reporting, preserve any active work and finish Stage 1. Start the generator only after all broad passes and all specialist decisions. Continue through hill climbing and frozen evaluation.

[Latest pass](../history/2026-12-14_13-40-21-164386-orchestrator-vla-windows-takeover.md).
