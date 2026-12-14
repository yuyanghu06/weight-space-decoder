# Pause training and document the VLA handoff

- Local timestamp / acting role / milestone: 2026-12-13T19:40:10.832754-05:00 / orchestrator / Generated vision-language-action models
- Requested scope: Generate an action network that reads frozen scene, wrist, instruction and system prompt embeddings and emits six joint targets every turn.
- Starting repository state: Render paired training observations and verify that saved commands match the movement archive.
- Work performed / changed files: Stopped the outstanding data collection and confirmed no VLA jobs remain. Preserved the partial Python and launcher work. Wrote [the training handoff](../docs/vla-training-handoff.md) and linked it from HANDOFF.md and docs/info.md.
- Decisions: Train individual policies from demonstrations, then fit a shared diffusion and recurrent generator to their weights. Hill climb the generator in groups of three and check for regressions. Leave the released beta unchanged.
- Checks and evidence: Verified 500 recorded demonstrations, 9,798 camera pairs, 93,600 commands and 461 cached episodes. The 468 non-box action arrays exactly match the source dataset. A separate reviewer checked the prior hill-climbing logs, splits and partial files. All 32 local handoff links resolve, all 16 groups match the samplers in order and git diff --check passed.
- Resulting state / acceptance: Paused by request. No new VLA, trained writer or new simulation scores. The handoff distinguishes teacher replays and prior beta results. The Python runtime and search still lack policy and generator modules.
- Remaining work and handoff: Wait for a new training request. On resumption read docs/vla-training-handoff.md, collect sort_three indices 20–31 and finish the per-turn VLA before fitting the generator.
