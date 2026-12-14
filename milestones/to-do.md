# To do

## Generated vision-language-action models

- [x] Verify offline inputs and define the three training stages.
- [x] Restore and audit all 512 sparse replays and their original caches.
- [x] Use one shared frozen multimodal encoder and collect contiguous observations with disjoint validation layouts.
- [ ] Fit all 592 archived settings as individual camera and language models in addition to the 16 broad models. Keep separate validation evidence for each.
- [ ] Train and validate each individual VLA on randomized tables. Diagnose weak policies before using their weights.
- [ ] Train the shared generator to convergence on varied descriptions of every accepted VLA. Keep tuning and final descriptions separate.
- [ ] Hill climb the shared generator in groups, retest all 16 and roll back regressions until gains stall.
- [ ] Check fixed generated files on unseen language and scenes, out-of-range layouts, camera swaps, text changes and moving objects.
- [ ] Check generated files, runtime inputs, app integration and fresh layouts.
- [x] Superseded the 220-result return to the Mac because the user assigned all training to Windows.
- [ ] Verify CUDA on the target PC, restore the full training run, preserve Windows progress and monitor all three stages there.
