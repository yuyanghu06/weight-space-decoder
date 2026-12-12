# Public pilot

`public-pilot.jsonl` lists seven verified public rank-16 models, their tasks and pinned source revisions. The five training tasks stay separate from the two validation tasks. `pilot-config.json` reduces the Transformer width and the number of blocks so the pilot can run quickly on one device.

Each capability_description gives an intended skill and training setting. The original prompt, the pinned dataset revision and the relative path to the demonstration video are preserved so the description can be checked.

`grouped.jsonl` pins the 42 public adapters and their source evidence for the SO-101 study. The `test` rows stay outside training.

`grouped-extra.jsonl` supplies four additional test tasks. `reworded.json` and `blind-descriptions.json` provide alternate descriptions for 48 known tasks. None are training text.

`run-so101.sh` generates a new adapter, runs SmolVLA and checks the saved radian targets by replay. `simulation-profile.json` records the wrist camera, radians and scaling used to train the two simulated skills. It does not describe the public training environments. [Instructions](../HANDOFF.md)

`check-peft.py` checks a two-file Hugging Face export against the original target recording using LeRobot and PEFT. [Commands](../docs/so101-training.md#standard-hugging-face-adapter-files)
- Run hackathon.sh with a skill or quoted request and a fresh output directory. It generates weights, predicts six joint angles per frame and checks the replay. render_demo.py renders one or both verified runs. See [DEMO.md](../DEMO.md).
- [lora-candidates.jsonl](lora-candidates.jsonl) lists the 73 additional weight files and their overlap with known tasks. It is a catalog. Use [so101-alternatives.jsonl](so101-alternatives.jsonl) with the corpus importer for three SO-101 alternatives on different dataset IDs.
- [Cleaned descriptions](lora-cleaned.jsonl) preserve the recorded commands for 64 additional files. [prepare-expanded.py](prepare-expanded.py) checks the training rows and builds the 17-addition and 45-addition runs. The demo accepts a GENERATOR_CHECKPOINT override.
