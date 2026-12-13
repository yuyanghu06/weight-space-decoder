# Local model commands

In [v0.3.0 Alpha](../../../README.md#install-the-v030-alpha), [main.rs](main.rs) creates a folder under `.runs/desktop/` for each request and saves the text in `prompt.txt`. Generate runs in `.venv` and loads the [generated-movement-v2 generator](https://huggingface.co/yuyanghu06/weight-space-decoder/tree/generated-movement-v2) from `.runs/weightgen/generator.pt`. It writes all 25,576 movement values from the prompt alone. The closest scene supplies the simulator layout only after the weights are saved.

Simulate runs in `.runs/policy-env` and reads the 21 tensors in `adapter.safetensors` directly. The model uses the initial wrist image and joint angles to plan 150 commands. It reads both again after command 88 to refine the turn. MuJoCo holds the last target for 300 additional steps and returns measured poses for all 450 steps. [The Mac guide](../../info.md) explains how to replay a download.

Download opens a native Save dialog and copies the run’s weights to the selected path. It records the path, run, scene and model type in `download.json` and the app’s local `last-download.json`. Last download reopens the corresponding guide after a restart.

| Model type in `generate.json` | Saved file |
| --- | --- |
| `generated-movement-v2` | v0.3.0 Alpha model with generated pickup, transfer and wrist correction weights |
| `movement-v1` | v0.2.0 pickup and selected movement, with direction and wrist correction settings in the run record |
| No `model_kind` field | v0.1.0 LoRA updates that require SmolVLA |

From `app/src-tauri`, run `cargo test --locked` for the input and save checks. After installation, `cargo test --locked offline_model_roundtrip -- --ignored --nocapture` checks seven prompts. It compares downloads with the exported files and checks that “hold the red cube” and “lift the red cube” produce different weights for the same scene. It also checks wrist frames 0 and 88 and the final 300 repeated targets. Test copies stay under `.runs/desktop/`.
