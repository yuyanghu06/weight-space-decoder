# Local model commands

The beta adds download_video. It accepts MP4 bytes, opens a dedicated save panel and writes a new file without touching the weights or last-download record. The shared beta model uses generated-general-v1 for tracked objects and generated-color-sort-v1 for the overhead camera.

Development and release builds set `WSD_GENERATOR=beta` for generation. The simulator uses the format in the saved run. Both run from this checkout. The native bridge starts generation in `.venv` and replay in `.runs/policy-env`. Development saves use last-download-dev.json and release saves use last-download.json.

Download Weights opens a native Save dialog and copies the run’s weights to the selected path. It records the path, run, scene and model type in `download.json` and the app’s local `last-download.json`. Last download reopens the corresponding guide after a restart.

| Model type in `generate.json` | Saved file |
| --- | --- |
| `generated-general-v1` | Shared generator with tracked item and target geometry |
| `generated-color-sort-v1` | Repeated overhead image observations for color sorting |
| `generated-movement-103m` | Development export of one or two complete movements |
| `generated-movement-v2` | v0.3.0 Alpha model with generated pickup, transfer and wrist correction weights |
| `movement-v1` | v0.2.0 pickup and selected movement, with direction and wrist correction settings in the run record |
| No `model_kind` field | v0.1.0 LoRA updates that require SmolVLA |

From `app/src-tauri`, run `cargo test --locked` for input and save checks. After installing the beta, run `cargo test --release --locked -- --include-ignored --test-threads=1` to exercise the generator, simulated playback and file copies. Real model tests leave their runs in `.runs/desktop/`.
