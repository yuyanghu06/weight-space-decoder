# Weight Space Decoder for Mac

[Install the v0.2.0 alpha](../README.md#install-the-v020-alpha). On first launch, press any key after the final question. The app remembers that you finished the intro on this Mac.

Enter **Pick up the red cube and hold it** or **Put the red cube in the right tray** and press Return. The app prepares the weights, runs the simulation locally and shows the first frame. Press Play in the lower right to watch in place. Click elsewhere on the preview to fill the window. The arrow or Escape returns to the preview and pauses playback.

## How a request becomes a movement

1. A local text model, EmbeddingGemma 2, compares your words with descriptions and examples for 273 scenes. The app uses the closest match. It looks for a request to hold the object or place it on a particular side. Otherwise, it uses the direction in the matched scene.
2. The app takes the pickup weights and the selected left, right or hold weights from the [movement model](https://huggingface.co/yuyanghu06/weight-space-decoder/tree/movement-v0.2.0). These weights can be identical for two prompts that ask for the same movement.
3. In MuJoCo, the simulator, the arm sees a 256 × 256 wrist image and reads its six joint angles. A filter suppresses pixels with little color to help separate the object from the table. The model plans 62 pickup commands followed by 88 commands to hold or place the object. For placement, a second wrist view and the measured angles after command 88 refine the remaining turn.
4. The arm keeps its final target for 300 more steps so the object can settle or slip. All 450 steps run at 30 per simulated second. The 15-second replay shows the measured positions.

The closest scene can differ in object, side or action. Each scene has one movable object. For example, “sort fruits” can select a plate and two bananas, but only one banana moves. If a scene lacks a success test or the text similarity falls below 0.92, the app leaves the outcome blank. That threshold measures how closely the descriptions match. It gives no probability of success. All runs stay in simulation.

## Save and test the weights

**Download** opens a native save dialog. Choose a new filename ending in `.safetensors`. The saved model contains all the movement weights needed for that direction. A hold takes about 124 KB. A placement includes the wrist correction and takes about 143 KB. It runs without a SmolVLA base model. The next screen shows the file path and a guide for a coding agent. The document button on the start screen reopens the latest guide. The next save starts in the same folder.

The guide supplies a command with the actual run ID and absolute path. To run it manually from the repository root, replace both example values below.

```sh
run_id='123456789'
weights='/absolute/path/to/so101-movement-123456789.safetensors'
PYTHONPATH=.:.runs/policy-eval-mujoco HF_HUB_OFFLINE=1 .runs/policy-env/bin/python \
  -m weight_space_decoder.desktop check-saved "$run_id" "$weights"
```

Keep the original `.runs/desktop/<run_id>/` folder. Its `generate.json` records your prompt, the match and the selected task. The app compares your file byte for byte with that run’s `adapter.safetensors` before repeating the same starting conditions. It saves the new joint targets and replay under `.runs/desktop/checks/`, leaving the original run intact.

Files exported by v0.1.0 contain LoRA updates for SmolVLA. Rechecking one of those files requires the original SmolVLA setup and run folder. [Earlier demo instructions](../DEMO.md#earlier-v3-demonstration)

## Build

Run [install.sh](../install.sh) from the repository root on an Apple Silicon Mac. It downloads and verifies `.runs/movement/movement.safetensors`, prepares both Python environments, the text model, scene catalog and arm meshes, then builds the app. Keep the checkout in place. The locally signed app reads those files from it.

To refresh the layouts and text vectors in `.runs/desktop-scenes/` after setup, run this command from the repository root. The layouts use mesh paths specific to the checkout.

```sh
PYTHONPATH=.:.runs/policy-eval-mujoco HF_HUB_OFFLINE=1 .venv/bin/python -m weight_space_decoder.desktop_environments
```

From the `app` folder, rebuild and reopen the window with these commands.

```sh
npm ci
npm run tauri -- build --bundles app
open "src-tauri/target/release/bundle/macos/Weight Space Decoder.app"
```

Use `npm run tauri -- dev` to open the prompt directly. Run `VITE_SHOW_INTRO=1 npm run tauri -- dev` to replay the intro on every development launch or reload. This flag leaves the saved release setting unchanged. The [interface](src/info.md) uses the [Rust commands](src-tauri/info.md). Running Vite alone previews the page without access to those commands.
