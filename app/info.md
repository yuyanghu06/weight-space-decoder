# Weight Space Decoder for Mac

[v0.3.0 Alpha](https://github.com/yuyanghu06/weight-space-decoder/releases/tag/v0.3.0) turns your prompt into a complete model for a simulated SO-101 arm. You can watch the result and save the exact weights that drove the preview. [Install on an Apple Silicon Mac](../README.md#install-the-v030-alpha).

On first launch of a release build, press any key after the final question. The app remembers that you finished the intro on this Mac. Development launches open the prompt directly by default.

Enter **Pick up the red cube and hold it** or **Put the red cube in the right tray** and press Return. The app generates the weights, runs the simulation locally and shows the first frame. Press Play in the lower right to watch in place. Click elsewhere on the preview to fill the window. The arrow or Escape returns to the preview and pauses playback.

## How the app uses your prompt

1. EmbeddingGemma 2 turns the words you typed into a list of numbers. The [generator](../weight_space_decoder/movement_generator.py) reads that list and writes all 25,576 values of a new movement model. It uses only your prompt. The app never overrides the model’s direction.
2. Once the weights are saved, the app finds the closest of 273 scenes to set up the physics simulation. The matched description and the scene’s original arm command stay out of the generator.
3. In MuJoCo, the [movement model](../weight_space_decoder/generated_movement.py) reads six joint angles and a 256 × 256 wrist image. A filter suppresses pixels with little color to help separate the object from the table. The model plans 62 pickup commands followed by 88 commands to finish the movement.
4. After the first 88 commands, the model reads a second wrist image and the current joint angles to refine the remaining shoulder turn. After command 150, the simulator holds the last target for 300 more steps so the object can settle or slip. The replay shows all 450 steps at 30 per simulated second.

Check the scene in the preview. The closest match can differ in object, side or action. Each scene has one movable object. For example, “sort fruits” can select a plate and two bananas, but only one banana moves. If a scene lacks a success test or the text similarity falls below 0.92, the app leaves the outcome blank. The similarity measures the match between descriptions. It gives no probability of success. All runs stay in simulation.

## Save and test the weights

**Download** opens a native save dialog. Choose a new filename ending in `.safetensors`. The file contains the entire movement model in 21 arrays of numbers called tensors. It can run without the generator, text encoder or SmolVLA. The next screen shows the file path and a guide for a coding agent. The document button on the start screen reopens the latest guide. The next save starts in the same folder.

The guide supplies a command with the actual run ID and absolute path. To run it manually from the repository root, replace both example values below.

```sh
run_id='123456789'
weights='/absolute/path/to/so101-movement-123456789.safetensors'
PYTHONPATH=.:.runs/policy-eval-mujoco HF_HUB_OFFLINE=1 .runs/policy-env/bin/python \
  -m weight_space_decoder.desktop check-saved "$run_id" "$weights"
```

Keep the original `.runs/desktop/<run_id>/` folder. Its `generate.json` records your prompt, the match and the selected task. The app compares your file byte for byte with that run’s `adapter.safetensors` before repeating the same starting conditions. It saves the new joint targets and replay under `.runs/desktop/checks/`, leaving the original run intact.

### Earlier downloads

- **v0.2.0** saved the pickup and one selected movement. Holds used the initial wrist image only. Placements also used a second wrist image after command 88. The files are standalone and use the original run folder for `check-saved`.
- **v0.1.0** saved LoRA updates, which change the weights of a SmolVLA base model. Rechecking one requires the original SmolVLA setup and run folder. [Earlier demo instructions](../DEMO.md#earlier-v3-demonstration)

## Build the Mac app

Run [install.sh](../install.sh) from the repository root. It downloads a pinned revision of the [generated-movement-v2 generator on Hugging Face](https://huggingface.co/yuyanghu06/weight-space-decoder/tree/generated-movement-v2) to `.runs/weightgen/generator.pt` and verifies the file. It prepares both Python environments, the text model, scene catalog and arm meshes, then builds the app. Keep the project folder in place. The locally signed app reads those files from it.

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
