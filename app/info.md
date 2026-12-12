# Weight Space Decoder for Mac

[Open the local app](src-tauri/target/release/bundle/macos/Weight%20Space%20Decoder.app). On first launch, six short lines type onto an eggshell screen. Press any key after the final question to reveal the landscape. The app remembers completion on this Mac. Enter “Pick up the red cube and hold it” or “Put the red cube in the right tray”. Press Return once. The app generates the weights and runs the simulator locally. The result shows the first frame. Play in the lower right runs the recording inside the preview. Click the rest of the image to fill the window. The arrow or Escape returns to the preview and pauses the recording. The simulation runs for 450 actions at 30 Hz and reads a new wrist image every 50 actions.

Download opens a native save dialog. Choose a new filename ending in `.safetensors`. The next page shows the saved path and a prompt you can copy to a local coding agent. Use the document button on the start screen to reopen the most recent guide. The app remembers that path and starts the next save in the same folder. The guide uses `weight_space_decoder.desktop check-saved` to verify the file and simulate it again with the original scene and command. The new outputs stay separate from the original run.

The app compares the typed request to the [descriptions of 273 training settings](../.runs/desktop-scenes/catalog.json) using the local EmbeddingGemma 2 model. It picks the closest wording by cosine similarity across 1,864 entries, including full environment descriptions and shorter examples. No external API or location access is needed. The two red-cube demos reuse their known descriptions when the match reaches 0.97. Other requests use the text as typed for generation. The simulator uses the matching scene's original arm command. Its exact starting pose varies on each custom run.

Similarity estimates meaning. The closest scene may differ in object, color, side or operation. Scores below 0.92 leave the run unscored. Both cutoffs are practical choices based on local prompts. They are not probabilities. For example, “sort fruits” selects the bananas and plate. Only one banana moves. The other banana is a prop. Some other public scenes also use fixed props, including the drawer and dispenser. A compatible backdrop alone cannot test those skills. A score describes what happened in the selected layout. The matcher can even miss a word like “not” or choose a bowl when you specified a cup. Check generate.json in the request folder for the prompt, selected scene, matching text, similarity and command. There is no connection to a physical robot. The separate [synthetic training study](../docs/synthetic-training.md) leaves the original v3 generator in this app.

The window is built for this checkout on Apple Silicon. Keep the checkout, both Python environments, cached models, arm assets and .runs/hackathon/generator.pt in place. The Mac app is signed locally. It is not a standalone installer.

## Build

For a new installation run [install.sh](../install.sh) from the repository root. It retrieves the [v3 generator](https://huggingface.co/yuyanghu06/weight-space-decoder/tree/v3) from Hugging Face and checks its SHA-256 before loading it. The two experimental branches are separate downloads.

To refresh the prepared layouts and text vectors from the project root, run the command below. It needs the v3 and expanded manifests, the cached encoder and the downloaded arm meshes. The XML files reference meshes in the current checkout.

```sh
HF_HUB_OFFLINE=1 .venv/bin/python -m weight_space_decoder.desktop_environments
```

From this folder, run the following with Node, Rust and the macOS developer tools installed. Rebuild after moving the checkout.

```sh
npm ci
npm run tauri -- build --bundles app
open "src-tauri/target/release/bundle/macos/Weight Space Decoder.app"
```

For development use `npm run tauri -- dev` to open the prompt directly. Run `VITE_SHOW_INTRO=1 npm run tauri -- dev` to replay the intro on every development launch or reload. This flag does not change the saved setting in the release app. The [interface](src/info.md) uses the [Rust commands](src-tauri/info.md). Running Vite alone previews the page without access to those commands.

Each request gets its own .runs/desktop subfolder. It contains the original text, generated adapter, run metadata and logs. Simulation adds the predicted joint angles and the measured arm, cube and tray positions. Replays read the measured positions.
