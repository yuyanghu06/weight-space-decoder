# Window and controls

The black Download Weights button saves the generated model. The glass download icon in either player view exports the full video, including after the replay ends. It shows progress during encoding. The native save dialog opens once the MP4 is ready.

In [desktop development](../info.md#try-the-beta), the preview plays all movements in one continuous scene. The saved-file guide reads the model type. Visual sorting files use overhead images and as many pickups as the scene needs, up to six attempts. Existing movement files keep their recorded wrist views and replay length.

[intro.ts](intro.ts) types six lines one at a time. After typing, each of the first five lines stays visible for one reading at [238 words per minute](https://www.sciencedirect.com/science/article/abs/pii/S0749596X19300786). That gives “From scratch.” half a second and the opening sentence about 1.26 seconds. A blinking cursor and a gray key prompt remain on the last screen. The key fades the intro away and focuses the empty input. Release builds store completion in local storage after that key. Development uses the VITE_SHOW_INTRO flag instead. Reduce Motion shows each line without typing, blinking or fading.

The prompt form, loading graphic and results live in [index.html](../index.html). Pressing Return sends the prompt to the local beta generator. The [Mac app](../info.md) saves the model, selects a scene and runs the simulation. The preview replays measured positions. The glass bar stays centered as the window resizes. A hover brightens the input without changing the landscape.

landscape.ts reads the Mac’s local time. It picks dawn at 5 am, day at 8 am, dusk at 5 pm and night at 8 pm. The four photographs in landscapes/ were generated from the supplied mountain-and-field reference. They crossfade when the time changes. clouds.ts draws a slowly moving cloud layer above the landscape. The image stays softly blurred. On submit the whole scene fades to the cream background. The prompt and landscape return with the arrow on the results screen.

network.ts draws the waiting animation and the faint ribbon behind the finished preview. The five columns have three, five, five, five and three neurons. Only the column receiving the moving connections uses the aqua, lilac and pale yellow gradient from the prompt. The input column stays neutral. After the fifth column, the animation returns to the second. White light crosses the active faces before they return to neutral glass. The captions use bold type. The two messages show whether the app is generating weights or simulating. The animation gives no estimate of time remaining.

[The 3D viewer](viewer/info.md) prepares the first frame while the loading screen is visible. The play button starts or pauses the recording on the card. A separate button over the picture expands the same recording to fill the app window. The arrow and Escape leave that view. Download remains available on the preview screen.

The landscape uses one animation clock for clouds.ts, tree.ts and wildlife.ts. The tree moves from the branches upward, with the roots fixed. The two deer graze on the right and three birds cross the sky. The photo, canopy and clouds have a fixed 8-pixel blur. The animals use a softer 3 to 5 pixel blur based on window width. It stays constant as they move. Reduce Motion keeps the scene still. The loop also stops when the app leaves the prompt or the window is hidden. The two loading captions shine over two seconds and immediately repeat.

The setup page uses handoff.css for layout and [agentPrompt.ts](agentPrompt.ts) to build a guide with the saved path, project, run and scene. The guide explains what the saved model reads and how to replay it. Earlier downloads reopen the v0.2.0 guide for the selected direction or the v0.1.0 SmolVLA instructions. Back returns to the preview or to the start screen if the guide was reopened.

The expanded viewer leaves the simulation unobstructed by result badges. The saved simulation still records success or failure when the scene supports scoring.
