# Mac window

[v0.4.0 Beta 1](../../README.md#install-the-beta) places the native close, minimize and zoom buttons directly over the window background. [tauri.conf.json](tauri.conf.json) hides the title and allows the interface to start a window drag. The bundle uses local assets from `../dist`.

The installer verifies the [Hugging Face weights](https://huggingface.co/yuyanghu06/weight-space-decoder/tree/v0.4.0-beta.1). [The Rust launcher](src/info.md) starts Python in the project folder recorded at build time. Each prompt produces a complete movement model under `.runs/desktop/`. Download copies that model to the path you choose.

`Cargo.lock` pins the Rust dependencies. [Rebuild the app](../info.md#build-the-mac-app) after changes to the interface or launcher.
