# Mac window

[v0.3.0 Alpha](../../README.md#install-the-v030-alpha) places the native close, minimize and zoom buttons directly over the window background. [tauri.conf.json](tauri.conf.json) hides the title and allows the interface to start a window drag. The bundle uses local assets from `../dist`.

The installer fetches the [generated-movement-v2 generator](https://huggingface.co/yuyanghu06/weight-space-decoder/tree/generated-movement-v2) into `.runs/weightgen/generator.pt`. [The Rust launcher](src/info.md) starts Python in the project folder recorded at build time. Each prompt produces a complete movement model under `.runs/desktop/`. Download copies that model to the path you choose.

`Cargo.lock` pins the Rust dependencies. [Rebuild the app](../info.md#build-the-mac-app) after changes to the interface or launcher.
