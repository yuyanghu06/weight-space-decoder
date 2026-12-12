# Mac window

tauri.conf.json puts the native close, minimize and zoom buttons over the window background and keeps the app title out of the view. The frontend can start a window drag. The bundle uses local assets from ../dist.

[The Rust launcher](src/info.md) starts Python in the project folder compiled into the executable. Cargo.lock pins its Rust dependencies. Use the [build instructions](../info.md) after changes to the interface or launcher.
