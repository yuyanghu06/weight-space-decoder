# Windows training setup

`setup-vla-windows.ps1` creates or reuses the checkout's Python 3.12 environment. It installs the pinned Windows CUDA wheel and dependencies from `vla-windows-requirements.txt`, installs the package from this checkout and runs `pip check`. See the [handoff](../docs/windows-vla-handoff.md) for restoring the training data and using the two machines together.
