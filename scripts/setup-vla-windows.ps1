# Run from a signed-in Windows x64 desktop with the Python 3.12 launcher.
# NVIDIA R595 or newer is recommended for the included CUDA 13.2 runtime.
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$Venv = Join-Path $Root ".venv"
$Python = Join-Path $Venv "Scripts\python.exe"
$Requirements = Join-Path $PSScriptRoot "vla-windows-requirements.txt"

if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) {
    & py -3.12 -m venv $Venv
    if ($LASTEXITCODE -ne 0) { throw "Could not create .venv with Python 3.12." }
}

& $Python -c "import sys, sysconfig; sys.exit(0 if sys.version_info[:2] == (3, 12) and sysconfig.get_platform() == 'win-amd64' else 1)"
if ($LASTEXITCODE -ne 0) { throw "The project .venv must use Windows x64 Python 3.12." }

& $Python -m pip install --only-binary=:all: --requirement $Requirements
if ($LASTEXITCODE -ne 0) { throw "Could not install the Windows VLA dependencies." }
& $Python -m pip install --no-deps --editable $Root
if ($LASTEXITCODE -ne 0) { throw "Could not install the local project." }
& $Python -m pip check
if ($LASTEXITCODE -ne 0) { throw "The installed packages have conflicting requirements." }

Write-Host "Environment ready. After restoring the training files, run from the project root"
Write-Host '$env:WSD_VLA_DEVICE = "cuda"'
Write-Host '.\.venv\Scripts\python.exe -m weight_space_decoder.vla_smoke'
