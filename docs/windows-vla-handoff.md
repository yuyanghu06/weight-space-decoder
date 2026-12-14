# Resume Weight Space Decoder on Windows

The Windows PC trains 220 assigned specialist policies. The Mac keeps training the other specialists and the broad policies. Each machine can continue independently until it is time to combine the results. The PC needs a signed-in desktop session with an NVIDIA graphics driver for camera rendering, Git, 64-bit Python 3.12 with the Windows launcher, and access to the owner's private Hugging Face dataset. Use a short, local NTFS path. The training directory uses hard links and temporary files.

Use the [development branch](https://github.com/yuyanghu06/weight-space-decoder/tree/codex/vla-windows-dev) and the [private December 14 snapshot](https://huggingface.co/datasets/yuyanghu06/weight-space-decoder-training-archive/tree/ad30baf8156dc7de6b091864df65ac6d2f9c0190/vla/windows-20261214). The branch contains code. Training files stay under the ignored `.runs/` directory. The older [handoff](vla-training-handoff.md) describes the original experiment. The commands below apply to this run.

## 1. Clone and retrieve the global instructions

Run each block in PowerShell from the checkout root. Stop and inspect a failed command. Keep the virtual environment and the checkout when restarting. Clone once into an empty directory.

```powershell
git clone --branch codex/vla-windows-dev --single-branch https://github.com/yuyanghu06/weight-space-decoder.git .
git rev-parse HEAD
nvidia-smi
py -3.12 -m venv .venv
$P = ".\.venv\Scripts\python.exe"
& $P -m pip install "huggingface-hub==2.7.0"
& .\.venv\Scripts\hf.exe auth whoami
```

If necessary, have the owner sign in interactively using `hf auth login` from this environment. Download requires read access and returning the results requires write access to the private dataset. Keep tokens out of prompts, command arguments, logs and Git.

```powershell
& $P -m weight_space_decoder.vla_handoff --instructions-only
$CodexHome = if ($env:CODEX_HOME) { $env:CODEX_HOME } else { Join-Path $HOME ".codex" }
$Backup = Join-Path $CodexHome ("backups\wsd-" + (Get-Date -Format "yyyyMMdd-HHmmss"))
New-Item -ItemType Directory -Path $Backup -Force | Out-Null
foreach ($Name in "AGENTS.md","AGENT_WORKFLOW.md") {
    $Current = Join-Path $CodexHome $Name
    if (Test-Path -LiteralPath $Current -PathType Leaf) {
        Copy-Item -LiteralPath $Current -Destination $Backup
    }
}
```

The two source files are exact Mac copies in `.runs/vla/handoff/global/`. The command verifies them against the pinned snapshot. It leaves Codex settings alone. Read both originals and both existing Windows files privately. Use the owner's Mac files as the source of shared preferences. Sync the global `AGENTS.md` and `AGENT_WORKFLOW.md` at the root of the resolved Codex home. Replace stale versions of shared sections, preserve Windows-only instructions and local paths, and keep the relative link to the workflow. Retain platform-specific Mac guidance under its own heading when necessary. Never copy a Mac absolute path over a working Windows path. If the Windows files are missing, initialize them from these copies and adapt machine-specific paths. Keep these global files outside Git. Do not change credentials, client configurations or MCP servers.

Specifically verify **Orchestrating with subagents (2026-12-11)**. The main agent writes a task-specific prompt for each subagent, including the goal, context, allowed files, boundaries, checks and report. Delegate at least one assignment per task when available. Run independent work in parallel, sequence dependent tasks and give each writer exclusive file ownership. The main agent handles further delegation, independent testing and review, integration, fixes and the milestone journal. Apply the synced instructions in the current session immediately. Verify both files by reading them back. Record any Windows-specific differences and the backup path privately.

## 2. Set up and verify the PC

The target is a Ryzen 7 9850X3D with an RTX 5060 Ti 16 GB. The [setup script](../scripts/setup-vla-windows.ps1) installs the CUDA 13.2 build of PyTorch 2.15.0, MuJoCo 3.17.0 and the [pinned Python dependencies](../scripts/vla-windows-requirements.txt). A recent NVIDIA driver supporting CUDA 13.2 is recommended. Check [NVIDIA driver compatibility](https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html) if CUDA fails. No Mac Python environment or Mac binaries are needed.

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\setup-vla-windows.ps1
if ($LASTEXITCODE) { throw "Setup failed" }
$P = ".\.venv\Scripts\python.exe"
$env:PYTHONUTF8 = "1"
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:OPENBLAS_NUM_THREADS = "1"
$env:TOKENIZERS_PARALLELISM = "false"
$env:WSD_VLA_DEVICE = "cuda"
& $P -m weight_space_decoder.vla_handoff
if ($LASTEXITCODE) { throw "Restore failed" }
& $P -m weight_space_decoder.vla_later --status
& $P -m weight_space_decoder.vla_smoke
if ($LASTEXITCODE) { throw "Check the GPU, cameras and downloaded files" }
& $P -m unittest discover -s tests -p "test_vla_device.py"
```

The default restore downloads about 800 MB. It verifies the manifest, each archive and each restored file. Rerunning checks existing files and refuses conflicting content. Leave the original projection at `.runs/vla/dense/channels.pt` intact. Keep the environment variables above set in any new training shell.

The snapshot was taken December 14, 2026 at 1:08 PM Eastern. Before training, expect the following.

- `ready` is false. There are 12 passing broad policies. Tool use, two-pad sorting, three-pad sorting and sorting into boxes are missing. Rotation passed 4/5 screening trials but only 4/10 additional trials.
- Among 592 specialists, 130 passed and 89 completed all three fits below threshold. Of the 373 remaining, 220 belong to Windows and 153 to the Mac. There are no missing required inputs. The initial evidence SHA-256 is `cdb8dabc1af78d99fe59e3379d319f10b41146340ed9a923613bbe98b6938cb1`. Counts change after training.
- The smoke check must show the NVIDIA GPU, CUDA for both camera and policy checks, an archived demonstration completing, two changing camera views and six finite joint targets. The replay tests the environment. It is not evidence that a new model controls the robot successfully.

## 3. Train the Windows assignments

The only assigned list is `.runs/vla/handoff/windows.txt`. Its SHA-256 is `9b2235fcb68eb8bdf02b6ec7fa4b644dd5b732db5803bf7bf45cf4b18cc5e553`. The Mac skips these IDs through its separate local reservation. Keep the lists unchanged. Do not launch a second copy of the same queue.

```powershell
$Ids = ".runs/vla/handoff/windows.txt"
& $P -u -m weight_space_decoder.vla_workers --ids-file $Ids --workers 1 --limit 1
if ($LASTEXITCODE) { throw "Check the first specialist before scaling up" }
& $P -m weight_space_decoder.vla_later --status
```

The limit counts policies, never epochs. Confirm one more specialist reached a verified decision and its fit metadata shows CUDA. Each policy receives the original 40 training and 10 validation recordings, then five separate physical trials. A passing policy needs at least four completions. After a missed screen the trainer tries two alternative motion penalties. Each fit stops only after the validation error stops improving through two learning-rate reductions. A setting can finish with three verified failures. Such a setting is excluded from generator targets.

Run the remaining queue as a persistent process with separate logs. Start with two workers. Increase to four on a later start only if the completed settings per hour improve with sufficient system and GPU memory. Use measured throughput including camera rendering, training and simulation. Monitor workers, logs, free space and the counts in `--status`. The VLA command below resumes verified work and rechecks saved results. A partially trained individual fit may restart from its initialization.

```powershell
$Stamp = Get-Date -Format "yyyyMMdd-HHmmss"
$Proc = Start-Process -FilePath (Resolve-Path $P).Path -WorkingDirectory $PWD.Path -PassThru -ArgumentList @("-u","-m","weight_space_decoder.vla_workers","--ids-file",$Ids,"--workers","2") -RedirectStandardOutput ".runs\vla\windows-$Stamp.log" -RedirectStandardError ".runs\vla\windows-$Stamp.err"
$Proc.Id
Get-Content ".runs\vla\windows-$Stamp.log" -Tail 10
```

The Mac and Windows both work from the same snapshot. Windows only sees its own new results. A completed Windows run therefore still shows 153 unfinished settings on that copy. Confirm zero errors and no unfinished assigned ID before uploading. Save a brief dated milestone with the actual evidence.

## 4. Return verified results

Run on Windows with Hugging Face online. The return command rechecks all 220 records and publishes one new archive on the private dataset branch. It sends selected weights and simulation evidence for passing IDs and all three attempts for unsuccessful IDs. It excludes the personal instructions and unrelated work. It refuses a partial set or an existing return. Keep the Windows files until the coordinator confirms receipt.

```powershell
& $P -m weight_space_decoder.vla_return status
& $P -m weight_space_decoder.vla_return upload
```

Report the exact return commit printed by the command. On this run the Mac checks every 30 minutes for a complete return and imports it after verification. Its local log is `.runs/vla/resume/receive-windows.log` and a successful import creates `.runs/vla/handoff/receipt.json`. If that watcher is no longer active, the Mac can read `python -m weight_space_decoder.vla_return status`, then use `python -m weight_space_decoder.vla_return receive --revision RETURN_COMMIT` in the project environment. The importer verifies the reservation, evidence, file digests and local conflicts before adding files. Check local results first if the return was already imported. The Mac runs the separate ten-start confirmations. The existing coordinator waits for all 592 specialist decisions and 16 passing broad policies.

## 5. Only for an explicit transfer of coordinator duties

The Windows specialist job stops after the return. If the owner later transfers the entire run, stop duplicate scheduling on the old coordinator and reconcile all results added since the snapshot. Use `python -m weight_space_decoder.vla_transfer export --ids-file LIST --output FOLDER` and `python -m weight_space_decoder.vla_transfer import --ids-file LIST --input FOLDER` with a reviewed list of completed, missing IDs. Transfer newer broad files with their paired reports and trial hashes. Never overwrite newer local evidence.

For recovery from the original snapshot, `python -m weight_space_decoder.vla_handoff --full` additionally restores the training camera caches for the six combined studies and fetches the pinned MiniLM files used only to evaluate desktop scene lookup. The Mac's active temporary captures are excluded. The portable command `python -m weight_space_decoder.vla_combined` reconstructs needed recordings, then trains each unfinished behavior separately. The list `.runs/vla/handoff/remaining.txt` covers all unfinished specialists at snapshot time. It is for sole-machine recovery only. It includes the other computer's assignments.

Only a single coordinator can run `python -m weight_space_decoder.vla_later --device cuda` after `--status` is ready. The current Mac already has a waiting coordinator. See the [training guide](vla-training.md), [measured results](../milestones/generated-vla/results.md), [beta findings](general-beta.md) and [extrapolation study](beta-extrapolation.md).

- Keep the 100,454,310-parameter generator with its eight-step diffusion planner and autoregressive layer decoder. Train to convergence with 32 varied descriptions per accepted policy, four tuning descriptions and six held-out descriptions. The generator writes all 18 trainable VLA tensors.
- Keep the shared frozen TinyCLIP image and text model. Every active turn the VLA alone reads scene and wrist views, the configurable system prompt and the task, then predicts six joint targets. Never use simulator coordinates, scripted motion, policy lookup or external action routing for control.
- Hill climb the generator in five groups of three and one final behavior. Every failure earns a negative reward. Recheck all 16 after each group and roll back regressions. Check larger matched samples before freezing. Reuse each generated file across randomized and out-of-range layouts. Test changes to images, scenes and language. Report simulation outcomes separately from numerical loss, weight errors and scene lookup.

Do not publish a release or replace the deployed beta. Discuss any architecture change with the user first.
