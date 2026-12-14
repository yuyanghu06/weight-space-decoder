# Windows owns the full Weight Space Decoder run

**December 14, 2026, 1:33 PM Eastern.** This replaces the earlier split between two machines. All Mac training, confirmation, coordination and result collection stopped. Windows owns the rest of Stage 1, training the generator, hill climbing, final evaluation and half-hour reports. Do not run `vla_return upload` or wait for a Mac process. No release or deployment is authorized.

The [development branch](https://github.com/yuyanghu06/weight-space-decoder/tree/codex/vla-windows-dev) uses the [private full snapshot](https://huggingface.co/datasets/yuyanghu06/weight-space-decoder-training-archive/tree/d178bfda6defd8c349810b6d83f3cbc609c2c023/vla/windows-20261214) at `d178bfda6defd8c349810b6d83f3cbc609c2c023`. The Mac copy stays stopped and available for recovery. The PC does not need the Mac online.

## 1. If you already started from the first prompt

Keep this checkout, its `.runs` directory, virtual environment, logs and active training. In PowerShell, inspect the current branch, changes, worker processes and the latest local training logs. Do not reset, clean or overwrite Windows edits.

```powershell
git status --short --branch
git remote get-url origin
Get-CimInstance Win32_Process | Where-Object { $_.Name -like "python*" -and $_.CommandLine -match 'vla_workers|vla_combined|vla_confirm|vla_later|spawn_main' } | Select-Object ProcessId,ParentProcessId,CommandLine
Get-ChildItem .runs\vla\windows-*.log -ErrorAction SilentlyContinue | Sort-Object LastWriteTime -Descending | Select-Object -First 4
```

Use the existing `codex/vla-windows-dev` checkout of `yuyanghu06/weight-space-decoder`. If it still contains the original instructions, update it now.

```powershell
git fetch origin codex/vla-windows-dev
if ($LASTEXITCODE) { throw "Fetch failed" }
git merge --ff-only origin/codex/vla-windows-dev
if ($LASTEXITCODE) { throw "Preserve Windows edits and reconcile the branch before continuing" }
git rev-parse HEAD
```

If local work blocks the update, save it separately and reconcile it with the new branch, retaining both sets of milestone entries. Do not share personal files or credentials. Reread `AGENTS.md`, this guide, [current training](vla-training.md), [milestones](../milestones/milestone.md), [prior datasets](vla-training-handoff.md), [beta findings](general-beta.md) and [range tests](beta-extrapolation.md).

- If the original 220-ID queue is running, let it continue. Cancel any planned upload or automatic exit after the return. Its assignment is separate from the Mac additions. The full restore can run alongside it once the earlier download is done. Do not start a second overlapping queue.
- Keep a completed global instruction sync. If setup is unfinished, complete just the missing steps in section 2. Never reinstall packages under an active worker.
- If already set up, proceed directly to section 3. Arrange the local Windows monitoring in section 6 immediately.

## 2. New checkout or unfinished setup only

Use a short local NTFS path, a signed-in Windows desktop, 64-bit Python 3.12, Git and a working NVIDIA driver. Run the clone command only in an empty folder. Skip commands already completed in this checkout.

```powershell
git clone --branch codex/vla-windows-dev --single-branch https://github.com/yuyanghu06/weight-space-decoder.git .
git rev-parse HEAD
nvidia-smi
py -3.12 -m venv .venv
$P = ".\.venv\Scripts\python.exe"
& $P -m pip install "huggingface-hub==2.7.0"
& .\.venv\Scripts\hf.exe auth whoami
```

If necessary, have the owner sign in interactively using `hf auth login` from this environment. Only read access to the private training dataset is required. Keep tokens out of prompts, command arguments, logs and Git.

```powershell
& $P -m weight_space_decoder.vla_handoff --instructions-only
if ($LASTEXITCODE) { throw "Check private archive access" }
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

Use all eight subagents. The lead agent owns the milestone journal. Keep the synced global instructions private.

Only if the Python environment still needs installation, run the [setup script](../scripts/setup-vla-windows.ps1). It installs the [pinned packages](../scripts/vla-windows-requirements.txt), including the Windows CUDA 13.2 build of PyTorch 2.15 and MuJoCo 3.17. Check [driver compatibility](https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html) if CUDA fails.

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\setup-vla-windows.ps1
if ($LASTEXITCODE) { throw "Setup failed" }
```

## 3. Restore all training inputs and the final Mac progress

Use the checkout root. Repeat the variable assignments in each new training shell. Keep Hugging Face online during the restore. The full private snapshot needs about 4.5 GB of downloads and 5.1 GB for extracted files. Leave additional space for Python, temporary camera recordings and later training. The machine is an RTX 5060 Ti 16 GB and Ryzen 7 9850X3D.

```powershell
$P = ".\.venv\Scripts\python.exe"
$env:PYTHONUTF8 = "1"
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:OPENBLAS_NUM_THREADS = "1"
$env:TOKENIZERS_PARALLELISM = "false"
$env:WSD_VLA_DEVICE = "cuda"
nvidia-smi
& .\.venv\Scripts\hf.exe auth whoami
& $P -m weight_space_decoder.vla_handoff --full
if ($LASTEXITCODE) { throw "Check the download or reported file conflict" }
if (Test-Path .runs\vla\archive\reserved-windows.txt) { throw "The obsolete Mac-only reservation would skip Windows jobs. Inspect and move it outside the archive." }
& $P -m weight_space_decoder.vla_later --status
if ($LASTEXITCODE) { throw "Inspect the training reports" }
& $P -m weight_space_decoder.vla_smoke
if ($LASTEXITCODE) { throw "Check the NVIDIA driver, camera rendering and restored files" }
```

The restore checks the signed-in account's access, the pinned file list, archive hashes and every restored file. It adds missing files, leaves other Windows work alone and refuses conflicting bytes. Keep the original `.runs/vla/dense/channels.pt`. If a conflict occurs, inspect and back up both versions before reconciling them. The six broad camera caches are included. MiniLM is downloaded only for measuring desktop scene selection. TinyCLIP is the frozen model shared by generation and control.

The smoke check should show the NVIDIA GPU, CUDA for camera and policy, two distinct changing views, a successful archived demonstration and six finite predicted targets. This checks setup. Count only unassisted policy trials as actual simulation completions.

### Expected starting point

Use `.runs/vla/handoff/takeover.json` as the baseline. `snapshot.json` and the old assignment lists record the earlier 1:08 PM split. The new update adds five verified passes, six follow-up reports, finished sorting attempts and the latest tool-use evidence. It contains no Mac reservation.

| Individual policies | Passed | Finished below threshold | Unfinished | Additional simulations on passing files |
|---|---:|---:|---:|---:|
| Broad | 12 of 16 | 0 | 4 | 91/120 |
| Specialists | 135 of 592 | 89 | 368 | 1,132/1,350 |

With no Windows decisions yet, `ready` is false, `supervised` is `not started`, both lists of invalid inputs are empty and `evidence_sha256` is `c416edd9106daf3a88601f3a937f762702393f7695dde565aeb48ce7f5c3b0ab`. If Windows has made progress, the counts and digest can legitimately differ. Verify the extra results and preserve them. Never revert to reproduce these numbers.

## 4. Finish Stage 1 on Windows

Run long commands in persistent processes with separate, timestamped output and error logs under `.runs/vla/`. Record IDs, log locations and exit codes. Check memory and actual completed policies per hour before increasing worker count. Camera rendering, simulation and some evaluation use the CPU. The intended GPU accelerates fitting and image encoding. Do not start duplicate workers.

**Broad policies.** The PC can begin these even while the old specialist queue runs if memory allows. Run one broad job. The four remaining behaviors train separately on their own data.

```powershell
& $P -u -m weight_space_decoder.vla_combined --groups tool sort sort_three sort_boxes
if ($LASTEXITCODE) { throw "Inspect the broad training log" }
& $P -m weight_space_decoder.vla_later --status
```

Tool use completed 1/5 unassisted trials after continuation. Its next fit stopped at epoch 110 before convergence. The command recognizes the completed attempt, reconstructs recordings and restarts the unfinished fit. Two-pad sorting, three-pad sorting and sorting into boxes follow. Check rotation separately in reports because it passed 4/5 screening trials but scored 4/10 on additional layouts.

A successful process exit can still leave failed behaviors. Check `broad_missing`. For misses, inspect unassisted trials, improve the training examples using training layouts only, fit to convergence in a fresh directory and recheck with `vla_validate --teachers FOLDER --groups GROUP`. Collect only qualifying files with `vla_validate --assemble FOLDER --teachers .runs/vla/selected`. Run ten extra starts from 231000 on the same weights. Retain the reviewed box, drawer and screwdriver choices. Repeating a finished failed fit without changing the training data or training settings will not remedy it. Preserve the architecture and acceptance rule.

**Specialists.** The new list contains the original 220 plus the 148 remaining on the Mac at shutdown. Wait for the old worker pool to exit before using this list. Existing successes and completed failures are rechecked and skipped. If the old queue is still running, monitor it while doing the unrelated broad work. Ignore its old return step. If no specialist has yet been verified on this GPU, first run the one-policy check.

```powershell
$Ids = ".runs/vla/handoff/takeover.txt"
& $P -u -m weight_space_decoder.vla_workers --ids-file $Ids --workers 1 --limit 1
if ($LASTEXITCODE) { throw "Check this policy's fit and simulation evidence" }
```

The first pending sorter already has a completed Mac fit awaiting simulation. If the first decision reuses it, repeat the one-policy check until a new fit runs and verify its CUDA device and simulation outcome. Then run the remaining queue. No need to finish the original 220 separately if that queue was never started or has exited.

```powershell
$Ids = ".runs/vla/handoff/takeover.txt"
$Stamp = Get-Date -Format "yyyyMMdd-HHmmss"
$Proc = Start-Process -FilePath (Resolve-Path $P).Path -WorkingDirectory $PWD.Path -PassThru -ArgumentList @("-u","-m","weight_space_decoder.vla_workers","--ids-file",$Ids,"--workers","2") -RedirectStandardOutput ".runs\vla\windows-$Stamp.log" -RedirectStandardError ".runs\vla\windows-$Stamp.err"
$Proc.Id
Get-Content ".runs\vla\windows-$Stamp.log" -Tail 10
```

Each specialist uses its own 40 training and 10 validation recordings. Train until validation stops improving after two learning rate reductions. Test on five separate starts. Four successes qualify the policy. If needed, try two other motion penalties, each to convergence. After three verified failures, retain the evidence and exclude the file from generator training. Resume the same list after any worker errors. A converged fit awaiting simulation is reused. An interrupted fit without a final report may restart.

Once the workers finish, check the queue summary for errors and unfinished IDs. Run the extra ten-start checks on passing models. This command verifies existing confirmations and only simulates missing ones. It can also be run between batches.

```powershell
& $P -u -m weight_space_decoder.vla_confirm
if ($LASTEXITCODE) { throw "Check the additional simulation reports" }
& $P -m weight_space_decoder.vla_later --status
```

## 5. Train the generator, hill climb and evaluate on this PC

Run one coordinator only after all 16 broad policies pass, all 592 specialists have verified outcomes and the status JSON says `ready` is true. A zero exit code from `--status` alone does not establish readiness. The coordinator exits if blocked and does not wait for missing work.

```powershell
$State = & $P -m weight_space_decoder.vla_later --status | ConvertFrom-Json
if ($LASTEXITCODE -or -not $State.ready) { throw "Finish missing individual studies and inputs first" }
& $P -u -m weight_space_decoder.vla_later --device cuda
if ($LASTEXITCODE) { throw "Inspect the last completed stage and saved evidence before resuming" }
```

The coordinator runs the following stages in order.

1. Train the 100,454,310-parameter generator to convergence. Each epoch uses all 32 varied descriptions per accepted policy in shuffled order. Keep four tuning descriptions and six final descriptions separate per policy. The eight-step diffusion planner feeds the autoregressive layer decoder, which writes all 18 trainable tensors. Keep the best validation result through two learning rate reductions and a final stall. A partial supervised fit cannot resume mid-epoch. Preserve incomplete files separately after diagnosing a failure and restart that fit. Keep successful stages intact.
2. Hill climb the generator itself in five groups of three plus the final box sorter. Test 12 proposals per group on eight matched training starts per behavior. Reward success and progress. Every failure stays strictly negative. After each group, retest all 16 behaviors on 16 validation starts each. Roll back any lost win or any behavior's drop in mean reward. Recheck full sweeps on 64 starts per behavior against the prior best and supervised generator. Halve changes on stalls. Three consecutive stalled sweeps establish convergence. Resume saved decisions with the same settings.
3. Freeze one complete policy per prompt and reuse its bytes across layouts. Compare familiar and six unseen descriptions on fresh starts, including 64 per broad behavior and five per eligible specialist. Check shifted ranges, swapped and hidden cameras, changed instructions and mid-run scene changes. Distinguish sensitivity from correct responses. Report actual success counts and trial counts separately from validation loss, weight reconstruction and desktop scene selection. If final tests inform fixes, reserve new unseen prompts and starts for a new final comparison.

At each turn the generated VLA alone receives current frozen scene and wrist features plus the configurable system and task text. It predicts six joint targets. Never supply simulator coordinates, scripted trajectories, selected policies or external action routing. Keep all training in simulation. Get the user's approval before changing this architecture or publishing or replacing the beta.

## 6. Monitoring and records

Set up or update one recurring check **in the Windows chat** every 30 minutes. Verify it was scheduled. The Mac monitor is paused. Report even when unchanged, including local time, progress since the last check, active jobs, any stalls, remaining work and the next action. Read local processes, logs, `vla_later --status` and the saved simulation reports. Keep individual and generated results separate. During hill climbing report all-behavior retests and rollbacks. Continue while blocked, diagnose problems and resume through final evaluation. Pause the monitor after reporting final results or when the user asks.

Keep [the journal](../milestones/milestone.md), [to-do list](../milestones/to-do.md), [results](../milestones/generated-vla/results.md) and dated history up to date after meaningful changes. Preserve the [original beta](general-beta.md). No transfer back to the Mac is required.
