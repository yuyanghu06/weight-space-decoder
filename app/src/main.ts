import { invoke } from "@tauri-apps/api/core";
import { agentPrompt, type SavedDownload } from "./agentPrompt";
import { firstLaunch } from "./intro";
import { landscape } from "./landscape";
import { drawField, drawNetwork } from "./network";
import type { Trace, mountPreview } from "./viewer";

type Model = {
  id: string;
  simulationError: string | null;
};
type Screen = "start" | "loading" | "result" | "simulation" | "handoff";

const prompt = document.querySelector<HTMLInputElement>("#prompt")!;
const generate = document.querySelector<HTMLButtonElement>("#generate")!;
const download = document.querySelector<HTMLButtonElement>("#download")!;
const downloadVideo = document.querySelector<HTMLButtonElement>("#download-video")!;
const videoProgress = document.querySelector<HTMLElement>("#video-progress")!;
const test = document.querySelector<HTMLButtonElement>("#test")!;
const card = document.querySelector<HTMLElement>("#preview-card")!;
const play = document.querySelector<HTMLButtonElement>("#play")!;
const back = document.querySelector<HTMLButtonElement>("#back")!;
const simulation = document.querySelector<HTMLElement>("#simulation")!;
const stage = document.querySelector<HTMLElement>("#stage")!;
const error = document.querySelector<HTMLElement>("#error")!;
const savedGuide = document.querySelector<HTMLButtonElement>("#saved-guide")!;
const handoffTitle = document.querySelector<HTMLHeadingElement>("#handoff-title")!;
const handoffPath = document.querySelector<HTMLElement>("#handoff-path")!;
const handoffPrompt = document.querySelector<HTMLTextAreaElement>("#handoff-prompt")!;
const copyPrompt = document.querySelector<HTMLButtonElement>("#copy-prompt")!;
const copyStatus = document.querySelector<HTMLElement>("#copy-status")!;
const result = document.querySelector<HTMLElement>("#result")!;
const preview = document.querySelector<HTMLElement>("#preview")!;
const previewError = document.querySelector<HTMLElement>("#preview-error")!;
const [generating, simulating] = document.querySelectorAll("#progress span");
let model: Model;
let trace: Trace | undefined;
let player: Awaited<ReturnType<typeof mountPreview>> | undefined;
let disposeViewer: (() => void) | undefined;
let latestDownload: SavedDownload | null = null;
let handoffBack: "start" | "result" = "result";

const setClouds = landscape(document.querySelector("#landscape")!);
drawField(document.querySelector("#field")!);
const setLoading = drawNetwork(document.querySelector("#network")!);

function show(screen: Screen) {
  error.textContent = "";
  document.body.dataset.screen = screen;
  setClouds(screen === "start");
  setLoading(screen === "loading");
  for (const section of document.querySelectorAll("main > section")) {
    (section as HTMLElement).hidden = section.id !== screen;
  }
  if (screen === "simulation") simulation.append(downloadVideo);
  if (screen === "result") card.append(downloadVideo);
  back.hidden = screen !== "result" && screen !== "simulation" && screen !== "handoff";
  const backLabel = screen === "handoff" ? `Back to ${handoffBack}` : "Back";
  back.title = backLabel;
  back.setAttribute("aria-label", backLabel);
  if (screen === "start") prompt.focus();
}

function showError(reason: unknown) {
  error.textContent = reason instanceof Error ? reason.message : String(reason);
}

firstLaunch(() => show("start"));

prompt.addEventListener("input", () => {
  generate.disabled = !prompt.value.trim();
  error.textContent = "";
});

const form = prompt.form!;
form.addEventListener("pointermove", (event) => {
  const rect = form.getBoundingClientRect();
  form.style.setProperty("--light-x", `${event.clientX - rect.left}px`);
  form.style.setProperty("--light-y", `${event.clientY - rect.top}px`);
});

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const text = prompt.value.trim();
  if (!text) return;
  download.disabled = false;
  trace = undefined;
  card.hidden = true;
  previewError.textContent = "";
  generating.removeAttribute("aria-hidden");
  simulating.setAttribute("aria-hidden", "true");
  show("loading");
  try {
    model = await invoke<Model>("generate", { prompt: text });
  } catch (reason) {
    show("start");
    showError(reason);
    return;
  }

  if (model.simulationError) {
    previewError.textContent = model.simulationError;
    show("result");
    return;
  }
  generating.setAttribute("aria-hidden", "true");
  simulating.removeAttribute("aria-hidden");
  try {
    trace = await invoke<Trace>("simulate", { id: model.id });
    const { mountPreview } = await import("./viewer");
    // Size the real first frame behind the loading animation.
    result.classList.add("preparing");
    result.hidden = card.hidden = false;
    player = await mountPreview(preview, trace, (state) => {
      play.title = state;
      play.setAttribute("aria-label", state);
    });
  } catch (reason) {
    card.hidden = true;
    previewError.textContent = reason instanceof Error ? reason.message : String(reason);
  } finally {
    result.classList.remove("preparing");
    show("result");
  }
});

function showHandoff(saved: SavedDownload, origin: "start" | "result") {
  const setup = agentPrompt(saved);
  handoffBack = origin;
  handoffPath.textContent = saved.path;
  handoffPrompt.value = setup;
  copyStatus.textContent = "";
  show("handoff");
  handoffPrompt.scrollTop = 0;
  handoffTitle.focus({ preventScroll: true });
}

if ("__TAURI_INTERNALS__" in window) {
  void invoke<SavedDownload | null>("last_download").then((saved) => {
    if (!saved || latestDownload) return;
    latestDownload = saved;
    savedGuide.hidden = false;
  }).catch(() => {
    // A failure to retrieve a past guide should not block creating a model.
  });
}

savedGuide.addEventListener("click", () => {
  if (latestDownload) showHandoff(latestDownload, "start");
});

function setDownloadBusy(busy: boolean) {
  for (const button of [download, downloadVideo, back, test, play]) button.disabled = busy;
  stage.inert = busy;
}

download.addEventListener("click", async () => {
  if (play.getAttribute("aria-label") === "Pause") player?.toggle();
  setDownloadBusy(true);
  error.textContent = "";
  try {
    const saved = await invoke<SavedDownload | null>("download", { id: model.id });
    if (!saved) return;
    latestDownload = saved;
    savedGuide.hidden = false;
    showHandoff(saved, "result");
  } catch (reason) {
    showError(reason);
  } finally {
    setDownloadBusy(false);
    if (document.body.dataset.screen === "result") download.focus();
  }
});

downloadVideo.addEventListener("click", async () => {
  if (!player || downloadVideo.disabled || back.disabled) return;
  setDownloadBusy(true);
  error.textContent = "";
  downloadVideo.setAttribute("aria-busy", "true");
  videoProgress.textContent = "0%";
  try {
    const buffer = await player.exportVideo((percent) => {
      videoProgress.textContent = `${Math.round(percent)}%`;
    });
    await invoke<string | null>("download_video", new Uint8Array(buffer));
  } catch (reason) {
    showError(reason);
  } finally {
    videoProgress.textContent = "";
    downloadVideo.removeAttribute("aria-busy");
    setDownloadBusy(false);
    downloadVideo.focus({ preventScroll: true });
  }
});

copyPrompt.addEventListener("click", async () => {
  const setup = handoffPrompt.value;
  try {
    await navigator.clipboard.writeText(setup);
  } catch {
    if (document.body.dataset.screen !== "handoff" || handoffPrompt.value !== setup) return;
    handoffPrompt.select();
    if (!document.execCommand("copy")) {
      copyStatus.textContent = "Prompt selected. Press the copy shortcut.";
      return;
    }
    copyPrompt.focus({ preventScroll: true });
  }
  if (document.body.dataset.screen === "handoff" && handoffPrompt.value === setup) {
    copyStatus.textContent = "Copied.";
  }
});

play.addEventListener("click", () => player?.toggle());

test.addEventListener("click", async () => {
  if (!trace || back.disabled) return;
  back.disabled = true;
  try {
    show("simulation");
    const { mountViewer } = await import("./viewer");
    disposeViewer = await mountViewer(stage, trace);
  } catch (reason) {
    show("result");
    showError(reason);
  } finally {
    back.disabled = false;
  }
});

back.addEventListener("click", () => {
  if (document.body.dataset.screen === "handoff") {
    show(handoffBack);
    (handoffBack === "result" ? download : savedGuide).focus({ preventScroll: true });
  } else if (disposeViewer) {
    show("result");
    disposeViewer();
    disposeViewer = undefined;
  } else {
    player?.dispose();
    player = undefined;
    trace = undefined;
    show("start");
    prompt.select();
  }
});

window.addEventListener("keydown", (event) => {
  if (event.key === "Escape" && (disposeViewer || document.body.dataset.screen === "handoff")) {
    event.preventDefault();
    back.click();
  }
});
