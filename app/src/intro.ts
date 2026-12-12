const quotes = [
  "The future of VLA training.",
  "Describe what you want",
  "and a model gets written",
  "From scratch.",
  "No training required.",
  "Are you ready for the future?",
];
const completed = "weight-space-decoder.intro-complete";
const readingWordsPerMinute = 238;
const reduced = matchMedia("(prefers-reduced-motion: reduce)");
const pause = (ms: number) => new Promise<void>((resolve) => setTimeout(resolve, ms));

async function typeLine(heading: HTMLElement, text: string) {
  heading.setAttribute("aria-label", text);
  if (reduced.matches) {
    heading.textContent = text;
    return;
  }

  // Reserve every letter from the outset so the text never shifts as it types.
  const letters = Array.from(text, (character) => {
    const span = document.createElement("span");
    span.textContent = character;
    span.setAttribute("aria-hidden", "true");
    return span;
  });
  heading.replaceChildren(...letters);
  for (const [i, letter] of letters.entries()) {
    letters[i - 1]?.classList.remove("cursor");
    letter.classList.add("typed", "cursor");
    if (i < letters.length - 1) await pause(43);
  }
}

export async function firstLaunch(enter: () => void) {
  const preview = import.meta.env.DEV && import.meta.env.VITE_SHOW_INTRO === "1";
  if (import.meta.env.DEV ? !preview : localStorage.getItem(completed)) {
    enter();
    return;
  }

  // Render the actual landscape and centered form underneath this opaque layer.
  const start = document.querySelector<HTMLElement>("#start")!;
  const intro = document.querySelector<HTMLElement>("#intro")!;
  const line = document.querySelector<HTMLElement>("#intro-line")!;
  const hint = document.querySelector<HTMLElement>("#intro-hint")!;
  start.inert = true;
  start.hidden = intro.hidden = false;

  for (const [i, text] of quotes.entries()) {
    await typeLine(line, text);
    if (i === quotes.length - 1) break;
    // Give the reader one full pass over the line once every word is visible.
    await pause(text.split(/\s+/).length * 60_000 / readingWordsPerMinute);
    if (!reduced.matches) {
      await line.animate({ opacity: [1, 0] }, { duration: 380, easing: "ease-in-out" }).finished;
    }
  }
  hint.hidden = false;

  function begin(event: KeyboardEvent) {
    event.preventDefault();
    if (event.repeat) return;
    window.removeEventListener("keydown", begin, true);
    line.querySelector(".cursor")?.classList.remove("cursor");
    if (!import.meta.env.DEV) localStorage.setItem(completed, "1");

    // A held key can keep sending keydowns even after the prompt gets focus.
    function blockRepeat(next: KeyboardEvent) {
      if (next.repeat && next.code === event.code) next.preventDefault();
      else window.removeEventListener("keydown", blockRepeat, true);
    }
    window.addEventListener("keydown", blockRepeat, true);

    function reveal() {
      start.inert = false;
      enter();
    }
    if (reduced.matches) reveal();
    else intro.animate({ opacity: [1, 0] }, { duration: 700, easing: "ease-in-out", fill: "forwards" })
      .finished.then(reveal);
  }
  window.addEventListener("keydown", begin, true);
}
