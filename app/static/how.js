// "How it works": walks one real question at a time through the four steps.
// Answers below are the system's saved answers to these questions.
const EXAMPLES = [
  { q: "Which year had the most papers?", type: "Counting", route: "count",
    answer: "2020, with 13 papers", srcs: [], note: "Counted across all 100 papers" },
  { q: "Which paper do the others mention most?", type: "Who cites whom", route: "cite",
    answer: "AffectNet, tied with two others at 16 mentions each", srcs: ["AffectNet", "Going Deeper…", "Learning Active Facial Patches"] },
  { q: "Will newer models replace the older ones by 2030?", type: "Not in these papers", route: null,
    answer: "It declines: the papers can't predict the future", srcs: [], note: "Suggests asking about past trends instead" },
];
const STEP_MS = 1400;
const HOLD_MS = 2200;

const steps = document.getElementById("steps");
const items = [...steps.querySelectorAll("li")];
const fill = document.getElementById("track-fill");
const $ = (id) => document.getElementById(id);
const reduceMotion = matchMedia("(prefers-reduced-motion: reduce)").matches;

function swap(el, html) {
  el.classList.add("swap", "out");
  setTimeout(() => { el.innerHTML = html; el.classList.remove("out"); }, 180);
}
const esc = (s) => s.replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

function showExample(ex) {
  swap($("how-q"), esc(ex.q));
  swap($("how-type"), esc(ex.type));
  document.querySelectorAll(".route").forEach((r) => r.classList.toggle("hit", r.dataset.route === ex.route));
  document.querySelector(".viz-look").classList.toggle("none", !ex.route);
  swap($("how-answer"), esc(ex.answer));
  swap($("how-srcs"), ex.srcs.length ? ex.srcs.map((s) => `<u>${esc(s)}</u>`).join("") : ex.note ? `<small>${esc(ex.note)}</small>` : "");
}

function setStep(n) {
  items.forEach((li, i) => { li.classList.toggle("on", i === n); li.classList.toggle("done", i < n); });
  fill.style.transform = `scaleX(${(n + 1) / items.length})`;
}

let visible = false, timer = null, example = 0, step = -1;
function tick() {
  if (!visible) { timer = null; return; }
  step += 1;
  if (step === items.length) {
    step = -1;
    example = (example + 1) % EXAMPLES.length;
    items.forEach((li) => li.classList.remove("on", "done"));
    fill.style.transform = "scaleX(0)";
    timer = setTimeout(tick, 500);
    return;
  }
  if (step === 0) showExample(EXAMPLES[example]);
  setStep(step);
  timer = setTimeout(tick, step === items.length - 1 ? HOLD_MS : STEP_MS);
}

showExample(EXAMPLES[0]);
if (reduceMotion) {
  setStep(items.length - 1);
} else {
  steps.classList.add("playing");
  new IntersectionObserver(([e]) => {
    visible = e.isIntersecting;
    if (visible && !timer) tick();
  }, { threshold: 0.4 }).observe(steps);
}
