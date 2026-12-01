// Research comprehension UI: a map of the papers, and a question box that lights it up.
import { createMap } from "/static/map.js";
import { esc, markdown } from "/static/md.js";
import { feedbackHTML, wireFeedback } from "/static/feedback.js";

const $ = (id) => document.getElementById(id);
const input = $("q");
const button = $("ask-btn");
const resultEl = $("result");
const captionEl = $("map-caption");
const STARTER_COUNT = 3;
let tryMap = null;
let starters = [];

/** Grow the question box to fit its text, so long questions aren't cut off. */
function grow() {
  input.style.height = "auto";
  input.style.height = input.scrollHeight + 2 + "px";
}

/* ---------- one answer ---------- */
function answerHTML(r, plain, isExample) {
  const conf = Math.round(r.confidence * 100);
  const banner = r.kind === "refusal"
    ? `<div class="banner refusal">These 100 papers can't answer that, so it declines instead of guessing.</div>`
    : r.kind === "limited"
      ? `<div class="banner limited">The evidence was thin, so it says what it found and what's missing.</div>`
      : "";
  const sources = r.citations.length
    ? `<ol class="sources">${r.citations.map((c) => `<li><button class="src" type="button" data-paper="${esc(c.paper_id)}">${esc(c.title)} <span>${esc(c.year || "")}</span></button></li>`).join("")}</ol>`
    : "";
  const work = [`<div><h4>Why it read the question this way</h4><p>${esc(r.router.reasoning || "No reason given.")}</p></div>`];
  if (r.sql) work.push(`<div><h4>The database lookup it ran</h4><pre>${esc(r.sql)}</pre></div>`);
  if (r.underlying) work.push(`<div><h4>What the lookup returned</h4><pre>${esc(r.underlying)}</pre></div>`);
  return `
    ${isExample ? `<span class="tag">Example</span>` : ""}
    <h3 class="q">${esc(plain || r.question)}</h3>
    ${plain && plain !== r.question ? `<p class="asked">Asked as: “${esc(r.question)}”</p>` : ""}
    <div class="trace">
      <span class="pill">Question type <b>${esc(r.tier_name)}</b></span>
      <span class="pill" title="How solid the evidence behind this answer is">Confident <b>${conf}%</b><span class="meter"><i style="width:${conf}%"></i></span></span>
      <span class="pill">Cost <b>${r.spent_usd > 0 ? "$" + r.spent_usd.toFixed(4) : "free, saved"}</b></span>
    </div>
    ${banner}
    <div class="answer">${markdown(r.answer)}</div>
    ${sources ? `<section class="block"><h4 class="eyebrow">Papers it used</h4>${sources}</section>` : ""}
    <details class="work"><summary>See how it got this answer</summary><div class="work-body">${work.join("")}</div></details>
    ${feedbackHTML(r.event_id)}`;
}

function showOnMap(r) {
  if (!tryMap) return;
  if (r.kind === "refusal") { tryMap.reset(); captionEl.textContent = "None of the papers could answer this one."; return; }
  const lit = tryMap.highlight(r.citations.map((c) => c.paper_id));
  captionEl.textContent = lit
    ? `Lit up: the ${lit} paper${lit === 1 ? "" : "s"} this answer used.${matchMedia("(hover: hover)").matches ? " Hover one in the list to find it." : ""}`
    : "This answer counted across all 100 papers.";
}

function render(r, plain, isExample) {
  resultEl.innerHTML = answerHTML(r, plain, isExample);
  showOnMap(r);
}

/* ---------- asking ---------- */
async function ask(question, plain) {
  question = question.trim();
  if (question.length < 3 || button.disabled) return;
  button.disabled = true;
  resultEl.innerHTML = `<h3 class="q">${esc(plain || question)}</h3>
    <div class="working"><span class="dots"><i></i><i></i><i></i></span><span id="stage">Working out what you're asking…</span></div>`;
  if (tryMap) tryMap.scan();
  captionEl.textContent = "Looking through the papers…";
  const stage = setTimeout(() => { const s = $("stage"); if (s) s.textContent = "Looking it up and writing the answer…"; }, 2500);
  try {
    const res = await fetch("/api/ask", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ question }) });
    const body = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(typeof body.detail === "string" ? body.detail : "That question couldn't be answered. Try rewording it.");
    render(body, plain);
  } catch (err) {
    if (tryMap) tryMap.reset();
    captionEl.textContent = "";
    resultEl.innerHTML = `<h3 class="q">${esc(plain || question)}</h3><div class="error">${esc(err.message || "Something went wrong. Is the server still running?")}</div>`;
  } finally {
    clearTimeout(stage);
    button.disabled = false;
  }
}

async function openPaper(id) {
  const drawer = $("drawer");
  $("drawer-body").innerHTML = `<p class="meta">Loading…</p>`;
  drawer.hidden = false;
  $("drawer-close").focus();
  try {
    const res = await fetch("/api/paper/" + encodeURIComponent(id));
    if (!res.ok) throw new Error("That paper isn't in the collection.");
    const p = await res.json();
    $("drawer-body").innerHTML = `
      <span class="eyebrow">${esc(p.venue || "Paper")} · ${esc(p.year || "")}</span>
      <h2 id="drawer-title">${esc(p.title)}</h2>
      <div class="meta">${esc(p.authors || "")}${p.citation_count != null ? ` · cited ${esc(Number(p.citation_count).toLocaleString())} times` : ""}</div>
      <p>${esc(p.abstract || "No summary saved for this paper.")}</p>`;
  } catch (err) {
    $("drawer-body").innerHTML = `<div class="error">${esc(err.message)}</div>`;
  }
}

/* ---------- wiring ---------- */
$("ask-form").addEventListener("submit", (e) => { e.preventDefault(); ask(input.value); });
input.addEventListener("input", grow);
input.addEventListener("keydown", (e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); ask(input.value); } });
document.addEventListener("click", (e) => {
  const chip = e.target.closest("[data-starter]");
  if (chip) { const s = starters[Number(chip.dataset.starter)]; input.value = s.label; grow(); ask(s.question, s.label); return; }
  const src = e.target.closest("[data-paper]");
  if (src) { openPaper(src.dataset.paper); return; }
  if (e.target.id === "drawer" || e.target.id === "drawer-close") $("drawer").hidden = true;
});
resultEl.addEventListener("pointerover", (e) => {
  const src = e.target.closest("[data-paper]");
  if (src && tryMap) tryMap.focus(src.dataset.paper);
});
document.addEventListener("keydown", (e) => { if (e.key === "Escape") $("drawer").hidden = true; });
wireFeedback(resultEl);

async function getJSON(url) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(url + " returned " + res.status);
  return res.json();
}

async function start() {
  const [meta, graph, sample] = await Promise.all([
    getJSON("/api/meta"),
    getJSON("/api/graph").catch(() => null),
    getJSON("/static/sample.json").catch(() => null),
  ]);
  $("n-papers").textContent = meta.corpus.papers;
  starters = meta.starters.slice(0, STARTER_COUNT);
  $("chips").innerHTML = starters.map((s, i) => `<button class="chip" type="button" data-starter="${i}">${esc(s.label)}</button>`).join("");
  if (graph) {
    try {
      createMap($("hero-map"), graph, { onPick: openPaper, labelTop: 5, fogVar: "--bg" });
      tryMap = createMap($("try-map"), graph, { onPick: openPaper, fogVar: "--card" });
    } catch (err) {
      document.body.classList.add("no-map"); // no WebGL: the page still works without the map
    }
  } else {
    document.body.classList.add("no-map");
  }
  if (sample) render(sample, "Which paper do the others mention the most?", true);
}

start().catch(() => {
  resultEl.innerHTML = `<div class="error">Couldn't load the papers. Check that the server started without errors.</div>`;
});
