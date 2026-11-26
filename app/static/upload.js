// Ask questions about your own documents: upload, watch them get read, then ask.
import { createMap } from "/static/map.js";
import { esc, markdown } from "/static/md.js";

const $ = (id) => document.getElementById(id);
const KEY = "docs-session";
const POLL_MS = 700;
const MAP_LABELS = 5;
let sid = sessionStorage.getItem(KEY);
let map = null;
let lastAnswer = null;

const views = { drop: $("drop-view"), reading: $("reading-view"), ask: $("ask-view") };
function show(name) { Object.entries(views).forEach(([k, el]) => { el.hidden = k !== name; }); }

async function api(path, options = {}) {
  const res = await fetch(path, options);
  const body = res.status === 204 ? {} : await res.json().catch(() => ({}));
  if (!res.ok) throw Object.assign(new Error(typeof body.detail === "string" ? body.detail : "Something went wrong."), { status: res.status });
  return body;
}

/* ---------- uploading and reading ---------- */
function dropError(message) {
  let el = document.querySelector(".drop-error");
  if (!el) { el = document.createElement("p"); el.className = "error drop-error"; $("drop").after(el); }
  el.textContent = message;
}

async function upload(fileList) {
  const files = [...fileList];
  if (!files.length) return;
  try {
    if (!sid) { sid = (await api("/api/docs", { method: "POST" })).id; sessionStorage.setItem(KEY, sid); }
    const form = new FormData();
    files.forEach((f) => form.append("files", f, f.name));
    renderReading({ total: files.length, read: 0, skipped: 0, files: files.map((f) => ({ name: f.name, state: "waiting" })) }, "Uploading…");
    show("reading");
    await api(`/api/docs/${sid}/files`, { method: "POST", body: form });
    poll();
  } catch (err) {
    if (err.status === 404) { forgetLocally(); }
    show(map ? "ask" : "drop");
    if (map) renderError(err.message); else dropError(err.message);
  }
}

function renderReading(s, label) {
  const done = s.read + s.skipped;
  $("reading-label").textContent = label || "Reading your files…";
  $("reading-count").textContent = `${done} of ${s.total}`;
  $("reading-bar").style.transform = `scaleX(${s.total ? done / s.total : 0})`;
  $("file-list").innerHTML = s.files.map((f) =>
    `<li class="${f.state}"><span>${esc(f.title || f.name)}</span><small>${f.state === "read" ? `${f.pages} page${f.pages === 1 ? "" : "s"}` : f.state === "skipped" ? esc(f.error.replace(f.name, "").trim()) : "waiting"}</small></li>`).join("");
}

async function poll() {
  try {
    const s = await api(`/api/docs/${sid}`);
    if (s.state === "reading") { renderReading(s); setTimeout(poll, POLL_MS); return; }
    if (s.state === "ready") { showAsk(s); return; }
    renderReading(s);
    show("drop");
    dropError("None of those files could be read. " + s.files.map((f) => f.error).filter(Boolean).join(" "));
  } catch (err) {
    forgetLocally();
    show("drop");
    dropError(err.message);
  }
}

/* ---------- asking ---------- */
function showAsk(s) {
  show("ask");
  const skipped = s.files.filter((f) => f.state === "skipped");
  $("doc-summary").innerHTML = `${s.read} document${s.read === 1 ? "" : "s"}` +
    (skipped.length ? ` · <span title="${esc(skipped.map((f) => f.error).join("\n"))}">${skipped.length} skipped</span>` : "");
  if (map) map.dispose();
  try {
    map = createMap($("doc-map"), s.map, { onPick: openDoc, labelTop: Math.min(MAP_LABELS, s.read), fogVar: "--card" });
  } catch (err) {
    map = null;
    document.body.classList.add("no-map");
  }
  $("map-caption").textContent = "Each dot is one of your documents, sized by page count. Lines join documents that use similar words.";
  if (!lastAnswer) $("result").innerHTML = `<p class="placeholder">Ask something your documents should answer. Each answer names the document and page it came from.</p>`;
  $("q").focus();
}

// Same citation forms the server accepts: [1], [1, 2], [1; 2], [1-3], [Passage 2].
const CITE = /\[(?:passages?\s*)?(\d+(?:\s*[,;\u2013-]\s*\d+)*)\]/gi;

function citeLinks(html, citations) {
  const byPassage = new Map();
  citations.forEach((c, i) => c.ns.forEach((n) => byPassage.set(n, i)));
  return html.replace(CITE, (_, group) => {
    const numbers = group.split(/\s*[,;]\s*/).flatMap((part) => {
      const [a, b = a] = part.split(/\s*[\u2013-]\s*/).map(Number);
      return b - a < 20 ? Array.from({ length: b - a + 1 }, (_, k) => a + k) : [a, b];
    });
    const sources = [...new Set(numbers.map((n) => byPassage.get(n)).filter((i) => i !== undefined))];
    return sources.map((i) => `<button class="cite" type="button" data-src="${i}">${i + 1}</button>`).join("");
  });
}

function answerHTML(r) {
  const conf = Math.round(r.confidence * 100);
  const banner = r.kind === "refusal" ? `<div class="banner refusal">This needs a judgment your documents can't make, so it declines instead of guessing.</div>`
    : r.kind === "limited" ? `<div class="banner limited">Not enough in your documents to answer with confidence.</div>` : "";
  const pills = [`<span class="pill">Question type <b>${esc(r.tier_name)}</b></span>`];
  if (r.kind === "answer") pills.push(`<span class="pill" title="How closely the best passage matched the question">Confident <b>${conf}%</b><span class="meter"><i style="width:${conf}%"></i></span></span>`);
  pills.push(`<span class="pill">Cost <b>${r.spent_usd > 0 ? "$" + r.spent_usd.toFixed(4) : "free, saved"}</b></span>`);
  const sources = r.citations.length ? `<section class="block"><h4 class="eyebrow">Where it came from</h4><ol class="sources">${r.citations.map((c, i) =>
    `<li><button class="src" type="button" data-src="${i}"><span class="num">${i + 1}</span>${esc(c.title)} <span>page ${c.page}</span></button></li>`).join("")}</ol></section>` : "";
  const evidence = r.evidence.length ? `<div><h4>Closest passages it found</h4>${r.evidence.map((e) =>
    `<p class="passage"><b>${esc(e.document)}, page ${e.page}</b> · match ${e.match}<br>${esc(e.text)}…</p>`).join("")}</div>` : "";
  return `<h3 class="q">${esc(r.question)}</h3><div class="trace">${pills.join("")}</div>${banner}
    <div class="answer">${citeLinks(markdown(r.answer), r.citations)}</div>${sources}
    <details class="work"><summary>See how it got this answer</summary><div class="work-body">
      <div><h4>How it read the question</h4><p>${esc(r.router.reasoning || "No reason given.")}</p></div>${evidence}</div></details>`;
}

function renderError(message) {
  $("result").innerHTML = `<div class="error">${esc(message)}</div>`;
}

async function ask(question) {
  question = question.trim();
  const button = $("ask-btn");
  if (question.length < 3 || button.disabled) return;
  button.disabled = true;
  $("result").innerHTML = `<h3 class="q">${esc(question)}</h3><div class="working"><span class="dots"><i></i><i></i><i></i></span><span>Finding the passages that match, then writing the answer…</span></div>`;
  if (map) map.scan();
  try {
    const r = await api(`/api/docs/${sid}/ask`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ question }) });
    lastAnswer = r;
    $("result").innerHTML = answerHTML(r);
    if (map) {
      const lit = map.highlight(r.citations.map((c) => c.paper_id));
      $("map-caption").textContent = lit ? `Lit up: the ${lit} document${lit === 1 ? "" : "s"} this answer used.` : "No document answered this one.";
      if (!lit) map.reset();
    }
  } catch (err) {
    if (map) map.reset();
    if (err.status === 404) { forgetLocally(); show("drop"); dropError(err.message); return; }
    renderError(err.message);
  } finally {
    button.disabled = false;
  }
}

/* ---------- reading a source ---------- */
function openSource(i) {
  const c = lastAnswer && lastAnswer.citations[i];
  if (!c) return;
  $("drawer-body").innerHTML = `<span class="eyebrow">${esc(c.name)} · page ${c.page}</span><h2 id="drawer-title">${esc(c.title)}</h2>
    <p class="meta">The passage the answer used:</p><blockquote class="quote">${esc(c.snippet)}…</blockquote>`;
  $("drawer").hidden = false;
  $("drawer-close").focus();
}

function openDoc(id) {
  const c = lastAnswer && lastAnswer.citations.findIndex((x) => x.paper_id === id);
  if (c >= 0) openSource(c);
}

/* ---------- forgetting ---------- */
function forgetLocally() {
  sessionStorage.removeItem(KEY);
  sid = null;
  lastAnswer = null;
  if (map) { map.dispose(); map = null; }
}

async function forget() {
  if (sid) await api(`/api/docs/${sid}`, { method: "DELETE" }).catch(() => {});
  forgetLocally();
  $("result").innerHTML = "";
  show("drop");
}

/* ---------- wiring ---------- */
const drop = $("drop");
["dragenter", "dragover"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.add("over"); }));
["dragleave", "drop"].forEach((t) => drop.addEventListener(t, () => drop.classList.remove("over")));
drop.addEventListener("drop", (e) => { e.preventDefault(); upload(e.dataTransfer.files); });
$("file-input").addEventListener("change", (e) => { upload(e.target.files); e.target.value = ""; });
$("more-input").addEventListener("change", (e) => { upload(e.target.files); e.target.value = ""; });
$("forget").addEventListener("click", forget);
$("ask-form").addEventListener("submit", (e) => { e.preventDefault(); ask($("q").value); });
$("q").addEventListener("keydown", (e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); ask($("q").value); } });
$("result").addEventListener("click", (e) => {
  const src = e.target.closest("[data-src]");
  if (src) openSource(Number(src.dataset.src));
});
$("result").addEventListener("pointerover", (e) => {
  const src = e.target.closest("[data-src]");
  if (src && map && lastAnswer) map.focus(lastAnswer.citations[Number(src.dataset.src)]?.paper_id);
});
document.addEventListener("click", (e) => { if (e.target.id === "drawer" || e.target.id === "drawer-close") $("drawer").hidden = true; });
document.addEventListener("keydown", (e) => { if (e.key === "Escape") $("drawer").hidden = true; });

if (sid) poll(); else show("drop");
