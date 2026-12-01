// One chat screen for any documents: add files (or try the example), then ask.
import { esc } from "/static/md.js";
import { wireFeedback } from "/static/feedback.js";
import {
  answerHTML, errorHTML, exampleHTML, filesHTML, noteHTML, passageHTML,
  readingHTML, readyHTML, shortTitle, thinkingHTML, userHTML,
} from "/static/chat-render.js";

const $ = (id) => document.getElementById(id);
const KEY = "docs-session";
const POLL_MS = 700;
const HISTORY_TURNS = 2;
const STAGES = [[2500, "Finding the pages that match…"], [6000, "Writing the answer…"]];
const CITE_MARK = /\s*\[(?:passages?\s*)?\d+(?:\s*[,;–-]\s*\d+)*\]/gi;

const thread = $("thread");
const input = $("q");
const send = $("send");
const welcomeHTML = $("welcome").outerHTML;

const state = {
  mode: null,          // null | "example" | "files"
  sid: sessionStorage.getItem(KEY),
  meta: null,
  history: [],         // earlier turns in this chat, sent so follow-ups make sense
  results: [],         // every answer shown, so a source can be opened later
  busy: false,
  abstracts: new Map(),
};

async function api(path, options = {}) {
  const res = await fetch(path, options);
  const body = res.status === 204 ? {} : await res.json().catch(() => ({}));
  if (!res.ok) throw Object.assign(new Error(typeof body.detail === "string" ? body.detail : "Something went wrong. Try again."), { status: res.status });
  return body;
}

/* ---------- the thread ---------- */
function append(html) {
  thread.querySelector("#welcome")?.remove();
  thread.insertAdjacentHTML("beforeend", html);
  const el = thread.lastElementChild;
  el.scrollIntoView({ behavior: "smooth", block: "end" });
  return el;
}

/** Put html where el is, and return the new element. */
function replace(el, html) {
  const t = document.createElement("template");
  t.innerHTML = html.trim();
  const next = t.content.firstElementChild;
  el.replaceWith(next);
  return next;
}

function resetThread(note) {
  state.history = [];
  thread.innerHTML = state.mode ? "" : welcomeHTML;
  if (note) append(note);
  wireStarts();
}

/* ---------- which documents are in use ---------- */
function setMode(mode) {
  state.mode = mode;
  const files = mode === "files";
  $("forget").hidden = !files;
  $("side-note").hidden = mode === "example";
  $("results-link").hidden = mode !== "example";
  input.placeholder = mode ? "Ask about your documents" : "Add documents, or try the example";
  $("collection-label").textContent = mode === "example" ? "Example: 100 research papers"
    : files ? "Your documents" : "No documents yet";
  updateSend();
}

function setSuggestions(list) {
  $("suggest").innerHTML = list.map((s, i) =>
    `<button type="button" class="chip" data-suggest="${i}">${esc(s.label)}</button>`).join("");
  state.suggestions = list;
}

function fileSuggestions(status) {
  const docs = status.files.filter((f) => f.state === "read").sort((a, b) => b.pages - a.pages);
  const name = (f) => `“${shortTitle(f.title || f.name)}”`;
  const out = [];
  if (docs[0]) out.push(`What is ${name(docs[0])} about?`);
  if (docs[1]) out.push(`What are the main conclusions of ${name(docs[1])}?`);
  if (docs.length >= 2) out.push(`How do ${name(docs[0])} and ${name(docs[1])} differ?`);
  else if (docs[0]) out.push(`What are the key terms I should know in ${name(docs[0])}?`);
  return out.map((q) => ({ label: q, question: q }));
}

async function startExample() {
  try {
    state.meta = state.meta || await api("/api/meta");
  } catch {
    append(errorHTML("The example couldn't be loaded. Check that the server started without errors."));
    return;
  }
  setMode("example");
  $("docs-panel").innerHTML = exampleHTML(state.meta);
  resetThread(noteHTML(`<p>You're asking about <b>${state.meta.corpus.papers} research papers</b> on how computers read facial expressions. You don't need to know the field: ask the way you'd ask a person, or pick a question below.</p>`));
  setSuggestions(state.meta.starters.slice(0, 4));
  input.focus();
}

/* ---------- adding files ---------- */
async function upload(fileList) {
  const files = [...fileList];
  if (!files.length) return;
  if (state.mode !== "files") { setMode("files"); setSuggestions([]); resetThread(); }
  const card = append(readingHTML({ total: files.length, read: 0, skipped: 0 }));
  try {
    if (!state.sid) { state.sid = (await api("/api/docs", { method: "POST" })).id; sessionStorage.setItem(KEY, state.sid); }
    const form = new FormData();
    files.forEach((f) => form.append("files", f, f.name));
    await api(`/api/docs/${state.sid}/files`, { method: "POST", body: form });
    await poll(card);
  } catch (err) {
    if (err.status === 404) forgetLocally();
    const live = thread.querySelector(".msg.reading");  // the progress card, wherever polling left it
    if (live) replace(live, errorHTML(err.message)); else append(errorHTML(err.message));
  }
}

async function poll(card) {
  const status = await api(`/api/docs/${state.sid}`);
  $("docs-panel").innerHTML = filesHTML(status);
  if (status.state === "reading") {
    const next = card ? replace(card, readingHTML(status)) : null;
    await new Promise((r) => setTimeout(r, POLL_MS));
    return poll(next);
  }
  if (status.state === "ready") {
    if (card) replace(card, readyHTML(status));
    setSuggestions(fileSuggestions(status));
    updateSend();
    return;
  }
  throw new Error("None of those files could be read. " + status.files.map((f) => f.error).filter(Boolean).join(" "));
}

function forgetLocally() {
  sessionStorage.removeItem(KEY);
  state.sid = null;
  $("docs-panel").innerHTML = `<p class="side-empty">Nothing added yet. Add files, or try the example.</p>`;
}

async function forget() {
  if (state.sid) await api(`/api/docs/${state.sid}`, { method: "DELETE" }).catch(() => {});
  forgetLocally();
  setMode(null);
  setSuggestions([]);
  resetThread();
}

/* ---------- asking ---------- */
function updateSend() {
  send.disabled = state.busy || !state.mode || input.value.trim().length < 3;
}

function grow() {
  input.style.height = "auto";
  input.style.height = Math.min(input.scrollHeight + 2, 200) + "px";
  updateSend();
}

async function ask(label, question = label, fresh = false) {
  label = label.trim();
  if (label.length < 3 || state.busy) return;
  if (!state.mode) { append(noteHTML(`<p>Add a document first, or try the example collection. Then ask away.</p>`)); return; }
  state.busy = true;
  input.value = "";
  grow();
  setSuggestions([]);
  append(userHTML(label));
  const pending = append(thinkingHTML());
  const timers = STAGES.map(([ms, text]) => setTimeout(() => { pending.querySelector(".stage").textContent = text; }, ms));
  const url = state.mode === "example" ? "/api/ask" : `/api/docs/${state.sid}/ask`;
  try {
    const history = fresh ? [] : state.history.slice(-HISTORY_TURNS);
    const r = await api(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ question, history }) });
    state.results.push(r);
    replace(pending, answerHTML(r)).dataset.result = String(state.results.length - 1);
    if (r.kind === "answer") state.history.push({ question: r.read_as || label, answer: r.answer.replace(CITE_MARK, "") });
  } catch (err) {
    if (err.status === 404 && state.mode === "files") forgetLocally();
    replace(pending, errorHTML(err.message));
  } finally {
    timers.forEach(clearTimeout);
    state.busy = false;
    updateSend();
    thread.lastElementChild.scrollIntoView({ behavior: "smooth", block: "start" });
  }
}

/* ---------- opening a source in place ---------- */
async function openSource(msg, i) {
  const r = state.results[Number(msg.dataset.result)];
  const c = r?.citations[i];
  const box = msg.querySelector(".src-open");
  if (!c || !box) return;
  const chips = msg.querySelectorAll(".chip-src");
  const already = chips[i]?.getAttribute("aria-expanded") === "true";
  chips.forEach((b) => b.setAttribute("aria-expanded", "false"));
  if (already) { box.hidden = true; return; }
  chips[i]?.setAttribute("aria-expanded", "true");
  box.hidden = false;
  box.innerHTML = passageHTML(c, c.snippet ? null : state.abstracts.get(c.paper_id));
  if (!c.snippet && !state.abstracts.has(c.paper_id)) {
    const paper = await api(`/api/paper/${encodeURIComponent(c.paper_id)}`).catch(() => ({ abstract: "" }));
    state.abstracts.set(c.paper_id, paper.abstract || "");
    if (chips[i]?.getAttribute("aria-expanded") === "true") box.innerHTML = passageHTML(c, paper.abstract || "");
  }
}

/* ---------- wiring ---------- */
function wireStarts() {
  $("try-example")?.addEventListener("click", startExample);
}

function setSide(open) {
  document.body.classList.toggle("side-open", open);
  $("scrim").hidden = !open;
  $("menu").setAttribute("aria-expanded", String(open));
}

$("composer").addEventListener("submit", (e) => { e.preventDefault(); ask(input.value); });
input.addEventListener("input", grow);
input.addEventListener("keydown", (e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); ask(input.value); } });
$("file-input").addEventListener("change", (e) => { upload(e.target.files); e.target.value = ""; setSide(false); });
$("new-chat").addEventListener("click", () => {
  resetThread(state.mode ? noteHTML(`<p>New chat. Same documents, fresh start: earlier questions won't be used to read new ones.</p>`) : "");
  setSide(false);
});
$("forget").addEventListener("click", forget);
document.addEventListener("click", (e) => { if (e.target.closest("[data-pick]")) $("file-input").click(); });
$("menu").addEventListener("click", () => setSide(!document.body.classList.contains("side-open")));
$("scrim").addEventListener("click", () => setSide(false));
$("suggest").addEventListener("click", (e) => {
  const chip = e.target.closest("[data-suggest]");
  if (!chip) return;
  const s = state.suggestions[Number(chip.dataset.suggest)];
  ask(s.label, s.question, true);
});
thread.addEventListener("click", (e) => {
  const src = e.target.closest("[data-src]");
  const msg = src?.closest("[data-result]");
  if (msg) openSource(msg, Number(src.dataset.src));
});
wireFeedback(thread);

// Drop files anywhere on the page.
let depth = 0;
const overlay = $("drop-overlay");
window.addEventListener("dragenter", (e) => { if ([...e.dataTransfer.types].includes("Files")) { depth++; overlay.hidden = false; } });
window.addEventListener("dragleave", () => { depth = Math.max(0, depth - 1); if (!depth) overlay.hidden = true; });
window.addEventListener("dragover", (e) => e.preventDefault());
window.addEventListener("drop", (e) => { e.preventDefault(); depth = 0; overlay.hidden = true; upload(e.dataTransfer.files); });
document.addEventListener("keydown", (e) => { if (e.key === "Escape") setSide(false); });

wireStarts();
if (new URLSearchParams(location.search).has("example")) {
  startExample();  // links from the results page ask for the example, even if files were added earlier
} else if (state.sid) {
  setMode("files");
  resetThread();
  poll(append(noteHTML(`<p>Opening the documents you added earlier…</p>`))).catch(() => { forgetLocally(); setMode(null); resetThread(); });
}
