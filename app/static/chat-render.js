// Markup for chat messages. No state here: chat.js owns the conversation.
import { esc, markdown } from "/static/md.js";
import { feedbackHTML } from "/static/feedback.js";

const TITLE_CHARS = 64;

export const shortTitle = (t) => {
  const s = String(t || "").trim();
  return s.length > TITLE_CHARS ? s.slice(0, TITLE_CHARS).replace(/\s+\S*$/, "") + "…" : s;
};

export function userHTML(text) {
  return `<div class="msg user"><p>${esc(text)}</p></div>`;
}

export function thinkingHTML() {
  return `<div class="msg bot thinking"><span class="dots"><i></i><i></i><i></i></span><span class="stage">Reading your question…</span></div>`;
}

export function noteHTML(html, tone = "") {
  return `<div class="msg bot note ${tone}">${html}</div>`;
}

export function errorHTML(message) {
  return noteHTML(`<p>${esc(message)}</p>`, "bad");
}

// Same citation forms the server accepts: [1], [1, 2], [1; 2], [1-3], [Passage 2].
const CITE = /\[(?:passages?\s*)?(\d+(?:\s*[,;–-]\s*\d+)*)\]/gi;

/** Swap [n] markers for small numbered buttons that match the source list below. */
function citeLinks(html, citations) {
  const byPassage = new Map();
  citations.forEach((c, i) => (c.ns || []).forEach((n) => byPassage.set(n, i)));
  if (!byPassage.size) return html;
  return html.replace(CITE, (_, group) => {
    const numbers = group.split(/\s*[,;]\s*/).flatMap((part) => {
      const [a, b = a] = part.split(/\s*[–-]\s*/).map(Number);
      return b - a < 20 ? Array.from({ length: b - a + 1 }, (_, k) => a + k) : [a, b];
    });
    const sources = [...new Set(numbers.map((n) => byPassage.get(n)).filter((i) => i !== undefined))];
    return sources.map((i) => `<button class="cite" type="button" data-src="${i}" aria-label="Source ${i + 1}">${i + 1}</button>`).join("");
  });
}

function sourceChip(c, i) {
  const where = c.page ? `page ${c.page}` : c.year ? String(c.year) : "";
  return `<li><button type="button" class="chip-src" data-src="${i}" aria-expanded="false">
    <span class="n">${i + 1}</span><span class="t">${esc(shortTitle(c.title || c.name))}</span>${where ? `<span class="w">${esc(where)}</span>` : ""}</button></li>`;
}

const LEADS = {
  limited: "Not found in your documents",
  refusal: "This needs a judgment, not a lookup",
};

function workHTML(r) {
  const rows = [];
  if (r.read_as) rows.push(["Understood as", esc(r.read_as)]);
  rows.push(["Kind of question", esc(r.tier_name || "")]);
  if (r.router?.reasoning) rows.push(["Why", esc(r.router.reasoning)]);
  if (r.kind === "answer" && r.confidence) rows.push(["How closely the best passage matched", `${Math.round(r.confidence * 100)}%`]);
  rows.push(["Cost", r.spent_usd > 0 ? `$${r.spent_usd.toFixed(4)}` : "Free (asked before)"]);
  const evidence = (r.evidence || []).slice(0, 3).map((e) =>
    `<blockquote class="quote"><b>${esc(e.document)}, page ${e.page}</b><br>${esc(e.text)}…</blockquote>`).join("");
  return `<details class="work"><summary>How this answer was made</summary>
    <dl>${rows.map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join("")}</dl>
    ${evidence ? `<p class="work-h">Closest passages it found</p>${evidence}` : ""}</details>`;
}

/** One answer: the text, numbered sources you can open in place, and how it was made. */
export function answerHTML(r) {
  const citations = r.citations || [];
  const lead = LEADS[r.kind] ? `<p class="lead-line ${r.kind}">${LEADS[r.kind]}</p>` : "";
  const read = r.read_as ? `<p class="read-as">Understood as: “${esc(r.read_as)}”</p>` : "";
  const sources = citations.length
    ? `<div class="answer-srcs"><p class="srcs-h">Where this comes from <span>Open one to read the passage</span></p>
        <ol class="src-list">${citations.map(sourceChip).join("")}</ol><div class="src-open" hidden></div></div>`
    : "";
  return `<div class="msg bot">${read}${lead}<div class="answer-text">${citeLinks(markdown(r.answer), citations)}</div>
    ${sources}<div class="msg-foot">${feedbackHTML(r.event_id)}${workHTML(r)}</div></div>`;
}

/** The passage behind source i, shown under the source list. */
export function passageHTML(c, abstract) {
  const where = [c.name && c.name !== c.title ? c.name : "", c.page ? `page ${c.page}` : c.year || ""].filter(Boolean).join(" · ");
  const text = c.snippet ? `${esc(c.snippet)}…` : abstract != null ? esc(String(abstract).replace(/^[\s\u2013\u2014-]+/, "") || "No summary saved for this paper.") : "Loading…";
  const label = c.snippet ? "The passage the answer used" : "What this paper is about";
  return `<p class="src-where"><b>${esc(c.title || c.name)}</b>${where ? ` · ${esc(where)}` : ""}</p>
    <p class="src-label">${label}</p><blockquote class="quote">${text}</blockquote>`;
}

/** The files panel in the sidebar while documents are being read or are ready. */
export function filesHTML(status) {
  return `<ul class="file-list">${status.files.map((f) => {
    const info = f.state === "read" ? `${f.pages} page${f.pages === 1 ? "" : "s"}` : f.state === "skipped" ? "couldn't read" : "reading…";
    return `<li class="${f.state}" title="${esc(f.state === "skipped" ? f.error : f.name)}"><span>${esc(f.title || f.name)}</span><small>${info}</small></li>`;
  }).join("")}</ul>`;
}

export function exampleHTML(meta) {
  const c = meta.corpus;
  return `<div class="example-card"><b>Example collection</b>
    <p>${c.papers} research papers on how computers read facial expressions, published ${c.years[0]} to ${c.years[1]}.</p></div>`;
}

export function readingHTML(status) {
  const done = status.read + status.skipped;
  const pct = status.total ? Math.round((done / status.total) * 100) : 0;
  return noteHTML(`<p><b>Reading your files</b> · ${done} of ${status.total}</p>
    <div class="bar"><i style="transform:scaleX(${pct / 100})"></i></div>
    <p class="sub">Each file is split into passages so the right page can be found later. Big files take longer.</p>`, "reading");
}

export function readyHTML(status) {
  const skipped = status.files.filter((f) => f.state === "skipped");
  const skip = skipped.length
    ? `<p class="sub">${skipped.length} file${skipped.length === 1 ? "" : "s"} couldn't be read: ${skipped.map((f) => esc(f.error)).join(" ")}</p>` : "";
  return noteHTML(`<p><b>Ready.</b> ${status.read} document${status.read === 1 ? " is" : "s are"} read. Ask anything about ${status.read === 1 ? "it" : "them"} below, or pick a question to start with.</p>${skip}`, "good");
}
