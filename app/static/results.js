// What the papers report: findings first, then charts, then every number.
import { esc } from "/static/md.js";

const $ = (id) => document.getElementById(id);
const SHORT_TITLE = 70;
const CHART = { width: 640, height: 260, pad: { top: 16, right: 16, bottom: 30, left: 40 } };
let board = null;
let story = null;
let selected = null;

const shortTitle = (t) => {
  const head = String(t || "").split(/[:?]/)[0];
  return head.length > SHORT_TITLE ? head.slice(0, SHORT_TITLE).replace(/\s+\S*$/, "") + "…" : head;
};
const pct = (v) => `${Number(v).toFixed(1)}%`;
const trusted = (b) => b.results.filter((r) => !r.flags.length && !r.baseline);

/* ---------- headline numbers ---------- */
function renderTiles() {
  const lab = story.settings.lab, wild = story.settings["real-world"];
  const tiles = [
    [pct(lab.median), "typical result on lab photos", `${lab.benchmarks.length} benchmarks of posed faces in controlled light`],
    [pct(wild.median), "typical result on real-world photos", `${wild.benchmarks.length} benchmarks of everyday photos from the web and movies`],
    [String(story.to_check.length), "numbers to double-check", "flagged because the sentence or the other papers don't back them up"],
  ];
  $("tiles").innerHTML = tiles.map(([n, label, sub]) =>
    `<div class="tile"><b>${esc(n)}</b><span>${esc(label)}</span><small>${esc(sub)}</small></div>`).join("");
}

/* ---------- overview: one row per benchmark, dots on a shared 0-100 axis ---------- */
// Every confirmed result is above 40%. Dots show position, not length, so the axis needn't start at zero.
const AXIS_MIN = 40;
const AXIS_TICKS = [40, 55, 70, 85, 100];
const along = (v) => Math.max(0, (v - AXIS_MIN) / (100 - AXIS_MIN) * 100);

function renderStrip() {
  const groups = ["lab", "real-world"].map((key) => [story.settings[key]?.label, story.benchmarks.filter((b) => b.setting === key)]);
  const axis = `<div class="strip-axis" aria-hidden="true">${AXIS_TICKS.map((t) => `<span style="left:${along(t)}%">${t}%</span>`).join("")}</div>`;
  $("strip").innerHTML = groups.map(([label, list]) => `<div class="strip-group"><h3>${esc(label)}</h3>` + list.map((b) => {
    const dots = trusted(b).map((r) => `<i class="sdot" style="left:${along(r.value)}%" data-tip="${esc(shortTitle(r.title))} (${r.year}): ${pct(r.value)}"></i>`).join("");
    return `<button type="button" role="listitem" class="srow${selected === b.name ? " on" : ""}" data-bench="${esc(b.name)}">
      <span class="sname">${esc(b.name)}<small>typical ${pct(b.median)}</small></span>
      <span class="strack"><i class="smed" style="left:${along(b.median)}%"></i>${dots}</span></button>`;
  }).join("") + "</div>").join("") + `<div class="srow axis-row"><span></span>${axis}</div>`;
}

/* ---------- detail: what it is, best results, progress over time ---------- */
function progressChart(b) {
  const pts = b.progress;
  if (pts.length < 2) return `<p class="none">Too few dated results to show a trend.</p>`;
  const { width: W, height: H, pad } = CHART;
  const years = pts.map((p) => p.year), vals = pts.map((p) => p.value);
  const x0 = Math.min(...years), x1 = Math.max(...years);
  const lo = Math.max(0, Math.floor((Math.min(...vals) - 5) / 10) * 10), hi = Math.min(100, Math.ceil((Math.max(...vals) + 2) / 10) * 10);
  const x = (y) => pad.left + (x1 === x0 ? 0.5 : (y - x0) / (x1 - x0)) * (W - pad.left - pad.right);
  const y = (v) => pad.top + (1 - (v - lo) / (hi - lo)) * (H - pad.top - pad.bottom);
  let best = -Infinity;
  const steps = [];
  pts.forEach((p) => { if (p.value > best) { if (steps.length) steps.push([x(p.year), y(best)]); best = p.value; steps.push([x(p.year), y(best)]); } });
  steps.push([x(x1), y(best)]);
  const grid = [lo, (lo + hi) / 2, hi].map((v) => `<line class="grid" x1="${pad.left}" x2="${W - pad.right}" y1="${y(v)}" y2="${y(v)}"/><text class="tick" x="${pad.left - 6}" y="${y(v) + 4}" text-anchor="end">${v}%</text>`).join("");
  const yearTicks = [...new Set(years)].filter((yr, i, a) => a.length <= 8 || i % 2 === 0 || i === a.length - 1)
    .map((yr) => `<text class="tick" x="${x(yr)}" y="${H - 8}" text-anchor="middle">${yr}</text>`).join("");
  const dots = pts.map((p) => `<circle class="${p.record ? "rec" : "pt"}" cx="${x(p.year)}" cy="${y(p.value)}" r="${p.record ? 6 : 5}"
    data-tip="${esc(shortTitle(p.title))} (${p.year}): ${pct(p.value)}${p.record ? ", a new best" : ""}" data-paper="${esc(p.paper_id)}" tabindex="0"/>`).join("");
  return `<svg class="chart" viewBox="0 0 ${W} ${H}" role="img" aria-label="Best result on ${esc(b.name)} by year, rising from ${pct(pts[0].value)} to ${pct(best)}">
    ${grid}${yearTicks}<polyline class="record" points="${steps.map((s) => s.join(",")).join(" ")}"/>${dots}</svg>
    <p class="chart-note"><i class="key line"></i>best result so far <i class="key dot"></i>a paper's result <i class="key dot rec"></i>a paper that set a new best</p>`;
}

function renderDetail() {
  const b = story.benchmarks.find((x) => x.name === selected);
  const mixed = Object.keys(b.class_counts).length > 1
    ? `<p class="banner limited">Papers here don't all sort faces into the same number of emotions (${Object.entries(b.class_counts).map(([n, c]) => `${c} used ${n}`).join(", ")}), and fewer emotions is easier. Compare with care.</p>` : "";
  const top = b.top.map((t, i) => `<li><button type="button" class="topcard" data-paper="${esc(t.paper_id)}">
      <span class="rank">${i + 1}</span><span class="tval">${pct(t.value)}</span>
      <span class="ttitle">${esc(shortTitle(t.title))}<small>${esc(t.year || "")} · read the sentence</small></span></button></li>`).join("");
  $("detail").innerHTML = `<span class="eyebrow">${esc(b.setting_label)}</span>
    <h2>${esc(b.name)}</h2><p class="section-lead">${esc(b.about)} ${b.papers} of the papers report results on it; the typical one gets ${pct(b.median)}.</p>${mixed}
    <div class="detail-grid"><div><h3>Best results</h3><ol class="top">${top}</ol></div>
    <div><h3>How the best result moved over time</h3>${progressChart(b)}</div></div>`;
}

/* ---------- numbers to double-check ---------- */
function renderChecks() {
  $("checks").innerHTML = story.to_check.map((c) => `<article class="check">
    <header><b>${pct(c.value)}</b> on ${esc(c.benchmark)} <small>${esc(shortTitle(c.title))}, ${esc(c.year || "")}</small></header>
    <p>${esc(c.reason)}</p><blockquote class="quote">${esc(c.quote) || "No sentence saved."}</blockquote></article>`).join("");
}

/* ---------- every number, for those who want it ---------- */
function renderTable() {
  $("lb-head").innerHTML = `<th class="paper-col" scope="col">Paper</th>` + board.datasets.map((d) => `<th scope="col" class="num-col">${esc(d.name)}</th>`).join("");
  $("lb-body").innerHTML = board.rows.map((r) => `<tr><th scope="row" class="paper-col"><span>${esc(shortTitle(r.title))}</span><small>${esc(r.year || "")}</small></th>
    ${board.datasets.map((d) => { const c = r.cells[d.name]; return c ? `<td><button type="button" class="cell" data-paper="${esc(r.paper_id)}" data-ds="${esc(d.name)}">${c.value.toFixed(1)}${c.flags.length ? `<i class="mark flag"></i>` : ""}</button></td>` : `<td></td>`; }).join("")}</tr>`).join("");
}

/* ---------- the sentence behind a number ---------- */
function openPaper(paperId, dataset) {
  const row = board.rows.find((r) => r.paper_id === paperId);
  const cell = row.cells[dataset];
  const entries = cell.entries.map((e, i) => `<li class="${i === 0 ? "headline" : ""}">
      <div class="entry-top"><b>${e.value.toFixed(2)}%</b><span>${esc(e.metric)}${e.conditions ? " · " + esc(e.conditions) : ""}</span>
        ${e.verified ? `<em class="ok">in the sentence</em>` : `<em class="no">not in the sentence</em>`}
        ${e.tags.map((t) => `<em>${esc(t)}</em>`).join("")}</div>
      <blockquote class="quote">${esc(e.quote) || "No sentence saved."}</blockquote></li>`).join("");
  $("drawer-body").innerHTML = `<span class="eyebrow">${esc(dataset)} · ${esc(row.year || "")}</span><h2 id="drawer-title">${esc(row.title)}</h2>
    <p class="meta">${cell.n_reported > 1 ? `This paper reports ${cell.n_reported} results on ${esc(dataset)}. The best one is shown on the page; all are below with their sentences.` : `The sentence this number came from:`}</p>
    <ol class="entries">${entries}</ol>`;
  $("drawer").hidden = false;
  $("drawer-close").focus();
}

/* ---------- hover labels for chart marks ---------- */
const tip = $("tip");
function showTip(target) {
  tip.textContent = target.dataset.tip;
  tip.hidden = false;
  const r = target.getBoundingClientRect();
  tip.style.left = `${Math.min(window.innerWidth - tip.offsetWidth - 8, Math.max(8, r.left + r.width / 2 - tip.offsetWidth / 2))}px`;
  tip.style.top = `${r.top + window.scrollY - tip.offsetHeight - 8}px`;
}
document.addEventListener("pointerover", (e) => { const t = e.target.closest("[data-tip]"); if (t) showTip(t); else tip.hidden = true; });
document.addEventListener("focusin", (e) => { const t = e.target.closest("[data-tip]"); if (t) showTip(t); });

document.addEventListener("click", (e) => {
  const bench = e.target.closest("[data-bench]");
  if (bench) { selected = bench.dataset.bench; renderStrip(); renderDetail(); $("detail").scrollIntoView({ behavior: "smooth", block: "start" }); return; }
  const paper = e.target.closest("[data-paper]");
  if (paper) { openPaper(paper.dataset.paper, paper.dataset.ds || selected); return; }
  if (e.target.id === "drawer" || e.target.id === "drawer-close") $("drawer").hidden = true;
});
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape") $("drawer").hidden = true;
  if (e.key === "Enter" && e.target.matches("circle[data-paper]")) openPaper(e.target.dataset.paper, selected);
});

fetch("/api/leaderboard").then((r) => (r.ok ? r.json() : Promise.reject())).then((data) => {
  board = data;
  story = data.story;
  selected = story.benchmarks.find((b) => b.setting === "real-world")?.name || story.benchmarks[0].name;
  const s = data.stats;
  $("method-stats").textContent = `${s.cells} results from ${s.papers} papers; ${s.results_considered - s.results_used} extracted numbers left out as not comparable.`;
  renderTiles(); renderStrip(); renderDetail(); renderChecks(); renderTable();
}).catch(() => {
  $("tiles").innerHTML = `<p class="error">Couldn't load the results. Check that the server started without errors.</p>`;
});
