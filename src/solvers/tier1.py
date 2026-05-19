"""Tier 1 — single-document factual.

Strategy (v2):
  1. Identify target paper from question via title-fuzzy-match against manifest
  2. If a target paper is found, pull its structured facts from SQLite
     (datasets, metrics, architectures, methodology) AND its sections
  3. If no target paper match, fall back to vector retrieval over all sections
  4. Pass all relevant context to a model for grounded answer

This fixes the failure mode where vector retrieval returns sections from
papers that *mention* a topic instead of the paper itself.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

from .base import SolverContext, SolverResult, fetch_paper_meta

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))


TIER1_SYSTEM = """You answer factual questions about a single research paper using the provided context (structured facts + section text).

Rules:
- Use the structured facts (datasets, metrics, architectures, methodology) as the primary source — they are extracted from the paper directly
- Use the section text to fill in narrative details
- Be terse — 1-3 sentences max unless the question asks for a list
- If you genuinely cannot answer from the context, say so explicitly
- Never invent facts; cite the structured facts when applicable"""


def _normalize(s: str) -> str:
    s = (s or "").lower()
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _identify_target_paper(question: str, conn) -> str | None:
    """Try to match the question's subject to a paper in the manifest.

    Returns paper_id of best title match, or None.
    """
    q_norm = _normalize(question)
    q_words = set(q_norm.split())

    rows = conn.execute("SELECT id, title, citation_count FROM papers").fetchall()
    best: tuple[str, float] | None = None
    for pid, title, cc in rows:
        title_norm = _normalize(title or "")
        if not title_norm:
            continue
        title_words = set(title_norm.split())
        if not title_words:
            continue
        # Question must mention enough of the paper's title to be a clear match
        # Use title-word coverage in question (precision) as the signal
        title_in_q = len(title_words & q_words) / max(len(title_words), 1)
        if title_in_q < 0.3:
            continue
        # Also consider if a distinctive single word from the title appears verbatim
        # (e.g., "AffectNet", "TransFER", "FaceWarehouse")
        score = title_in_q
        if best is None or score > best[1]:
            best = (pid, score)
    if best and best[1] >= 0.35:
        return best[0]
    return None


def _gather_structured_facts(conn, paper_id: str) -> str:
    """Build a compact text representation of a paper's extracted facts."""
    parts: list[str] = []

    # Paper meta
    meta = conn.execute(
        "SELECT title, year, citation_count, abstract FROM papers WHERE id = ?",
        (paper_id,),
    ).fetchone()
    if meta:
        parts.append(f"PAPER: {meta[0]} ({meta[1]}, {meta[2]} citations)")
        if meta[3]:
            parts.append(f"ABSTRACT: {meta[3][:1500]}")

    # Datasets
    ds_rows = conn.execute(
        "SELECT dataset_name, role, evidence_text FROM datasets "
        "WHERE paper_id = ? ORDER BY confidence DESC", (paper_id,),
    ).fetchall()
    if ds_rows:
        parts.append("DATASETS:")
        for r in ds_rows[:15]:
            parts.append(f"  - {r[0]} ({r[1]})")

    # Metrics
    m_rows = conn.execute(
        "SELECT dataset, metric_name, value, conditions, evidence_text FROM metrics "
        "WHERE paper_id = ? ORDER BY confidence DESC", (paper_id,),
    ).fetchall()
    if m_rows:
        parts.append("METRICS:")
        for r in m_rows[:25]:
            cond = f" ({r[3]})" if r[3] else ""
            parts.append(f"  - {r[0]} {r[1]}={r[2]}{cond}")

    # Architectures
    a_rows = conn.execute(
        "SELECT family, backbone, params_millions, evidence_text FROM architectures "
        "WHERE paper_id = ? ORDER BY confidence DESC", (paper_id,),
    ).fetchall()
    if a_rows:
        parts.append("ARCHITECTURES:")
        for r in a_rows[:10]:
            params = f", {r[2]}M params" if r[2] is not None else ""
            parts.append(f"  - {r[0]} (backbone: {r[1]}{params})")

    # Methodology
    x_rows = conn.execute(
        "SELECT choice_name, choice_value, evidence_text FROM methodology "
        "WHERE paper_id = ? ORDER BY confidence DESC", (paper_id,),
    ).fetchall()
    if x_rows:
        parts.append("METHODOLOGY:")
        for r in x_rows[:30]:
            parts.append(f"  - {r[0]}: {r[1]}")

    # A few section excerpts for narrative context
    s_rows = conn.execute(
        "SELECT section_name, text FROM sections WHERE paper_id = ? LIMIT 2",
        (paper_id,),
    ).fetchall()
    if s_rows:
        parts.append("SECTION EXCERPTS:")
        for r in s_rows:
            parts.append(f"  [{r[0]}]: {r[1][:600]}")

    return "\n".join(parts)


def solve(question: str, ctx: SolverContext) -> SolverResult:
    """Single-document factual: target-paper-first, fall back to retrieval."""
    conn = ctx.conn()
    target_pid = _identify_target_paper(question, conn)

    if target_pid:
        # Found the target paper via title match — use its structured facts
        context_text = _gather_structured_facts(conn, target_pid)
        meta_row = conn.execute(
            "SELECT title FROM papers WHERE id = ?", (target_pid,)
        ).fetchone()
        title = meta_row[0] if meta_row else target_pid

        user_prompt = (
            f"QUESTION: {question}\n\n"
            f"CONTEXT (extracted facts about the target paper):\n{context_text}\n\n"
            f"Answer the question using this context."
        )

        if ctx.llm_client is not None:
            model = "claude-haiku-4-5" if ctx.budget_tier in ("0", "1", "5") else "claude-sonnet-4-6"
            resp = ctx.llm_client.call(
                model=model, system=TIER1_SYSTEM, user=user_prompt,
                max_tokens=400, temperature=0.0,
            )
            text = resp.text
            cost = resp.cost_usd
            cached = resp.cached
        else:
            text = context_text[:1500]
            cost = 0.0
            cached = False

        conn.close()
        return SolverResult(
            text=text,
            paper_ids=[target_pid],
            evidence=[{"paper_id": target_pid, "via": "title_match", "title": title}],
            confidence=0.95,
            cost_usd=cost,
            cached=cached,
            tier="T1",
        )

    # Fallback: vector retrieval (original strategy)
    from src.embeddings import SectionIndex
    if ctx.faiss_index_dir is None:
        conn.close()
        return SolverResult(
            text="Tier 1 unavailable: no target paper match and FAISS index not built",
            confidence=0.0, tier="T1",
        )

    idx = SectionIndex(ctx.faiss_index_dir, ctx.db_path)
    idx.load()
    hits = idx.search(question, top_k=5)
    if not hits:
        conn.close()
        return SolverResult(text="No relevant sections retrieved", confidence=0.0, tier="T1")

    paper_ids = list(dict.fromkeys(h["paper_id"] for h in hits[:3]))
    paper_meta_rows = fetch_paper_meta(conn, paper_ids)
    paper_meta = {r["id"]: r for r in paper_meta_rows}

    section_texts = []
    for h in hits[:3]:
        meta = paper_meta.get(h["paper_id"], {})
        title = meta.get("title", "(unknown)")
        year = meta.get("year", "?")
        section_texts.append(
            f"[Paper: {title[:70]} ({year}), Section: {h['section_name']}]\n{h['text_preview']}"
        )

    user_prompt = (
        f"QUESTION: {question}\n\n"
        f"SECTIONS:\n" + "\n\n".join(section_texts) + "\n\n"
        f"Answer the question using only these sections."
    )

    if ctx.llm_client is not None:
        model = "claude-haiku-4-5" if ctx.budget_tier in ("0", "1") else "claude-sonnet-4-6"
        resp = ctx.llm_client.call(
            model=model, system=TIER1_SYSTEM, user=user_prompt,
            max_tokens=400, temperature=0.0,
        )
        text = resp.text
        cost = resp.cost_usd
        cached = resp.cached
    else:
        text = f"Top-3 retrieved sections from: {[h['paper_id'] for h in hits[:3]]}"
        cost = 0.0
        cached = False

    conn.close()
    return SolverResult(
        text=text,
        paper_ids=paper_ids,
        evidence=[
            {"paper_id": h["paper_id"], "section": h["section_name"],
             "score": h["score"], "preview": h["text_preview"]}
            for h in hits[:3]
        ],
        confidence=0.6,  # lower confidence since fallback was used
        cost_usd=cost,
        cached=cached,
        tier="T1",
    )
