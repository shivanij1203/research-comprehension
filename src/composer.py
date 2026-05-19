"""Answer composer with confidence-aware grounding.

Takes a SolverResult and produces the final user-facing answer with:
  - narrative synthesis of the structured data (model-based)
  - citation list (paper_id, title, year)
  - confidence indicator
  - evidence summary

Citations are ordered by paper.citation_count desc, surfacing the most-cited
work first.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .solvers.base import SolverResult, fetch_paper_meta


@dataclass
class FinalAnswer:
    text: str
    paper_ids: list[str] = field(default_factory=list)
    citations: list[dict] = field(default_factory=list)
    tier: str = ""
    confidence: float = 1.0
    cost_usd: float = 0.0


SYNTHESIS_SYSTEM = """You are a research-corpus question-answering system. The user asked a question, and a structured backend has produced a data response. Your job is to turn that data into a clear, direct answer to the user's question.

Rules:
- Begin with a direct one-sentence answer to the question
- Then provide the supporting data/list/numbers from the backend response, formatted clearly
- Do NOT invent information not in the backend data
- Do NOT add caveats unless the backend data is genuinely insufficient
- Be concise — 3-8 sentences for the narrative, plus any list/table from the data
- If the question asks for a trend or evolution, narrate the trend you see in the data
- If the question asks for a comparison, perform the comparison explicitly"""


def _synthesize_with_llm(
    question: str, raw_solver_text: str, tier: str, llm_client, budget_tier: str = "default"
) -> tuple[str, float, bool]:
    """Turn structured solver output into a narrative answer.

    Returns (synthesized_text, cost_usd, cached).
    """
    # Skip the synthesis pass at the cheapest budget tiers
    if budget_tier in ("0", "1"):
        return raw_solver_text, 0.0, False
    if llm_client is None:
        return raw_solver_text, 0.0, False
    if not raw_solver_text or len(raw_solver_text) < 30:
        return raw_solver_text, 0.0, False

    user_prompt = (
        f"USER QUESTION ({tier}):\n{question}\n\n"
        f"BACKEND RESPONSE:\n{raw_solver_text[:3000]}\n\n"
        f"Synthesize this into a direct, clear answer to the question."
    )

    try:
        resp = llm_client.call(
            model="claude-sonnet-4-6",
            system=SYNTHESIS_SYSTEM,
            user=user_prompt,
            max_tokens=600,
            temperature=0.0,
        )
        return resp.text, resp.cost_usd, resp.cached
    except Exception:  # noqa: BLE001
        return raw_solver_text, 0.0, False


def compose(
    result: SolverResult,
    db_path: Path,
    question: str = "",
    llm_client: Any = None,
    budget_tier: str = "default",
) -> FinalAnswer:
    """Convert a SolverResult to a final user-facing answer with citations."""
    conn = sqlite3.connect(str(db_path))
    try:
        paper_meta = fetch_paper_meta(conn, result.paper_ids)
    finally:
        conn.close()

    # Order citations by citation count desc — highest-cited first.
    paper_meta.sort(key=lambda m: -(m.get("citation_count") or 0))

    citations = [
        {
            "paper_id": m["id"],
            "title": m.get("title") or "",
            "year": m.get("year"),
            "citation_count": m.get("citation_count"),
        }
        for m in paper_meta
    ]

    # narrative synthesis pass — turn structured output into prose answer
    raw_text = result.text.rstrip()
    synth_text, synth_cost, synth_cached = _synthesize_with_llm(
        question, raw_text, result.tier, llm_client, budget_tier,
    )

    text = synth_text.rstrip()

    # Append the raw structured data for transparency / audit
    if synth_text != raw_text:
        text = text + "\n\n---\n_Underlying data:_\n" + raw_text[:1500]

    # Append citations
    if citations:
        cite_lines = ["", "**Citations:**"]
        for c in citations[:8]:
            title = (c["title"] or "")[:70]
            cite_lines.append(
                f"  - {c['paper_id']}: {title} ({c.get('year', '?')}, "
                f"{c.get('citation_count', '?')} cites)"
            )
        if len(citations) > 8:
            cite_lines.append(f"  ... and {len(citations) - 8} more")
        text = text + "\n" + "\n".join(cite_lines)

    # Confidence indicator
    if result.confidence >= 0.85:
        conf_label = "high"
    elif result.confidence >= 0.6:
        conf_label = "medium"
    else:
        conf_label = "low"
    text = text + f"\n\n_Confidence: {conf_label} ({result.confidence:.2f}); tier {result.tier}_"

    return FinalAnswer(
        text=text,
        paper_ids=result.paper_ids,
        citations=citations,
        tier=result.tier,
        confidence=result.confidence,
        cost_usd=result.cost_usd + synth_cost,
    )
