"""Scoring for the document Q&A eval (data/docqa_eval_set.json).

Retrieval is scored with no API calls: did the right paper come back, and did
the confidence floor make the right call (answer the answerable, decline the
rest). Answers are scored by a judge model that checks whether each cited
passage supports the answer, which needs API credit.
"""

from __future__ import annotations

import json
import re
import statistics
from pathlib import PurePath
from typing import Any

from docqa.answer import LLM
from src.judge import JUDGE_MODEL

JUDGE_SYSTEM = """You check whether a source passage supports an answer.
Reply with JSON only: {"supported": true} or {"supported": false}.
"supported" means the passage states or directly implies what the answer says it is cited for.
A passage that is on the same topic but doesn't back the claim is not support."""


def score_retrieval(row: dict[str, Any], hits: list[Any], floor: float, seconds: float) -> dict[str, Any]:
    """One question's retrieval result. hits are ranked best first."""
    papers = [PurePath(h.doc.name).stem for h in hits]
    top = hits[0].score if hits else 0.0
    passes = top >= floor
    answerable = row["kind"] == "answerable"
    hit_at_k = answerable and row["gold_paper"] in papers
    return {
        "id": row["id"], "kind": row["kind"], "gold_paper": row.get("gold_paper"),
        "top_paper": papers[0] if papers else None, "top_score": round(top, 3),
        "hit_at_1": bool(answerable and papers[:1] == [row["gold_paper"]]),
        "hit_at_k": bool(hit_at_k), "passes_floor": passes,
        # Answerable: it should attempt an answer AND have the right paper in hand. Unanswerable: it should decline.
        "correct_decision": bool(passes and hit_at_k) if answerable else not passes,
        "seconds": round(seconds, 2),
    }


def _rate(rows: list[dict[str, Any]], key: str) -> float:
    return round(sum(r[key] for r in rows) / len(rows), 3) if rows else 0.0


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    answerable = [r for r in rows if r["kind"] == "answerable"]
    unanswerable = [r for r in rows if r["kind"] == "unanswerable"]
    times = sorted(r["seconds"] for r in rows)
    p95 = times[min(len(times) - 1, round(0.95 * (len(times) - 1)))] if times else 0.0
    return {
        "answerable": len(answerable), "unanswerable": len(unanswerable),
        "recall_at_1": _rate(answerable, "hit_at_1"), "recall_at_k": _rate(answerable, "hit_at_k"),
        "attempted_answerable": _rate(answerable, "passes_floor"),
        "declined_unanswerable": _rate(unanswerable, "correct_decision"),
        "correct_decisions": _rate(rows, "correct_decision"),
        "latency_p50_s": round(statistics.median(times), 2) if times else 0.0, "latency_p95_s": p95,
    }


def judge_citations(question: str, answer: str, citations: list[dict[str, Any]], llm: LLM) -> dict[str, Any]:
    """Ask the judge, one passage at a time, whether it supports the answer."""
    supported, cost = 0, 0.0
    for c in citations:
        user = f"Question: {question}\n\nAnswer: {answer}\n\nPassage:\n{c['snippet']}"
        resp = llm.call(JUDGE_MODEL, JUDGE_SYSTEM, user, max_tokens=50)
        cost += resp.cost_usd
        match = re.search(r"\{.*?\}", resp.text, re.DOTALL)
        try:
            supported += bool(match and json.loads(match.group(0)).get("supported") is True)
        except json.JSONDecodeError:
            pass  # an unreadable verdict counts as unsupported
    return {"checked": len(citations), "supported": supported, "cost_usd": round(cost, 5)}
