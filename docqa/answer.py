"""Answer a question from uploaded documents, citing document and page.

Order of work, cheapest first:
  1. A small model decides what kind of question it is. Advice, opinions and
     predictions are declined here; counting across every document is not
     supported yet and says so.
  2. Local search finds the closest passages. If even the best one is a weak
     match, it says the documents don't seem to cover it, without a second call.
  3. A larger model writes a short answer from the numbered passages only,
     citing each claim, or replies NOT_FOUND.
"""

from __future__ import annotations

import json
import re
import time
from typing import Any, Protocol

from docqa.index import Hit, PassageIndex
from src.judge import (
    JUDGE_MODEL as ANSWER_MODEL,  # same models as the paper pipeline: the larger one writes
)
from src.router import ROUTER_MODEL  # and the small one classifies

TOP_K = 8
MATCH_FLOOR = 0.62          # calibrated on real PDFs: related questions scored 0.73-0.81, unrelated 0.47-0.55
FULL_CONFIDENCE_AT = 0.85
SNIPPET_CHARS = 360
NOT_FOUND = "NOT_FOUND"

KIND_NAMES = {
    "answer": "From your documents",
    "limited": "Not enough in your documents",
    "count": "Counting across documents",
    "refusal": "Outside your documents",
}

ROUTER_SYSTEM = """Classify a question someone is asking about a set of documents they uploaded.
Reply with JSON only: {"kind": "...", "sub_category": "...", "reason": "..."}

kind is one of:
- "answerable": it can be answered by finding and reading the relevant passages.
- "count": it needs counting or listing across every document ("how many documents...", "list all...", "which documents mention...").
- "out_of_scope": it asks for advice, a personal opinion, a judgment with no stated measure, or a prediction about the future.

sub_category is "advice", "opinion", "prediction" or null. reason is one short sentence."""

ANSWER_SYSTEM = f"""You answer questions using only the numbered passages from someone's documents.
Cite every claim with its passage number in brackets, like [2].
If the passages do not contain the answer, reply with exactly {NOT_FOUND}.
Keep it short: two to five sentences in plain language."""


class LLM(Protocol):
    def call(self, model: str, system: str, user: str, max_tokens: int = 1024, temperature: float = 0.0) -> Any: ...


def _route(llm: LLM, question: str) -> tuple[dict[str, Any], float]:
    resp = llm.call(ROUTER_MODEL, ROUTER_SYSTEM, f"Question: {question}", max_tokens=200)
    match = re.search(r"\{.*\}", resp.text, re.DOTALL)
    try:
        route = json.loads(match.group(0)) if match else {}
    except json.JSONDecodeError:
        route = {}
    if route.get("kind") not in {"answerable", "count", "out_of_scope"}:
        route = {"kind": "answerable", "reason": "could not classify, so it searched"}
    return route, resp.cost_usd


def _passages(hits: list[Hit]) -> str:
    return "\n\n".join(f"[{n}] ({h.doc.title}, page {h.chunk.page})\n{h.chunk.text}" for n, h in enumerate(hits, start=1))


# [1], [1, 2], [1; 2], [1-3], [Passage 2]: the forms models use when told to cite by number.
_CITE = re.compile(r"\[(?:passages?\s*)?(\d+(?:\s*[,;\u2013-]\s*\d+)*)\]", re.IGNORECASE)


def cited_numbers(text: str) -> list[int]:
    """Passage numbers in order of first mention, with ranges like 1-3 expanded."""
    out: list[int] = []
    for group in _CITE.findall(text):
        for part in re.split(r"\s*[,;]\s*", group):
            bounds = [int(x) for x in re.split(r"\s*[\u2013-]\s*", part)]
            for n in range(bounds[0], bounds[-1] + 1) if bounds[-1] - bounds[0] < 20 else bounds:
                if n not in out:
                    out.append(n)
    return out


def _cited(text: str, hits: list[Hit]) -> list[dict[str, Any]]:
    """One source per (document, page). Every passage number that points at it is kept in "ns"."""
    by_key: dict[tuple[str, int], dict[str, Any]] = {}
    for n in cited_numbers(text):
        if 1 <= n <= len(hits):
            h = hits[n - 1]
            key = (h.doc.id, h.chunk.page)
            if key not in by_key:
                by_key[key] = {"paper_id": h.doc.id, "title": h.doc.title, "name": h.doc.name,
                               "page": h.chunk.page, "snippet": h.chunk.text[:SNIPPET_CHARS], "ns": []}
            by_key[key]["ns"].append(n)
    return list(by_key.values())


def _evidence(hits: list[Hit]) -> list[dict[str, Any]]:
    return [{"document": h.doc.name, "page": h.chunk.page, "match": round(h.score, 3),
             "text": h.chunk.text[:SNIPPET_CHARS]} for h in hits]


def _confidence(best: float) -> float:
    span = (best - MATCH_FLOOR) / (FULL_CONFIDENCE_AT - MATCH_FLOOR)
    return round(min(0.95, max(0.4, 0.4 + 0.55 * span)), 2)


def _result(question: str, kind: str, text: str, route: dict[str, Any], cost: float, **extra: Any) -> dict[str, Any]:
    tier = "count" if route.get("kind") == "count" else kind
    return {
        "question": question, "kind": kind, "answer": text, "tier_name": KIND_NAMES[tier],
        "router": {"reasoning": route.get("reason", ""), "sub_category": route.get("sub_category"), "fallbacks": []},
        "confidence": extra.pop("confidence", 0.0), "citations": extra.pop("citations", []),
        "evidence": extra.pop("evidence", []), "sql": None, "underlying": "", "cost_usd": round(cost, 5),
        "timings": extra.pop("timings", {}),
    }


def answer_question(question: str, index: PassageIndex, llm: LLM, floor: float = MATCH_FLOOR) -> dict[str, Any]:
    timings: dict[str, float] = {}
    clock = time.perf_counter()

    def lap(name: str) -> None:
        nonlocal clock
        now = time.perf_counter()
        timings[name] = round(now - clock, 3)
        clock = now

    route, cost = _route(llm, question)
    lap("route_s")
    if route["kind"] == "out_of_scope":
        what = route.get("sub_category") or "a judgment"
        text = (f"This asks for {what}, which your documents can't settle on their own. "
                "Try asking what they say about it instead.")
        return _result(question, "refusal", text, route, cost, timings=timings)
    if route["kind"] == "count":
        text = ("Counting across every document isn't supported yet. Search finds the most relevant "
                "passages, not every match, so a count could be wrong. Try asking about a specific topic instead.")
        return _result(question, "limited", text, route, cost, timings=timings)

    hits = index.search(question, k=TOP_K)
    lap("search_s")
    if not hits or hits[0].score < floor:
        text = "Your documents don't seem to cover this. The closest passages are under \"See how it got this answer\"."
        return _result(question, "limited", text, route, cost, evidence=_evidence(hits[:3]), timings=timings)

    user = f"Passages:\n\n{_passages(hits)}\n\nQuestion: {question}"
    resp = llm.call(ANSWER_MODEL, ANSWER_SYSTEM, user, max_tokens=500)
    cost += resp.cost_usd
    lap("write_s")
    text = resp.text.strip()
    citations = _cited(text, hits)
    if text == NOT_FOUND or not citations:
        text = "The closest passages don't answer this directly, so it won't guess."
        return _result(question, "limited", text, route, cost, evidence=_evidence(hits[:3]), timings=timings)
    return _result(question, "answer", text, route, cost, citations=citations,
                   confidence=_confidence(hits[0].score), evidence=_evidence(hits), timings=timings)
