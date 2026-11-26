"""Turn a QAResult into plain JSON for the web UI.

The composer appends an "Underlying data" block and a text citation list to the
answer for terminal readers. The UI shows those as separate, structured panels,
so this module splits them back out instead of rendering one wall of text.
"""

from __future__ import annotations

import re
from typing import Any

# Plain names a reader without a technical background can follow.
TIER_NAMES = {
    "T1": "About one paper",
    "T2": "Counting across papers",
    "T3": "Comparing papers",
    "T4": "Change over time",
    "T5": "Who cites whom",
    "T6": "Questions with several steps",
    "T7": "What's missing",
    "T8": "Numbers and math",
    "out_of_scope": "Outside these papers",
}

_UNDERLYING = "\n\n---\n_Underlying data:_\n"
_CITATIONS = re.compile(r"\n\*\*Citations:\*\*\n.*\Z", re.DOTALL)
_CONFIDENCE_TAIL = re.compile(r"\n*_Confidence:[^\n]*_\s*\Z")

MAX_EVIDENCE = 12
MAX_FIELD_CHARS = 600


def split_answer(text: str) -> tuple[str, str]:
    """Return (answer, underlying_data) with the text citation list removed."""
    body = _CITATIONS.sub("", text).rstrip()
    body = _CONFIDENCE_TAIL.sub("", body).rstrip()
    if _UNDERLYING in body:
        answer, underlying = body.split(_UNDERLYING, 1)
        return answer.strip(), underlying.strip()
    return body.strip(), ""


def _trim(value: Any) -> Any:
    if isinstance(value, str) and len(value) > MAX_FIELD_CHARS:
        return value[:MAX_FIELD_CHARS] + "…"
    if isinstance(value, dict):
        return {k: _trim(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_trim(v) for v in value[:MAX_EVIDENCE]]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


MENTION_PREFIX = 45  # long enough to be specific ("Facial expression recognition" alone is in many titles)


def order_by_mention(citations: list[dict[str, Any]], text: str) -> list[dict[str, Any]]:
    """Sort sources by where the answer first names them; unnamed ones keep their order at the end.

    The composer lists sources by overall citation count, which can disagree with
    the ranking the answer itself gives, so the UI follows the answer instead.
    """
    haystack = text.lower()

    def first_mention(item: tuple[int, dict[str, Any]]) -> tuple[int, int]:
        index, cite = item
        title = (cite.get("title") or "").lower()[:MENTION_PREFIX]
        found = haystack.find(title) if title else -1
        return (found if found >= 0 else len(haystack) + 1, index)

    return [cite for _, cite in sorted(enumerate(citations), key=first_mention)]


def kind_of(result: Any) -> str:
    if getattr(result, "is_refusal", False):
        return "refusal"
    if getattr(result, "is_limited_evidence", False):
        return "limited"
    return "answer"


def to_payload(result: Any, elapsed_ms: int) -> dict[str, Any]:
    answer, underlying = split_answer(result.final.text)
    tier = result.router.primary
    return {
        "question": result.question,
        "kind": kind_of(result),
        "answer": answer,
        "underlying": underlying,
        "tier": tier,
        "tier_name": TIER_NAMES.get(tier, tier),
        "solver_tier": result.solver.tier,
        "router": {
            "reasoning": result.router.reasoning,
            "fallbacks": list(result.router.fallbacks or []),
            "confidence": round(float(result.router.confidence), 2),
            "sub_category": result.router.sub_category,
        },
        "confidence": round(float(result.final.confidence), 2),
        "citations": [
            {
                "paper_id": c.get("paper_id"),
                "title": c.get("title") or "",
                "year": c.get("year"),
                "citation_count": c.get("citation_count"),
            }
            for c in order_by_mention(list(result.final.citations), answer + "\n" + underlying)
        ],
        "sql": result.solver.sql_used,
        "evidence": _trim(list(result.solver.evidence or [])),
        "cost_usd": round(float(result.total_cost_usd), 5),
        "elapsed_ms": elapsed_ms,
    }
