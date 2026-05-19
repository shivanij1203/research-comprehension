"""Route a user question to the right tier solver.

Few-shot prompted classification. Returns a primary tier + 2 fallback tiers.
If the primary solver returns low confidence, the first fallback runs
automatically — see qa.py.

Tiers:
  T1 — single-document factual
  T2 — corpus-level aggregation
  T3 — comparative / contradiction
  T4 — temporal / evolution
  T5 — citation-graph reasoning
  T6 — multi-hop / compositional
  T7 — negation / absence
  T8 — quantitative computation
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

from .llm_client import LLMClient

ROUTER_MODEL = "claude-haiku-4-5"

ROUTER_SYSTEM = """You classify natural-language questions about a corpus of research papers into one of 8 tiers, plus return the top-2 fallback tiers.

TIER DEFINITIONS:
  T1 single-document factual — about ONE specific paper ("what does Paper X propose?", "which dataset does Paper Y use?")
  T2 corpus-level aggregation — list / count / dedupe across the corpus ("list all datasets used", "what's the most common metric?", "how many papers use ImageNet?")
  T3 comparative / contradiction — compares papers ("which papers conflict on benchmark X?", "list papers claiming SOTA on Y", "where does the field disagree?")
  T4 temporal / evolution — about change over time ("how has X evolved?", "trace technique Y across years", "SOTA in 2018 vs 2022")
  T5 citation-graph reasoning — about citations within the corpus ("most cited paper in this corpus", "citation chain from A to B", "papers building on X's method")
  T6 multi-hop / compositional — combines two or more sub-questions ("what datasets does the highest-cited paper use, and which others use them too?", "among papers using X, which use Y?")
  T7 negation / absence — about what's MISSING or NOT done ("which standard benchmark is absent?", "papers that don't use deep learning", "papers without data augmentation")
  T8 quantitative computation — sum / average / correlation / arithmetic ("sum the params of all transformer models", "correlation between dataset size and accuracy")

Return ONLY a JSON object with this exact schema:
{"primary": "T1"|"T2"|...|"T8", "fallbacks": ["TX", "TY"], "reasoning": "one sentence"}

Use uppercase TN format. Always include fallbacks (2 tiers).

EXAMPLES:
Q: "What architecture does the AffectNet paper propose?"
A: {"primary": "T1", "fallbacks": ["T2","T6"], "reasoning": "asks about one specific paper's architecture"}

Q: "List every dataset used across the corpus."
A: {"primary": "T2", "fallbacks": ["T6","T1"], "reasoning": "deduplication across all papers"}

Q: "Which papers report conflicting accuracy on FER2013?"
A: {"primary": "T3", "fallbacks": ["T2","T8"], "reasoning": "comparing reported numbers across papers"}

Q: "How has model parameter count grown from 2015 to 2022?"
A: {"primary": "T4", "fallbacks": ["T8","T2"], "reasoning": "temporal evolution of a quantity"}

Q: "Which paper in the corpus is most cited by other corpus papers?"
A: {"primary": "T5", "fallbacks": ["T2","T1"], "reasoning": "in-corpus citation graph metric"}

Q: "Among papers using AffectNet, which ones report results without face alignment?"
A: {"primary": "T6", "fallbacks": ["T7","T2"], "reasoning": "two-step filter combining T2 and T7"}

Q: "Which standard FER benchmark is conspicuously absent from these papers?"
A: {"primary": "T7", "fallbacks": ["T2","T6"], "reasoning": "asks about absence relative to the field canon"}

Q: "What's the median parameter count across transformer models in the corpus?"
A: {"primary": "T8", "fallbacks": ["T2","T6"], "reasoning": "quantitative aggregation requiring filter+compute"}"""


@dataclass
class RouterDecision:
    primary: str
    fallbacks: list[str]
    reasoning: str
    confidence: float  # heuristic; 1.0 if model gave clean JSON, lower otherwise
    cost_usd: float
    cached: bool


def _strip_fences(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    return text


def _safe_parse(text: str) -> dict | None:
    text = _strip_fences(text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.DOTALL)
        if m:
            try:
                return json.loads(m.group(0))
            except json.JSONDecodeError:
                pass
    return None


VALID_TIERS = {"T1", "T2", "T3", "T4", "T5", "T6", "T7", "T8"}


def route(client: LLMClient, question: str) -> RouterDecision:
    response = client.call(
        model=ROUTER_MODEL,
        system=ROUTER_SYSTEM,
        user=f"Q: {question}\nA:",
        max_tokens=200,
        temperature=0.0,
    )

    parsed = _safe_parse(response.text)
    if not parsed or parsed.get("primary") not in VALID_TIERS:
        # Fallback: keyword-based router
        return _keyword_fallback_router(question, response.cost_usd, response.cached)

    primary = parsed["primary"]
    fallbacks = [t for t in (parsed.get("fallbacks") or []) if t in VALID_TIERS][:2]
    while len(fallbacks) < 2:
        for t in ("T1", "T2", "T6"):
            if t != primary and t not in fallbacks:
                fallbacks.append(t)
                break

    return RouterDecision(
        primary=primary,
        fallbacks=fallbacks,
        reasoning=parsed.get("reasoning", ""),
        confidence=1.0,
        cost_usd=response.cost_usd,
        cached=response.cached,
    )


KEYWORD_RULES = [
    (r"\b(absent|missing|not\s+(?:use|using|using|using)|without|don't|doesn't|conspicuously)", "T7"),
    (r"\b(sum|average|mean|median|correlation|total|how many|count|arithmetic)", "T8"),
    (r"\b(evolution|over time|trend|across years|growth|history|chronolog)", "T4"),
    (r"\b(conflict|contradict|disagree|conflicting|sota|claim)", "T3"),
    (r"\b(citation|cited by|cites|citation chain|builds on|build on)", "T5"),
    (r"\b(among|both|filter|that also|who also|which use)", "T6"),
    (r"\b(list|every|all\s+(?:datasets|metrics|models)|dedup|across)", "T2"),
]


def _keyword_fallback_router(question: str, cost: float, cached: bool) -> RouterDecision:
    """Used when the model-based router fails to return a clean tier."""
    q_lower = question.lower()
    for pattern, tier in KEYWORD_RULES:
        if re.search(pattern, q_lower):
            return RouterDecision(
                primary=tier,
                fallbacks=["T1", "T2"],
                reasoning="keyword fallback",
                confidence=0.5,
                cost_usd=cost,
                cached=cached,
            )
    return RouterDecision(
        primary="T1",
        fallbacks=["T2", "T6"],
        reasoning="default to single-document factual",
        confidence=0.3,
        cost_usd=cost,
        cached=cached,
    )
