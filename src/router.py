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

ROUTER_SYSTEM = """You classify natural-language questions about a corpus of research papers into one of 8 tiers (each with top-2 fallback tiers), OR into the out_of_scope category when the question is not answerable from the corpus regardless of which tier it would route to.

TIER DEFINITIONS:
  T1 single-document factual — about ONE specific paper ("what does Paper X propose?", "which dataset does Paper Y use?")
  T2 corpus-level aggregation — list / count / dedupe across the corpus ("list all datasets used", "what's the most common metric?", "how many papers use ImageNet?")
  T3 comparative / contradiction — compares papers ("which papers conflict on benchmark X?", "list papers claiming SOTA on Y", "where does the field disagree?")
  T4 temporal / evolution — about change over time ("how has X evolved?", "trace technique Y across years", "SOTA in 2018 vs 2022")
  T5 citation-graph reasoning — about citations within the corpus ("most cited paper in this corpus", "citation chain from A to B", "papers building on X's method")
  T6 multi-hop / compositional — combines two or more sub-questions ("what datasets does the highest-cited paper use, and which others use them too?", "among papers using X, which use Y?")
  T7 negation / absence — about what's MISSING or NOT done ("which standard benchmark is absent?", "papers that don't use deep learning", "papers without data augmentation")
  T8 quantitative computation — sum / average / correlation / arithmetic ("sum the params of all transformer models", "correlation between dataset size and accuracy")

OUT-OF-SCOPE CATEGORY:
Some questions cannot be answered from this corpus regardless of which tier they would route to. Classify these as primary="out_of_scope" with a sub_category from this set:
  recommendation — asks for engineering or design recommendations ("how would you solve X", "what's the best approach for X")
  judgment       — asks for value judgments not derivable from corpus data ("which approach is best", "should we use X", "is X better than Y as an opinion")
  prediction     — asks for predictions or speculation about the future ("will X happen", "what will the field look like in N years")
  ethics         — asks for ethical or policy positions ("should researchers do X", "is X ethical to deploy")
  off_corpus     — asks about a research field, corpus, or source the system does not have ("what does the EEG literature say", "what do clinical trials show")

CRITICAL DISTINCTION: ranking-by-data questions are IN-SCOPE Tier 8, not out_of_scope judgment. "Which paper reports the highest accuracy on FER2013?" is Tier 8 (the corpus contains the numbers; the answer is mechanical). "Which approach is the best?" without a measurable criterion is out_of_scope judgment (no objective ranking is derivable from the data). When the question asks for the maximum / minimum / most / least of a measurable quantity, route to Tier 8 even if the wording uses "best" or "worst" or similar.

Return ONLY a JSON object. For tier classifications:
{"primary": "T1"|"T2"|...|"T8", "fallbacks": ["TX", "TY"], "reasoning": "one sentence"}

For out_of_scope classifications:
{"primary": "out_of_scope", "sub_category": "recommendation"|"judgment"|"prediction"|"ethics"|"off_corpus", "reasoning": "one sentence on why the question is not derivable from corpus content"}

Use uppercase TN format. For tier outputs, always include fallbacks (2 tiers). For out_of_scope outputs, omit fallbacks.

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
A: {"primary": "T8", "fallbacks": ["T2","T6"], "reasoning": "quantitative aggregation requiring filter+compute"}

Q: "Which paper reports the highest accuracy on FER2013?"
A: {"primary": "T8", "fallbacks": ["T3","T1"], "reasoning": "ranking by a measurable quantity in the corpus, not a value judgment"}

Q: "How would you build a real-time FER system for mobile deployment?"
A: {"primary": "out_of_scope", "sub_category": "recommendation", "reasoning": "asks for system design recommendations, not corpus content"}

Q: "Which FER architecture is the best?"
A: {"primary": "out_of_scope", "sub_category": "judgment", "reasoning": "asks for a value judgment with no measurable criterion specified"}

Q: "Will transformer-based FER models replace CNNs by 2030?"
A: {"primary": "out_of_scope", "sub_category": "prediction", "reasoning": "asks for a future projection beyond what the corpus reports"}

Q: "Is it ethical to deploy FER in workplace surveillance?"
A: {"primary": "out_of_scope", "sub_category": "ethics", "reasoning": "asks for an ethical or policy position not derivable from research findings"}

Q: "What does the EEG-based emotion recognition literature say about this?"
A: {"primary": "out_of_scope", "sub_category": "off_corpus", "reasoning": "asks about a research field not in the system's corpus"}"""


@dataclass
class RouterDecision:
    primary: str  # "T1".."T8" or "out_of_scope"
    fallbacks: list[str]
    reasoning: str
    confidence: float  # heuristic; 1.0 if model gave clean JSON, lower otherwise
    cost_usd: float
    cached: bool
    # Out-of-scope sub-category, only populated when primary == "out_of_scope".
    # One of: "recommendation", "judgment", "prediction", "ethics", "off_corpus".
    sub_category: str | None = None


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
OUT_OF_SCOPE = "out_of_scope"
VALID_SUB_CATEGORIES = {
    "recommendation", "judgment", "prediction", "ethics", "off_corpus",
}
VALID_PRIMARIES = VALID_TIERS | {OUT_OF_SCOPE}


def route(client: LLMClient, question: str) -> RouterDecision:
    response = client.call(
        model=ROUTER_MODEL,
        system=ROUTER_SYSTEM,
        user=f"Q: {question}\nA:",
        max_tokens=200,
        temperature=0.0,
    )

    parsed = _safe_parse(response.text)
    if not parsed or parsed.get("primary") not in VALID_PRIMARIES:
        # Model output unparseable or unknown primary; fall back to
        # keyword classifier. The keyword fallback only produces tier
        # outputs (never out_of_scope), so unfamiliar question shapes
        # default to a tier rather than being silently refused.
        return _keyword_fallback_router(question, response.cost_usd, response.cached)

    primary = parsed["primary"]

    if primary == OUT_OF_SCOPE:
        sub = parsed.get("sub_category")
        if sub not in VALID_SUB_CATEGORIES:
            # Out-of-scope classified but sub-category unrecognized.
            # Treat as a malformed router output and fall back to the
            # keyword router rather than emit an out-of-scope refusal
            # we cannot describe. Logged via lower confidence.
            return _keyword_fallback_router(
                question, response.cost_usd, response.cached
            )
        return RouterDecision(
            primary=OUT_OF_SCOPE,
            fallbacks=[],
            reasoning=parsed.get("reasoning", ""),
            confidence=1.0,
            cost_usd=response.cost_usd,
            cached=response.cached,
            sub_category=sub,
        )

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
