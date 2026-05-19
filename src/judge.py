"""Automated judge for evaluating system answers against gold answers.

Per-tier rubric returns a numerical score 0-1 plus textual reasoning.
Used to score the 40-question evaluation set.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

from .llm_client import LLMClient


JUDGE_MODEL = "claude-sonnet-4-6"

JUDGE_SYSTEM = """You are evaluating a research-corpus QA system. Compare the system's answer to a gold answer for one question.

Score from 0.0 to 1.0:
  1.0 — fully correct, all key facts match, no hallucination
  0.7 — mostly correct, minor missing detail or different phrasing
  0.5 — partially correct, captures some but not all key facts
  0.3 — wrong direction but some relevant content
  0.0 — completely wrong / hallucinated / off-topic

Tier-specific evaluation guidance:
  T1 (factual): exact entity match required (architecture name, dataset name)
  T2 (aggregation): list overlap matters; partial overlap = partial credit (precision + recall)
  T3 (contradiction): must surface the disagreement, with at least 2 papers + numbers
  T4 (temporal): correct trend direction + reasonable numbers; trend > exact values
  T5 (citation graph): correct paper IDs / paths matter most; titles secondary
  T6 (multi-hop): must execute both hops; partial = wrong on one hop
  T7 (negation): must correctly identify ABSENT items, not present ones
  T8 (computation): numeric within 5% relative error = full credit; ±10% = 0.7

Return ONLY a JSON object:
{
  "score": 0.0-1.0,
  "reasoning": "1-2 sentences: what matches, what doesn't",
  "missing": ["specific facts in gold that the answer didn't include"],
  "hallucinated": ["specific facts in answer not supported by gold"]
}"""


@dataclass
class JudgeResult:
    score: float
    reasoning: str
    missing: list[str]
    hallucinated: list[str]
    cost_usd: float
    cached: bool


def _parse_judge_response(text: str) -> dict | None:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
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


def judge(
    client: LLMClient,
    question: str,
    tier: str,
    gold_answer: str,
    system_answer: str,
) -> JudgeResult:
    """Score one (question, gold, system) triple."""
    user_prompt = (
        f"TIER: {tier}\n"
        f"QUESTION: {question}\n\n"
        f"GOLD ANSWER:\n{gold_answer}\n\n"
        f"SYSTEM ANSWER:\n{system_answer}\n\n"
        f"Score and explain."
    )
    resp = client.call(
        model=JUDGE_MODEL,
        system=JUDGE_SYSTEM,
        user=user_prompt,
        max_tokens=600,
        temperature=0.0,
    )
    parsed = _parse_judge_response(resp.text)
    if not parsed:
        # Failed to parse — give a conservative neutral score
        return JudgeResult(
            score=0.5, reasoning="(judge failed to parse)",
            missing=[], hallucinated=[],
            cost_usd=resp.cost_usd, cached=resp.cached,
        )

    return JudgeResult(
        score=float(parsed.get("score", 0.5)),
        reasoning=str(parsed.get("reasoning", "")),
        missing=list(parsed.get("missing", [])),
        hallucinated=list(parsed.get("hallucinated", [])),
        cost_usd=resp.cost_usd,
        cached=resp.cached,
    )
