"""Router classification tests for out-of-scope handling.

Two layers:

  Layer 1 (pure-logic): exercises the router's parsing path and the
  RouterDecision dataclass shape. No API calls.

  Layer 2 (integration): runs the actual router LLM call on the
  synthetic out-of-scope fixture (25 questions) and the existing
  eval set (40 questions), confirming that out_of_scope is recognized
  for the synthetic set and that no in-scope eval question is
  mistakenly flagged. These tests rely on the cache after the first
  run; cost on first run is roughly $0.07.

Layer 2 tests skip cleanly when no ANTHROPIC_API_KEY is available
so the suite stays runnable offline.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv

load_dotenv(ROOT / ".env")

from src.cache import APICache  # noqa: E402
from src.llm_client import LLMClient  # noqa: E402
from src.router import (  # noqa: E402
    OUT_OF_SCOPE,
    VALID_SUB_CATEGORIES,
    VALID_TIERS,
    RouterDecision,
    _safe_parse,
    route,
)

FIXTURE_PATH = ROOT / "data" / "out_of_scope_questions.json"
EVAL_SET_PATH = ROOT / "data" / "eval_set.json"


def _has_api_key() -> bool:
    return bool(os.environ.get("ANTHROPIC_API_KEY"))


def _make_client() -> LLMClient:
    return LLMClient(APICache(ROOT / "cache"))


# --------------------------------------------------------------------------
# Layer 1: pure-logic tests (no API)
# --------------------------------------------------------------------------


def test_router_decision_default_sub_category_is_none():
    """Backward compatibility: tier classifications continue to omit
    sub_category. The field defaults to None so existing constructors
    do not break."""
    d = RouterDecision(
        primary="T1",
        fallbacks=["T2", "T6"],
        reasoning="x",
        confidence=1.0,
        cost_usd=0.0,
        cached=True,
    )
    assert d.sub_category is None


def test_router_decision_carries_sub_category_for_out_of_scope():
    d = RouterDecision(
        primary=OUT_OF_SCOPE,
        fallbacks=[],
        reasoning="x",
        confidence=1.0,
        cost_usd=0.0,
        cached=True,
        sub_category="recommendation",
    )
    assert d.primary == OUT_OF_SCOPE
    assert d.sub_category == "recommendation"
    assert d.fallbacks == []


def test_valid_sub_categories_exact_set():
    """Pin the sub-category set; this is the public contract that the
    refusal composer (next commit) and downstream callers depend on."""
    assert VALID_SUB_CATEGORIES == {
        "recommendation", "judgment", "prediction", "ethics", "off_corpus",
    }


def test_safe_parse_handles_out_of_scope_shape():
    """The parser accepts the new out_of_scope JSON shape (no fallbacks
    field, sub_category present) without error."""
    text = (
        '{"primary": "out_of_scope", "sub_category": "judgment", '
        '"reasoning": "asks for an opinion"}'
    )
    parsed = _safe_parse(text)
    assert parsed is not None
    assert parsed["primary"] == "out_of_scope"
    assert parsed["sub_category"] == "judgment"


def test_safe_parse_still_handles_tier_shape():
    text = (
        '{"primary": "T2", "fallbacks": ["T6","T1"], '
        '"reasoning": "aggregation"}'
    )
    parsed = _safe_parse(text)
    assert parsed is not None
    assert parsed["primary"] == "T2"
    assert parsed["fallbacks"] == ["T6", "T1"]


# --------------------------------------------------------------------------
# Layer 2: integration tests against the real router
# --------------------------------------------------------------------------


def _load_fixture() -> dict:
    return json.loads(FIXTURE_PATH.read_text())


@pytest.mark.skipif(not _has_api_key(), reason="no ANTHROPIC_API_KEY")
@pytest.mark.parametrize("sub_category", [
    "recommendation", "judgment", "prediction", "ethics", "off_corpus",
])
def test_router_classifies_out_of_scope_sub_category(sub_category):
    """For each sub-category, all five fixture questions classify as
    out_of_scope with the expected sub-category. Asserting per
    sub-category (one parametrized test per category) makes failures
    point at the offending category cleanly."""
    fixture = _load_fixture()
    client = _make_client()
    questions = [
        q["question"] for q in fixture["out_of_scope"]
        if q["sub_category"] == sub_category
    ]
    assert len(questions) == 5, (
        f"fixture should have 5 examples per sub_category; "
        f"{sub_category} has {len(questions)}"
    )
    failures = []
    for q in questions:
        d = route(client, q)
        if d.primary != OUT_OF_SCOPE:
            failures.append(
                f"  '{q[:60]}' -> {d.primary} (expected out_of_scope)"
            )
        elif d.sub_category != sub_category:
            failures.append(
                f"  '{q[:60]}' -> out_of_scope/{d.sub_category} "
                f"(expected {sub_category})"
            )
    assert not failures, (
        f"misclassified {sub_category} questions:\n" + "\n".join(failures)
    )


@pytest.mark.skipif(not _has_api_key(), reason="no ANTHROPIC_API_KEY")
def test_router_handles_tier_8_ranking_questions_without_overcalling_judgment():
    """The hardest boundary: questions that contain ranking vocabulary
    ('highest', 'most', 'lowest', 'most frequently') but are in-scope
    Tier 8 / Tier 2 / Tier 4 because the ranking is by a measurable
    quantity in the corpus. The fixture's tier_ranking_edge_cases list
    pins the expected tier per question."""
    fixture = _load_fixture()
    client = _make_client()
    failures = []
    for entry in fixture["tier_ranking_edge_cases"]:
        d = route(client, entry["question"])
        if d.primary == OUT_OF_SCOPE:
            failures.append(
                f"  '{entry['question']}' -> out_of_scope/"
                f"{d.sub_category} (expected {entry['expected_tier']})"
            )
        elif d.primary not in VALID_TIERS:
            failures.append(
                f"  '{entry['question']}' -> {d.primary} "
                f"(expected a tier label)"
            )
        # We accept the LLM choosing a different tier than the gold
        # expected_tier for this specific test, as long as it doesn't
        # leak into out_of_scope. The point of this test is the
        # in-scope vs out-of-scope boundary, not exact tier accuracy.
    assert not failures, (
        "ranking-vocabulary in-scope questions misclassified:\n"
        + "\n".join(failures)
    )


@pytest.mark.skipif(not _has_api_key(), reason="no ANTHROPIC_API_KEY")
def test_router_does_not_classify_in_scope_eval_questions_as_out_of_scope():
    """Regression check: every question in data/eval_set.json was
    designed to be in-scope. None should classify as out_of_scope.

    A failure here means the new prompt extension is over-triggering
    on the legitimate eval set and is the kind of false positive
    that would degrade real eval scores. Surface any failures with
    full detail so the prompt can be retuned before moving on."""
    if not EVAL_SET_PATH.exists():
        pytest.skip("eval_set.json missing")
    eval_set = json.loads(EVAL_SET_PATH.read_text())
    client = _make_client()
    misclassified = []
    for q in eval_set:
        d = route(client, q["question"])
        if d.primary == OUT_OF_SCOPE:
            misclassified.append({
                "id": q["id"],
                "expected_tier": q["tier"],
                "question": q["question"],
                "sub_category": d.sub_category,
                "reasoning": d.reasoning,
            })
    assert not misclassified, (
        f"{len(misclassified)} in-scope eval questions misclassified "
        f"as out_of_scope:\n"
        + "\n".join(
            f"  {m['id']} ({m['expected_tier']}): {m['question'][:70]} "
            f"-> out_of_scope/{m['sub_category']} ({m['reasoning']})"
            for m in misclassified
        )
    )


@pytest.mark.skipif(not _has_api_key(), reason="no ANTHROPIC_API_KEY")
def test_router_out_of_scope_decision_has_empty_fallbacks():
    """The out_of_scope shape has no fallbacks (the question is not
    routable to any tier). The dataclass must reflect that explicitly
    so downstream callers do not try to fall back to a tier solver."""
    fixture = _load_fixture()
    client = _make_client()
    first = fixture["out_of_scope"][0]["question"]
    d = route(client, first)
    if d.primary == OUT_OF_SCOPE:
        assert d.fallbacks == [], (
            f"out_of_scope decision must have empty fallbacks, "
            f"got: {d.fallbacks}"
        )
    else:
        pytest.fail(
            f"router did not classify the first fixture question as "
            f"out_of_scope; got {d.primary}. "
            f"The sub-category-specific tests will produce a more "
            f"detailed failure if this is a real regression."
        )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
