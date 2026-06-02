"""Tests for the limited-evidence composer.

Template-driven module with no LLM call; every test runs in the
unit-test layer with no API needed.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.domain_profile import Attribute, DomainProfile, EntityType  # noqa: E402
from src.limited_evidence_composer import (  # noqa: E402
    LIMITED_EVIDENCE,
    PER_TIER_SUGGESTIONS,
    LimitedEvidenceResult,
    compose_limited_evidence,
)


def _fer_profile() -> DomainProfile:
    return DomainProfile(
        topic="Facial Expression Recognition",
        description="Recognizing emotion from facial images.",
        entity_types=(
            EntityType(
                name="dataset",
                description="A benchmark.",
                attributes=(Attribute("name", "text", "the dataset name"),),
            ),
        ),
    )


def _sample_facts() -> list[dict]:
    return [
        {
            "paper_id": "P00abc",
            "text": "AffectNet reports accuracy 60.0% on the validation set.",
            "confidence": 0.5,
        },
        {
            "paper_id": "P12def",
            "text": "FER2013 reports F1 0.65 in cross-database evaluation.",
            "confidence": 0.4,
        },
        {
            "paper_id": "P34ghi",
            "text": "RAF-DB reports accuracy 75.0% on a held-out test set.",
            "confidence": 0.3,
        },
    ]


# --------------------------------------------------------------------------
# Dataclass shape
# --------------------------------------------------------------------------


def test_limited_evidence_result_carries_primary_limited_evidence():
    """Self-describing dataclass: primary='limited_evidence' on every
    LimitedEvidenceResult, regardless of how compose_limited_evidence
    is called."""
    r = compose_limited_evidence(
        question="any question",
        confidence=0.3,
        floor=0.4,
        facts=[],
        tier="T8",
        profile=_fer_profile(),
    )
    assert r.primary == LIMITED_EVIDENCE


# --------------------------------------------------------------------------
# Required components present and non-empty
# --------------------------------------------------------------------------


def test_text_includes_all_three_components():
    r = compose_limited_evidence(
        question="What is the median latency in the corpus?",
        confidence=0.2,
        floor=0.4,
        facts=_sample_facts(),
        tier="T8",
        profile=_fer_profile(),
    )
    assert r.statement, "statement must be non-empty"
    assert r.evidence_summary, "evidence_summary must be non-empty"
    assert r.suggestion, "suggestion must be non-empty"
    assert r.text, "assembled text must be non-empty"
    # The acknowledgment line was removed in Option B; the dataclass no
    # longer carries it.
    assert not hasattr(r, "acknowledgment")

    # Assembled text is exactly 3 paragraphs separated by blank lines.
    parts = r.text.split("\n\n")
    # Evidence summary itself may contain newlines (list items), so the
    # part count is 3 only if each component is a single paragraph
    # block. We split on the inter-component blank lines (double-newline)
    # which is how the composer assembles, so this is the contract.
    assert len(parts) == 3


# --------------------------------------------------------------------------
# Statement surfaces confidence and floor values
# --------------------------------------------------------------------------


def test_statement_surfaces_confidence_and_floor_values():
    r = compose_limited_evidence(
        question="any question",
        confidence=0.27,
        floor=0.40,
        facts=_sample_facts(),
        tier="T8",
        profile=_fer_profile(),
    )
    # Both numbers appear in the statement, formatted to two decimals.
    assert "0.27" in r.statement
    assert "0.40" in r.statement
    # The fact count appears too.
    assert "3" in r.statement


def test_statement_surfaces_zero_fact_count_when_no_facts():
    r = compose_limited_evidence(
        question="any question",
        confidence=0.1,
        floor=0.4,
        facts=[],
        tier="T8",
        profile=_fer_profile(),
    )
    assert "0" in r.statement
    assert "0.10" in r.statement


# --------------------------------------------------------------------------
# Evidence summary
# --------------------------------------------------------------------------


def test_evidence_summary_lists_actual_facts_when_present():
    """Given 3 facts, all three paper_ids appear in the summary along
    with their per-fact confidence values."""
    facts = _sample_facts()
    r = compose_limited_evidence(
        question="any question",
        confidence=0.3,
        floor=0.4,
        facts=facts,
        tier="T8",
        profile=_fer_profile(),
    )
    assert "P00abc" in r.evidence_summary
    assert "P12def" in r.evidence_summary
    assert "P34ghi" in r.evidence_summary
    # Per-fact confidences are surfaced.
    assert "0.50" in r.evidence_summary
    assert "0.40" in r.evidence_summary
    assert "0.30" in r.evidence_summary


def test_evidence_summary_handles_zero_facts_with_explicit_line():
    """The zero-facts case renders the explicit 'no facts found' line,
    not an empty section."""
    r = compose_limited_evidence(
        question="any question",
        confidence=0.1,
        floor=0.4,
        facts=[],
        tier="T8",
        profile=_fer_profile(),
    )
    assert "no relevant facts" in r.evidence_summary.lower()


# --------------------------------------------------------------------------
# Suggestion varies by tier with default fallback
# --------------------------------------------------------------------------


def test_suggestion_varies_by_tier():
    """Different tiers produce different suggestions; an unknown tier
    falls back to the generic suggestion."""
    profile = _fer_profile()
    t7 = compose_limited_evidence(
        "q", 0.1, 0.4, [], "T7", profile,
    ).suggestion
    t8 = compose_limited_evidence(
        "q", 0.1, 0.4, [], "T8", profile,
    ).suggestion
    unknown = compose_limited_evidence(
        "q", 0.1, 0.4, [], "T99", profile,
    ).suggestion

    # Different tiers produce different suggestions.
    assert t7 != t8

    # Unknown tier uses the fallback suggestion.
    assert unknown == PER_TIER_SUGGESTIONS["_fallback"]["default"]

    # Tier 7 references the canon (a Tier 7 idiom in the codebase).
    assert "canon" in t7.lower()

    # Tier 8 references attribute coverage.
    assert "attribute" in t8.lower()


def test_suggestion_handles_fallback_tier_labels():
    """The qa.py fallback dispatch produces tier labels like
    'T8 (fallback from T2)'. The suggestion resolver must extract the
    base tier and pick the right suggestion."""
    profile = _fer_profile()
    base = compose_limited_evidence(
        "q", 0.1, 0.4, [], "T8", profile,
    ).suggestion
    with_fallback = compose_limited_evidence(
        "q", 0.1, 0.4, [], "T8 (fallback from T2)", profile,
    ).suggestion
    assert base == with_fallback


# --------------------------------------------------------------------------
# Tone constraints
# --------------------------------------------------------------------------


def test_text_has_no_markdown_or_exclamation():
    facts = _sample_facts()
    r = compose_limited_evidence(
        question="What is the median latency?",
        confidence=0.2,
        floor=0.4,
        facts=facts,
        tier="T8",
        profile=_fer_profile(),
    )
    assert "!" not in r.text
    # No leading markdown headers, bold, italics on any line.
    for line in r.text.splitlines():
        stripped = line.lstrip()
        for marker in ("# ", "## ", "**", "__"):
            assert not stripped.startswith(marker), (
                f"markdown marker '{marker}' on line: {line!r}"
            )


def test_text_does_not_use_apology_language():
    """No 'sorry', 'apologize', 'unfortunately'. The response is
    factual, not apologetic."""
    facts = _sample_facts()
    r = compose_limited_evidence(
        "q", 0.2, 0.4, facts, "T8", _fer_profile(),
    )
    lower = r.text.lower()
    for w in ("sorry", "apologize", "apolog", "unfortunately"):
        assert w not in lower, f"apology word '{w}' in text"


# --------------------------------------------------------------------------
# Per-corpus suggestion override extension point
# --------------------------------------------------------------------------


def test_per_tier_suggestions_table_has_default_for_every_listed_tier():
    """Every tier entry in PER_TIER_SUGGESTIONS has a 'default' key.
    The renderer assumes this; the test pins it so a future PR that
    adds per-corpus overrides cannot accidentally drop the default."""
    for tier_key, table in PER_TIER_SUGGESTIONS.items():
        assert "default" in table, (
            f"PER_TIER_SUGGESTIONS[{tier_key!r}] missing 'default' key"
        )
        assert table["default"], (
            f"PER_TIER_SUGGESTIONS[{tier_key!r}]['default'] is empty"
        )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
