"""Tests for the refusal composer.

The composer is template-driven and makes no LLM calls, so every test
runs deterministically in the unit-test layer with no API needed.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.domain_profile import DomainProfile, EntityType, Attribute  # noqa: E402
from src.refusal_composer import (  # noqa: E402
    CLOSING_OFFER,
    OUT_OF_SCOPE,
    VALID_SUB_CATEGORIES,
    RefusalResult,
    compose_refusal,
)

FIXTURE_PATH = ROOT / "data" / "out_of_scope_questions.json"


# --------------------------------------------------------------------------
# Test helpers
# --------------------------------------------------------------------------


def _fer_profile() -> DomainProfile:
    """A minimal valid DomainProfile with topic 'Facial Expression
    Recognition' so the {topic}-substituting templates have something
    to render against."""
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


def _load_oos_questions() -> list[dict]:
    return json.loads(FIXTURE_PATH.read_text())["out_of_scope"]


# --------------------------------------------------------------------------
# RefusalResult shape
# --------------------------------------------------------------------------


def test_refusal_result_carries_primary_out_of_scope():
    """Self-describing dataclass: the RefusalResult must report
    primary='out_of_scope' on its own, not rely on the QAPipeline
    wrapper for that context."""
    r = compose_refusal(
        "Should we use FER in workplace surveillance?",
        sub_category="ethics",
        reason="ethical question",
        profile=_fer_profile(),
    )
    assert r.primary == OUT_OF_SCOPE


def test_compose_refusal_rejects_unknown_sub_category():
    with pytest.raises(ValueError) as exc:
        compose_refusal(
            "anything",
            sub_category="unknown_category",
            reason="x",
            profile=_fer_profile(),
        )
    assert "unrecognized" in str(exc.value).lower()


# --------------------------------------------------------------------------
# Per-sub-category coverage: required components present and non-empty
# --------------------------------------------------------------------------


@pytest.mark.parametrize("sub_category", sorted(VALID_SUB_CATEGORIES))
def test_refusal_includes_all_four_components(sub_category):
    profile = _fer_profile()
    # Use the first fixture question for each sub-category so the test
    # exercises real out-of-scope phrasings, not hand-picked easy cases.
    questions = [
        q["question"] for q in _load_oos_questions()
        if q["sub_category"] == sub_category
    ]
    assert questions, f"fixture has no questions for {sub_category}"
    r = compose_refusal(
        questions[0], sub_category, "router reason", profile,
    )
    assert r.acknowledgment, "acknowledgment must be non-empty"
    assert r.explanation, "explanation must be non-empty"
    assert r.alternative, "alternative must be non-empty"
    assert r.offer, "offer must be non-empty"
    assert r.text, "assembled text must be non-empty"


# --------------------------------------------------------------------------
# Explanation varies recognizably per sub-category
# --------------------------------------------------------------------------


def test_refusal_explanation_varies_by_sub_category():
    """Each sub-category's explanation must contain a category-specific
    keyword. If two sub-categories produced identical explanations, the
    refusal would feel generic and uninformative."""
    profile = _fer_profile()
    explanations = {}
    for sub in VALID_SUB_CATEGORIES:
        r = compose_refusal(
            "any question", sub, "any reason", profile,
        )
        explanations[sub] = r.explanation.lower()

    # Each sub-category's explanation contains the expected category
    # keyword. These keywords are how a reader would recognize "this
    # refusal is about X" at a glance.
    assert "engineering" in explanations["recommendation"]
    assert "judgment" in explanations["judgment"]
    assert "predict" in explanations["prediction"]
    assert "ethic" in explanations["ethics"]
    assert "corpus" in explanations["off_corpus"]

    # No two explanations are identical.
    seen = set()
    for sub, text in explanations.items():
        assert text not in seen, f"explanation for {sub} duplicates another"
        seen.add(text)


# --------------------------------------------------------------------------
# Acknowledgment surfaces the question topic when extractable
# --------------------------------------------------------------------------


def test_refusal_acknowledgment_echoes_question_topic():
    """When the question contains a recognizable noun-phrase topic, the
    acknowledgment surfaces it rather than falling back to the
    generic sub-category label."""
    r = compose_refusal(
        "How would you build a real-time FER system for mobile deployment?",
        sub_category="recommendation",
        reason="r",
        profile=_fer_profile(),
    )
    # Should contain a fragment of the question's topic.
    ack_lower = r.acknowledgment.lower()
    assert "real-time fer system" in ack_lower or "real time fer" in ack_lower, (
        f"acknowledgment did not surface question topic: {r.acknowledgment}"
    )


def test_refusal_falls_back_when_topic_extraction_fails():
    """For unusual phrasings the heuristic patterns do not match,
    the acknowledgment falls back to a stable sub-category label."""
    # Phrasing that does not start with any of the recognized patterns.
    r = compose_refusal(
        "the FER field needs better datasets honestly",
        sub_category="judgment",
        reason="r",
        profile=_fer_profile(),
    )
    # Fallback acknowledgment uses the sub-category label.
    assert "value judgment" in r.acknowledgment.lower(), (
        f"fallback acknowledgment not used: {r.acknowledgment}"
    )


# --------------------------------------------------------------------------
# Offer is consistent across invocations
# --------------------------------------------------------------------------


def test_refusal_offer_is_consistent_across_invocations():
    """The offer sentence is the same on every refusal regardless of
    sub-category or question. The closing's job is reliability, not
    novelty."""
    profile = _fer_profile()
    offers = set()
    for sub in VALID_SUB_CATEGORIES:
        r = compose_refusal("any question", sub, "any reason", profile)
        offers.add(r.offer)
    assert offers == {CLOSING_OFFER}, (
        f"offer varied across sub-categories: {offers}"
    )


def test_refusal_offer_does_not_depend_on_question_text():
    """Same sub-category, different questions: offer is identical."""
    profile = _fer_profile()
    r1 = compose_refusal(
        "How would you build a FER system?",
        "recommendation", "r", profile,
    )
    r2 = compose_refusal(
        "Suggest an approach for handling occlusion.",
        "recommendation", "r", profile,
    )
    assert r1.offer == r2.offer == CLOSING_OFFER


# --------------------------------------------------------------------------
# Tone constraints: no markdown, no exclamation, no apology
# --------------------------------------------------------------------------


def test_refusal_text_is_assembled_without_markdown_or_exclamation():
    profile = _fer_profile()
    for q in _load_oos_questions():
        r = compose_refusal(
            q["question"], q["sub_category"], "router reason", profile,
        )
        text = r.text
        assert "!" not in text, (
            f"exclamation in refusal text: {text[:80]!r}"
        )
        # No markdown headers, bold, italics, bullets.
        for marker in ("# ", "## ", "**", "__", "* ", "- "):
            # Allow markers inside example questions (single quotes) but
            # not as line-leading markdown.
            for line in text.splitlines():
                stripped = line.lstrip()
                assert not stripped.startswith(marker), (
                    f"markdown marker '{marker}' on line: {line!r}"
                )


def test_refusal_text_does_not_use_apology_language():
    """Tone constraint: no 'sorry', 'apologize', 'unfortunately', etc.
    The refusal is redirective, not apologetic."""
    profile = _fer_profile()
    apology_words = ("sorry", "apologize", "apolog", "unfortunately")
    for q in _load_oos_questions():
        r = compose_refusal(
            q["question"], q["sub_category"], "router reason", profile,
        )
        lower = r.text.lower()
        for w in apology_words:
            assert w not in lower, (
                f"apology word '{w}' in refusal text for question "
                f"{q['question'][:60]}"
            )


def test_refusal_text_has_no_unrendered_placeholders():
    """No literal {topic} or {year} should appear in the rendered
    output; every template substitution must resolve."""
    profile = _fer_profile()
    for q in _load_oos_questions():
        r = compose_refusal(
            q["question"], q["sub_category"], "router reason", profile,
        )
        text = r.text
        assert "{topic}" not in text
        assert "{year}" not in text
        assert "{sub_category" not in text


# --------------------------------------------------------------------------
# off_corpus uses the active profile.topic
# --------------------------------------------------------------------------


def test_refusal_for_off_corpus_mentions_the_actual_corpus_topic():
    profile = _fer_profile()
    r = compose_refusal(
        "What does the EEG-based emotion recognition literature say?",
        sub_category="off_corpus",
        reason="off corpus",
        profile=profile,
    )
    # The explanation references the profile's topic literal.
    assert "Facial Expression Recognition" in r.explanation, (
        f"off_corpus explanation did not surface profile.topic: "
        f"{r.explanation}"
    )


def test_refusal_for_recommendation_mentions_the_actual_corpus_topic():
    """recommendation template also references {topic}; verify."""
    profile = _fer_profile()
    r = compose_refusal(
        "How would you design a FER pipeline?",
        sub_category="recommendation",
        reason="r",
        profile=profile,
    )
    assert "Facial Expression Recognition" in r.explanation


# --------------------------------------------------------------------------
# Assembled text structure
# --------------------------------------------------------------------------


def test_refusal_text_assembled_as_four_paragraphs_separated_by_blank_lines():
    profile = _fer_profile()
    r = compose_refusal(
        "Should we trust FER?", "ethics", "r", profile,
    )
    # Single blank line between components -> double newline separator.
    parts = r.text.split("\n\n")
    assert len(parts) == 4, (
        f"refusal text should have 4 parts separated by blank lines, "
        f"got {len(parts)} parts"
    )
    assert parts[0] == r.acknowledgment
    assert parts[1] == r.explanation
    assert parts[2] == r.alternative
    assert parts[3] == r.offer


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
