"""Integration tests for the QAPipeline's out-of-scope dispatch path.

The router classifies and the composer renders the refusal; this test
file pins the wiring between them in the QAPipeline and confirms the
in-scope path is unaffected by the new branch.

Heavy tests (those that issue real API calls via the router) skip
cleanly when no ANTHROPIC_API_KEY is available so the suite stays
runnable offline. The classification cache from Piece 3 commit 1 means
the API calls hit cache on repeat runs.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv

load_dotenv(ROOT / ".env")

from src.qa import QAPipeline, QAResult  # noqa: E402
from src.router import OUT_OF_SCOPE, RouterDecision  # noqa: E402

FIXTURE_PATH = ROOT / "data" / "out_of_scope_questions.json"
EVAL_SET_PATH = ROOT / "data" / "eval_set.json"
DATA = ROOT / "data"


def _has_api_key() -> bool:
    return bool(os.environ.get("ANTHROPIC_API_KEY"))


def _make_pipeline() -> QAPipeline:
    return QAPipeline(
        db_path=DATA / "facts.db",
        cache_dir=ROOT / "cache",
        faiss_index_dir=DATA / "faiss",
        citation_graph_path=DATA / "citation_graph.gpickle",
        budget_tier="5",
        profile_path=DATA / "profiles" / "fer.json",
    )


def _load_oos_fixture() -> list[dict]:
    return json.loads(FIXTURE_PATH.read_text())["out_of_scope"]


# --------------------------------------------------------------------------
# Backward compatibility on QAResult
# --------------------------------------------------------------------------


def test_pipeline_backward_compatible_qaresult_fields():
    """QAResult adds sub_category (defaults None) and is_refusal
    (defaults False). Existing constructors that omit these continue
    to work."""
    from src.composer import FinalAnswer
    from src.solvers.base import SolverResult

    fake_router = RouterDecision(
        primary="T1",
        fallbacks=["T2", "T6"],
        reasoning="x",
        confidence=1.0,
        cost_usd=0.0,
        cached=True,
    )
    fake_solver = SolverResult(text="x", confidence=1.0, tier="T1")
    fake_final = FinalAnswer(text="x", tier="T1")

    r = QAResult(
        question="x",
        final=fake_final,
        router=fake_router,
        solver=fake_solver,
        total_cost_usd=0.0,
    )
    assert r.sub_category is None
    assert r.is_refusal is False


# --------------------------------------------------------------------------
# Mock-based dispatch tests (no API needed; the router is patched)
# --------------------------------------------------------------------------


def _mock_router_out_of_scope(sub_category: str) -> RouterDecision:
    return RouterDecision(
        primary=OUT_OF_SCOPE,
        fallbacks=[],
        reasoning="mocked out-of-scope classification",
        confidence=1.0,
        cost_usd=0.0,
        cached=True,
        sub_category=sub_category,
    )


@pytest.mark.parametrize("sub_category", [
    "recommendation", "judgment", "prediction", "ethics", "off_corpus",
])
def test_pipeline_routes_out_of_scope_to_refusal_composer(sub_category):
    """The dispatch contract: when the router returns out_of_scope,
    the pipeline calls compose_refusal and returns a QAResult with
    is_refusal=True. No tier solver should be invoked.

    Patches the router so the test does not depend on the LLM
    classification working correctly (that contract is tested in
    test_router_out_of_scope.py)."""
    pipeline = _make_pipeline()
    questions = [
        q["question"] for q in _load_oos_fixture()
        if q["sub_category"] == sub_category
    ]
    assert questions
    question = questions[0]

    with patch(
        "src.qa.route",
        return_value=_mock_router_out_of_scope(sub_category),
    ) as route_mock, patch.dict(
        "src.qa.SOLVERS",
        {
            "T1": MagicMock(side_effect=AssertionError("tier solver invoked")),
            "T2": MagicMock(side_effect=AssertionError("tier solver invoked")),
            "T3": MagicMock(side_effect=AssertionError("tier solver invoked")),
            "T4": MagicMock(side_effect=AssertionError("tier solver invoked")),
            "T5": MagicMock(side_effect=AssertionError("tier solver invoked")),
            "T6": MagicMock(side_effect=AssertionError("tier solver invoked")),
            "T7": MagicMock(side_effect=AssertionError("tier solver invoked")),
            "T8": MagicMock(side_effect=AssertionError("tier solver invoked")),
        },
        clear=False,
    ), patch(
        "src.qa.compose",
        side_effect=AssertionError("in-scope composer invoked"),
    ):
        result = pipeline.answer(question)

    route_mock.assert_called_once()
    assert result.is_refusal is True
    assert result.sub_category == sub_category
    assert result.router.primary == OUT_OF_SCOPE
    assert result.final.tier == OUT_OF_SCOPE


def test_pipeline_records_out_of_scope_classification_in_result():
    """Callers can detect the refusal path via QAResult.is_refusal
    without parsing the text. router.primary and final.tier both
    surface the out_of_scope label."""
    pipeline = _make_pipeline()
    question = _load_oos_fixture()[0]["question"]
    expected_sub = _load_oos_fixture()[0]["sub_category"]

    with patch(
        "src.qa.route",
        return_value=_mock_router_out_of_scope(expected_sub),
    ):
        result = pipeline.answer(question)

    assert result.is_refusal is True
    assert result.sub_category == expected_sub
    assert result.router.primary == OUT_OF_SCOPE
    assert result.final.tier == OUT_OF_SCOPE


def test_pipeline_refusal_text_matches_standalone_composer_output():
    """The pipeline does not mutate the refusal text the composer
    produces; the user sees the same string compose_refusal()
    would have returned directly."""
    from src.refusal_composer import compose_refusal

    pipeline = _make_pipeline()
    profile = pipeline._get_profile()
    question = _load_oos_fixture()[0]["question"]
    sub = _load_oos_fixture()[0]["sub_category"]

    with patch(
        "src.qa.route",
        return_value=_mock_router_out_of_scope(sub),
    ):
        result = pipeline.answer(question)

    standalone = compose_refusal(
        question=question,
        sub_category=sub,
        reason="mocked out-of-scope classification",
        profile=profile,
    )
    assert result.final.text == standalone.text


def test_pipeline_refusal_result_has_no_paper_ids_or_citations():
    """Refusals produce no paper-level evidence. The final answer's
    paper_ids and citations are empty."""
    pipeline = _make_pipeline()
    question = _load_oos_fixture()[0]["question"]
    sub = _load_oos_fixture()[0]["sub_category"]

    with patch(
        "src.qa.route",
        return_value=_mock_router_out_of_scope(sub),
    ):
        result = pipeline.answer(question)

    assert result.final.paper_ids == []
    assert result.final.citations == []


def test_pipeline_refusal_total_cost_equals_router_cost():
    """The refusal composer does not call any LLM, so the only cost
    on the refusal path is the router classification call."""
    pipeline = _make_pipeline()
    question = _load_oos_fixture()[0]["question"]
    sub = _load_oos_fixture()[0]["sub_category"]

    # Mock router with a non-zero cost so the assertion is meaningful.
    fake_router = RouterDecision(
        primary=OUT_OF_SCOPE,
        fallbacks=[],
        reasoning="x",
        confidence=1.0,
        cost_usd=0.00321,
        cached=False,
        sub_category=sub,
    )
    with patch("src.qa.route", return_value=fake_router):
        result = pipeline.answer(question)

    assert result.total_cost_usd == 0.00321


# --------------------------------------------------------------------------
# In-scope path regression (mocked router so no API call needed)
# --------------------------------------------------------------------------


def _mock_router_tier(tier: str) -> RouterDecision:
    return RouterDecision(
        primary=tier,
        fallbacks=["T2", "T6"] if tier != "T2" else ["T6", "T1"],
        reasoning="mocked tier classification",
        confidence=1.0,
        cost_usd=0.0,
        cached=True,
    )


@pytest.mark.skipif(
    not (DATA / "facts.db").exists(),
    reason="facts.db not present for in-scope dispatch test",
)
def test_pipeline_routes_in_scope_to_tier_solver():
    """Regression: an in-scope question must reach the tier solver,
    not the refusal composer. Mock the router to a deterministic T2
    classification and verify the T2 solver is invoked."""
    pipeline = _make_pipeline()
    t2_question = "How many papers are in the corpus?"

    with patch(
        "src.qa.route",
        return_value=_mock_router_tier("T2"),
    ), patch(
        "src.qa.compose_refusal",
        side_effect=AssertionError("refusal composer invoked on in-scope question"),
    ):
        result = pipeline.answer(t2_question)

    assert result.is_refusal is False
    assert result.sub_category is None
    assert result.router.primary == "T2"
    # The final answer should not be tagged as out_of_scope.
    assert result.final.tier != OUT_OF_SCOPE


# --------------------------------------------------------------------------
# Live end-to-end smoke (skipped without API key; cached on repeat)
# --------------------------------------------------------------------------


@pytest.mark.skipif(not _has_api_key(), reason="no ANTHROPIC_API_KEY")
def test_end_to_end_synthetic_oos_question_produces_refusal():
    """One real end-to-end call: take the first synthetic out-of-scope
    question, route it through the real router (no mocks), and assert
    the resulting QAResult has is_refusal=True and a 4-paragraph
    refusal text. Cached after first run."""
    pipeline = _make_pipeline()
    question = _load_oos_fixture()[0]["question"]
    expected_sub = _load_oos_fixture()[0]["sub_category"]

    result = pipeline.answer(question)

    assert result.is_refusal is True, (
        f"end-to-end out_of_scope refusal failed: router returned "
        f"{result.router.primary}/{result.router.sub_category}, "
        f"is_refusal={result.is_refusal}"
    )
    assert result.sub_category == expected_sub
    paragraphs = result.final.text.split("\n\n")
    assert len(paragraphs) == 4
    # Tone constraints (mirror the standalone composer tests).
    assert "!" not in result.final.text
    assert "sorry" not in result.final.text.lower()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
