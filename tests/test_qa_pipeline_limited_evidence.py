"""Integration tests for the QAPipeline's limited-evidence dispatch.

These tests pin the wiring between the confidence floor and the
limited-evidence composer. They are mock-based: the router is patched
to a deterministic in-scope tier and the tier solver is patched to
return a controllable confidence, so the tests run offline with no API
key and no facts.db query for the question content.

The live empirical checks (no eval question trips the floor; at least
three of five sparse questions do) live in
test_limited_evidence_eval_regression.py and
test_limited_evidence_sparse_questions.py respectively.
"""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import patch

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv

load_dotenv(ROOT / ".env")

from src.composer import FinalAnswer  # noqa: E402
from src.limited_evidence_composer import (  # noqa: E402
    LIMITED_EVIDENCE,
    compose_limited_evidence,
)
from src.qa import CONFIDENCE_FLOOR, QAPipeline, QAResult  # noqa: E402
from src.router import OUT_OF_SCOPE, RouterDecision  # noqa: E402
from src.solvers.base import SolverResult  # noqa: E402

DATA = ROOT / "data"


def _make_pipeline() -> QAPipeline:
    return QAPipeline(
        db_path=DATA / "facts.db",
        cache_dir=ROOT / "cache",
        faiss_index_dir=DATA / "faiss",
        citation_graph_path=DATA / "citation_graph.gpickle",
        budget_tier="5",
        profile_path=DATA / "profiles" / "fer.json",
    )


def _mock_router(primary: str, fallbacks: list[str] | None = None) -> RouterDecision:
    return RouterDecision(
        primary=primary,
        fallbacks=fallbacks if fallbacks is not None else [],
        reasoning="mocked in-scope classification",
        confidence=1.0,
        cost_usd=0.0,
        cached=True,
    )


def _mock_router_out_of_scope(sub_category: str = "judgment") -> RouterDecision:
    return RouterDecision(
        primary=OUT_OF_SCOPE,
        fallbacks=[],
        reasoning="mocked out-of-scope classification",
        confidence=1.0,
        cost_usd=0.0,
        cached=True,
        sub_category=sub_category,
    )


def _solver_returning(
    confidence: float,
    evidence: list[dict] | None = None,
    tier_label: str = "T8",
    cost_usd: float = 0.0,
):
    """Build a fake tier solver that always returns the given confidence.

    A fresh SolverResult is built per call so the pipeline's fallback
    step (which mutates result.tier) does not leak between invocations.
    """

    def _fn(question, context):
        return SolverResult(
            text="raw solver answer text",
            paper_ids=["P01", "P02"],
            evidence=list(evidence) if evidence is not None else [],
            confidence=confidence,
            cost_usd=cost_usd,
            tier=tier_label,
        )

    return _fn


def _patch_solver(tier: str, solver_fn):
    """patch.dict so only the target tier is replaced; clear=False keeps
    the other real solvers in place (they are never reached when the
    mock router has no fallbacks)."""
    return patch.dict("src.qa.SOLVERS", {tier: solver_fn}, clear=False)


# --------------------------------------------------------------------------
# 1. Just below the floor triggers the limited-evidence path
# --------------------------------------------------------------------------


def test_just_below_floor_triggers_limited_evidence():
    """A solver confidence strictly below the floor routes to the
    limited-evidence composer, not the narrative composer. The narrative
    composer must not be called (gating happens before compose)."""
    pipeline = _make_pipeline()
    solver = _solver_returning(0.3, evidence=[{"agg": "median", "value": 22}])

    with patch("src.qa.route", return_value=_mock_router("T8")), _patch_solver(
        "T8", solver
    ), patch(
        "src.qa.compose",
        side_effect=AssertionError("narrative composer invoked below floor"),
    ):
        result = pipeline.answer("What is the median latency in the corpus?")

    assert result.is_limited_evidence is True
    assert result.is_refusal is False
    assert result.final.tier == LIMITED_EVIDENCE
    assert result.final.confidence == 0.3


# --------------------------------------------------------------------------
# 2. Exactly at the floor passes through (strict less-than boundary)
# --------------------------------------------------------------------------


def test_exactly_at_floor_passes_through_to_normal_answer():
    """Confidence == floor is NOT below the floor (strict less-than), so
    the question gets a normal narrative answer. The limited-evidence
    composer must not be called."""
    pipeline = _make_pipeline()
    solver = _solver_returning(CONFIDENCE_FLOOR, tier_label="T8")
    sentinel = FinalAnswer(text="normal narrative answer", tier="T8", confidence=CONFIDENCE_FLOOR)

    with patch("src.qa.route", return_value=_mock_router("T8")), _patch_solver(
        "T8", solver
    ), patch("src.qa.compose", return_value=sentinel) as compose_mock, patch(
        "src.qa.compose_limited_evidence",
        side_effect=AssertionError("limited-evidence composer invoked at floor"),
    ):
        result = pipeline.answer("a question whose solver lands exactly at the floor")

    assert result.is_limited_evidence is False
    assert result.final is sentinel
    compose_mock.assert_called_once()


# --------------------------------------------------------------------------
# 3. Above the floor passes through to a normal answer
# --------------------------------------------------------------------------


def test_above_floor_passes_through_to_normal_answer():
    """A confident solver result gets the normal narrative path; the
    limited-evidence flag stays False."""
    pipeline = _make_pipeline()
    solver = _solver_returning(0.85, tier_label="T1")
    sentinel = FinalAnswer(text="confident narrative answer", tier="T1", confidence=0.85)

    with patch("src.qa.route", return_value=_mock_router("T1")), _patch_solver(
        "T1", solver
    ), patch("src.qa.compose", return_value=sentinel), patch(
        "src.qa.compose_limited_evidence",
        side_effect=AssertionError("limited-evidence composer invoked above floor"),
    ):
        result = pipeline.answer("a question with a confident answer")

    assert result.is_limited_evidence is False
    assert result.final is sentinel
    assert result.final.tier != LIMITED_EVIDENCE


# --------------------------------------------------------------------------
# 4. The out-of-scope dispatch is preserved (limited evidence is in-scope)
# --------------------------------------------------------------------------


def test_preserves_out_of_scope_dispatch():
    """An out-of-scope question still routes to the refusal composer.
    is_refusal stays True and is_limited_evidence stays False: the two
    branches are distinct and the floor branch does not shadow the
    refusal branch."""
    pipeline = _make_pipeline()

    with patch(
        "src.qa.route", return_value=_mock_router_out_of_scope("judgment")
    ), patch(
        "src.qa.compose_limited_evidence",
        side_effect=AssertionError("limited-evidence composer invoked on out-of-scope"),
    ):
        result = pipeline.answer("Should I trust this model in production?")

    assert result.is_refusal is True
    assert result.is_limited_evidence is False
    assert result.final.tier == OUT_OF_SCOPE


# --------------------------------------------------------------------------
# 5. The flag is recorded and the raw solver result is preserved
# --------------------------------------------------------------------------


def test_limited_evidence_records_flag_and_preserves_solver_evidence():
    """On the limited-evidence path the original SolverResult is kept on
    QAResult.solver so callers can inspect the raw evidence, and the
    final answer carries the solver's sub-floor confidence and its
    paper_ids."""
    pipeline = _make_pipeline()
    evidence = [
        {"paper_id": "P01", "confidence": 0.35, "text": "a single thin fact"},
    ]
    solver = _solver_returning(0.2, evidence=evidence, tier_label="T8")

    with patch("src.qa.route", return_value=_mock_router("T8")), _patch_solver(
        "T8", solver
    ), patch(
        "src.qa.compose",
        side_effect=AssertionError("narrative composer invoked below floor"),
    ):
        result = pipeline.answer("What is the smallest reported batch size?")

    assert result.is_limited_evidence is True
    assert result.solver.confidence == 0.2
    assert result.solver.evidence == evidence
    assert result.final.confidence == 0.2
    assert result.final.paper_ids == ["P01", "P02"]


# --------------------------------------------------------------------------
# 6. Backward compatibility of QAResult
# --------------------------------------------------------------------------


def test_qaresult_backward_compatible_without_limited_evidence_field():
    """QAResult adds is_limited_evidence (defaults False). Existing
    constructors that omit it continue to work, and the other optional
    fields keep their defaults."""
    fake_router = _mock_router("T1")
    fake_solver = SolverResult(text="x", confidence=1.0, tier="T1")
    fake_final = FinalAnswer(text="x", tier="T1")

    r = QAResult(
        question="x",
        final=fake_final,
        router=fake_router,
        solver=fake_solver,
        total_cost_usd=0.0,
    )
    assert r.is_limited_evidence is False
    assert r.is_refusal is False
    assert r.sub_category is None


# --------------------------------------------------------------------------
# 7. Text matches the standalone composer and the narrative cost is skipped
# --------------------------------------------------------------------------


def test_limited_evidence_text_matches_composer_and_skips_narrative_cost():
    """The pipeline does not mutate the limited-evidence text, and gating
    before compose means the only costs are the router classification
    and the solver run; no narrative-synthesis LLM cost is incurred."""
    pipeline = _make_pipeline()
    profile = pipeline._get_profile()
    evidence = [{"agg": "median", "n": 3, "value": 22}]
    solver = _solver_returning(0.25, evidence=evidence, tier_label="T8", cost_usd=0.0007)

    router = RouterDecision(
        primary="T8",
        fallbacks=[],
        reasoning="mocked",
        confidence=1.0,
        cost_usd=0.0011,
        cached=False,
    )

    with patch("src.qa.route", return_value=router), _patch_solver(
        "T8", solver
    ), patch(
        "src.qa.compose",
        side_effect=AssertionError("narrative composer invoked below floor"),
    ):
        result = pipeline.answer("What is the median latency in the corpus?")

    standalone = compose_limited_evidence(
        question="What is the median latency in the corpus?",
        confidence=0.25,
        floor=CONFIDENCE_FLOOR,
        facts=evidence,
        tier="T8",
        profile=profile,
    )
    assert result.final.text == standalone.text
    # Only router + solver cost; no narrative LLM call.
    assert result.total_cost_usd == pytest.approx(0.0011 + 0.0007)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
