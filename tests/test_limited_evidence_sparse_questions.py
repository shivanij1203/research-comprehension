"""Sparse-retrieval fixture test for the confidence floor.

The five questions in data/sparse_retrieval_questions.json target
attributes the FER corpus reports thinly or not at all (latency,
GPU-hours, inference time, ablation studies, batch size). The floor
should catch most of them: at least three of five must route to the
limited-evidence path. The threshold is 3-of-5 (not 5-of-5) because
the corpus may genuinely report one or two of these attributes well
enough to clear the floor, and pinning 5-of-5 would make the test
brittle to extraction improvements.

This is a live test: it runs the real router and tier solvers against
the real facts.db, so it needs an ANTHROPIC_API_KEY and the built
corpus. It skips cleanly when either is absent. Per-question
diagnostics are always printed (run with -s to see them) so a failure
shows exactly which questions cleared the floor and at what confidence.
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

from src.qa import QAPipeline  # noqa: E402

DATA = ROOT / "data"
SPARSE_PATH = DATA / "sparse_retrieval_questions.json"

MIN_TRIPPED = 3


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


def _load_sparse() -> list[dict]:
    return json.loads(SPARSE_PATH.read_text())["sparse_questions"]


@pytest.mark.skipif(not _has_api_key(), reason="no ANTHROPIC_API_KEY")
@pytest.mark.skipif(
    not (DATA / "facts.db").exists(), reason="facts.db not present"
)
def test_sparse_questions_trip_the_floor(capsys):
    """At least three of five sparse questions must route to limited
    evidence. Every question's outcome is logged so the result is
    diagnosable regardless of pass or fail."""
    pipeline = _make_pipeline()
    sparse = _load_sparse()
    assert len(sparse) == 5, "expected exactly five sparse fixture questions"

    diagnostics: list[str] = []
    tripped = 0
    for q in sparse:
        result = pipeline.answer(q["question"])
        if result.is_limited_evidence:
            tripped += 1
        outcome = (
            "LIMITED" if result.is_limited_evidence
            else ("REFUSED" if result.is_refusal else "ANSWERED")
        )
        diagnostics.append(
            f"  [{outcome:8s}] expected {q['expected_tier_routing']:>3s} | "
            f"routed {result.solver.tier or result.router.primary!r} | "
            f"conf {result.solver.confidence:.2f} | "
            f"attr={q['sparse_attribute']} | {q['question']}"
        )

    report = (
        f"\nSparse fixture: {tripped}/{len(sparse)} tripped the floor "
        f"(threshold {MIN_TRIPPED}/{len(sparse)}):\n" + "\n".join(diagnostics)
    )
    # Print outside the assert so diagnostics show on pass too (with -s).
    with capsys.disabled():
        print(report)

    assert tripped >= MIN_TRIPPED, (
        f"Only {tripped}/{len(sparse)} sparse questions tripped the floor; "
        f"expected at least {MIN_TRIPPED}." + report
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v", "-s"]))
