"""Eval-set regression test for the confidence floor.

The 40 gold eval questions each have a written gold answer. Almost all
of them clear the confidence floor and get a narrative answer. Two do
not, and both are documented T6 limitations rather than Piece 4 issues:

  Q28 (gold T6, routed T6): T6's empty-multi-hop fallback returns 0.30.
  Q30 (gold T6, routed T8): the router misclassifies this multi-constraint
       question to T8, where the unrecognized-attribute branch returns
       0.30 (replacing the pre-Commit-2 'Total papers in corpus: N' at
       0.95, a silently-wrong confident answer).

These two are tracked in data/known_limited_evidence_questions.json with
their reasons and the audits that will address them. This test pins the
invariant in BOTH directions:

  - no question OUTSIDE the allowlist may trip (a new trip is a finding),
  - every question INSIDE the allowlist must still trip (a silent T6 fix
    that stops a trip should remove the allowlist entry, not rot it).

This is a live test: it runs the real router and the real tier solvers
against the real facts.db, so it needs an ANTHROPIC_API_KEY and the
built corpus. It skips cleanly when either is absent. Router and solver
calls are cached, so repeat runs are cheap. The OpenMP guard in
conftest.py keeps the 40-question single-process run from faulting.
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
EVAL_SET_PATH = DATA / "eval_set.json"
ALLOWLIST_PATH = DATA / "known_limited_evidence_questions.json"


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


def _load_eval_set() -> list[dict]:
    return json.loads(EVAL_SET_PATH.read_text())


def _load_allowlist() -> dict[str, dict]:
    return json.loads(ALLOWLIST_PATH.read_text())


@pytest.mark.skipif(not _has_api_key(), reason="no ANTHROPIC_API_KEY")
@pytest.mark.skipif(
    not (DATA / "facts.db").exists(), reason="facts.db not present"
)
def test_eval_floor_trips_match_the_allowlist_exactly():
    """Exactly the allowlisted gold questions trip the floor: no more, no
    less. A question outside the allowlist tripping is a new finding; an
    allowlisted question no longer tripping means T6 was improved without
    updating the allowlist. Either direction fails loudly with a full
    per-question breakdown so the regression is diagnosable."""
    pipeline = _make_pipeline()
    eval_set = _load_eval_set()
    assert eval_set, "eval_set.json is empty"
    allowed = set(_load_allowlist().keys())

    tripped: set[str] = set()
    detail: dict[str, str] = {}
    for q in eval_set:
        result = pipeline.answer(q["question"])
        if result.is_limited_evidence:
            tripped.add(q["id"])
            detail[q["id"]] = (
                f"  {q['id']} (gold tier {q['tier']}): routed "
                f"{result.solver.tier!r} confidence "
                f"{result.solver.confidence:.2f} | {q['question']}"
            )

    unexpected = tripped - allowed  # outside the allowlist -> new finding
    recovered = allowed - tripped   # allowlisted but no longer tripping

    messages: list[str] = []
    if unexpected:
        messages.append(
            "Questions tripped the floor that are NOT in the allowlist "
            "(new findings; investigate, do not allowlist blindly):\n"
            + "\n".join(detail[qid] for qid in sorted(unexpected))
        )
    if recovered:
        messages.append(
            "Allowlisted questions no longer trip the floor (a solver may "
            "have improved; remove these from the allowlist):\n"
            + "\n".join(f"  {qid}" for qid in sorted(recovered))
        )

    assert not unexpected and not recovered, "\n\n".join(messages)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v", "-s"]))
