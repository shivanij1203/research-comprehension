"""End-to-end smoke test: one question per tier, runs the full QA pipeline."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv
load_dotenv(ROOT / ".env")

from src.qa import QAPipeline


SMOKE_QUESTIONS = [
    ("T1", "What architecture does the AffectNet paper propose?"),
    ("T2", "List every dataset used across the corpus."),
    ("T3", "Which papers report conflicting accuracy on FER2013?"),
    ("T4", "How has parameter count grown across the corpus?"),
    ("T5", "Which paper is most cited by other papers in the corpus?"),
    ("T6", "Among papers using AffectNet, which report results without face alignment?"),
    ("T7", "Which standard FER benchmark is conspicuously absent from this corpus?"),
    ("T8", "What is the average parameter count across CNN models in the corpus?"),
]


def main() -> int:
    pipeline = QAPipeline(
        db_path=ROOT / "data" / "facts.db",
        cache_dir=ROOT / "cache",
        faiss_index_dir=ROOT / "data" / "faiss",
        citation_graph_path=ROOT / "data" / "citation_graph.gpickle",
        budget_tier="default",
    )

    total_cost = 0.0
    print("=" * 70)
    print("END-TO-END SMOKE TEST — one question per tier")
    print("=" * 70)
    for expected_tier, q in SMOKE_QUESTIONS:
        print(f"\n----- {expected_tier} -----")
        print(f"Q: {q}")
        try:
            result = pipeline.answer(q)
            total_cost += result.total_cost_usd
            print(f"Routed to: {result.router.primary} (fallbacks: {result.router.fallbacks})")
            print(f"Solver result tier: {result.solver.tier}")
            print(f"Confidence: {result.solver.confidence:.2f}")
            print(f"Cost: ${result.total_cost_usd:.4f}")
            print(f"Answer (first 800 chars):")
            print(result.final.text[:800])
        except Exception as e:  # noqa: BLE001
            print(f"ERROR: {type(e).__name__}: {e}")

    print()
    print("=" * 70)
    print(f"Total smoke test cost: ${total_cost:.4f}")
    print("=" * 70)
    return 0


if __name__ == "__main__":
    sys.exit(main())
