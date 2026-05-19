"""Ask a single question to the QA pipeline.

Usage:
    python scripts/ask.py "How many papers in the corpus use FER2013?"
    python scripts/ask.py --budget 5 "Which year had the most FER papers?"
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")

from src.qa import QAPipeline  # noqa: E402

DATA = ROOT / "data"


def main() -> int:
    parser = argparse.ArgumentParser(description="Ask one question to the QA pipeline.")
    parser.add_argument("question", help="The question to answer.")
    parser.add_argument(
        "--budget",
        default="default",
        choices=["default", "0", "1", "5", "20"],
        help="Budget tier (default uses standard models).",
    )
    args = parser.parse_args()

    pipeline = QAPipeline(
        db_path=DATA / "facts.db",
        cache_dir=ROOT / "cache",
        faiss_index_dir=DATA / "faiss",
        citation_graph_path=DATA / "citation_graph.gpickle",
        budget_tier=args.budget,
    )

    result = pipeline.answer(args.question)

    print()
    print("=" * 70)
    print(f"QUESTION: {args.question}")
    print("=" * 70)
    print()
    print(f"ROUTED TIER: {result.router.primary}")
    print(f"SOLVER TIER: {result.solver.tier}")
    print(f"SOLVER CONFIDENCE: {result.solver.confidence:.2f}")
    print()
    print("-" * 70)
    print("ANSWER:")
    print("-" * 70)
    print(result.final.text)
    print()
    print("-" * 70)
    print(f"TOTAL COST: ${result.total_cost_usd:.4f}")
    print("-" * 70)

    return 0


if __name__ == "__main__":
    sys.exit(main())
