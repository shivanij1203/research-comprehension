"""Run the eval set through the QA pipeline and score with the automated judge.

Usage:
    python scripts/run_eval.py [--budget default|0|1|5|20]

Output: data/eval_runs/<budget>_<timestamp>.json with full results per question.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import os
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from dotenv import load_dotenv
load_dotenv(ROOT / ".env")

from src.cache import APICache  # noqa: E402
from src.eval_corrections import (  # noqa: E402
    apply_corrections,
    format_active_corrections,
    load_corrections,
)
from src.judge import judge as run_judge  # noqa: E402
from src.llm_client import LLMClient  # noqa: E402
from src.qa import QAPipeline  # noqa: E402

DATA = ROOT / "data"
CORRECTIONS_PATH = DATA / "eval_set_corrections.json"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--budget", default="default",
                        choices=["default", "0", "1", "5", "20"])
    parser.add_argument("--limit", type=int, default=None,
                        help="run only first N questions (for testing)")
    parser.add_argument("--skip-judge", action="store_true",
                        help="skip the automated judge scoring step")
    args = parser.parse_args()

    eval_set = json.loads((DATA / "eval_set.json").read_text())

    # Apply the corrections overlay (template Section 6d). Empty if no
    # corrections file exists. Hard-fails if any entry's audit_doc
    # field is missing or points to a non-existent file; that guarantee
    # is the protection against silent gold rewrites.
    corrections = load_corrections(CORRECTIONS_PATH, repo_root=ROOT)
    print(format_active_corrections(corrections))
    if corrections:
        eval_set = apply_corrections(eval_set, corrections)

    if args.limit:
        eval_set = eval_set[: args.limit]

    pipeline = QAPipeline(
        db_path=DATA / "facts.db",
        cache_dir=ROOT / "cache",
        faiss_index_dir=DATA / "faiss",
        citation_graph_path=DATA / "citation_graph.gpickle",
        budget_tier=args.budget,
    )

    cache = APICache(ROOT / "cache")
    judge_client = LLMClient(cache)

    results = []
    cost_before = cache.total_cost()
    t_start = time.time()

    print(f"Running {len(eval_set)} questions at budget={args.budget}")
    print("=" * 70)

    for i, q in enumerate(eval_set, 1):
        try:
            qa_result = pipeline.answer(q["question"])
            system_answer = qa_result.final.text
            primary_tier = qa_result.router.primary
            cost = qa_result.total_cost_usd
        except Exception as e:  # noqa: BLE001
            system_answer = f"PIPELINE ERROR: {type(e).__name__}: {e}"
            primary_tier = "?"
            cost = 0.0

        judge_score = None
        judge_reasoning = ""
        judge_cost = 0.0
        if not args.skip_judge:
            try:
                jr = run_judge(
                    judge_client, q["question"], q["tier"],
                    q["gold_answer"], system_answer,
                )
                judge_score = jr.score
                judge_reasoning = jr.reasoning
                judge_cost = jr.cost_usd
            except Exception as e:  # noqa: BLE001
                judge_reasoning = f"JUDGE ERROR: {e}"

        results.append({
            "id": q["id"],
            "tier": q["tier"],
            "question": q["question"],
            "gold_answer": q["gold_answer"],
            "system_answer": system_answer,
            "expected_tier": q["tier"],
            "routed_tier": primary_tier,
            "tier_match": primary_tier == q["tier"],
            "judge_score": judge_score,
            "judge_reasoning": judge_reasoning,
            "qa_cost": cost,
            "judge_cost": judge_cost,
        })

        score_str = f"{judge_score:.2f}" if judge_score is not None else "—"
        print(f"  [{i:>2}/{len(eval_set)}] {q['id']} {q['tier']}→{primary_tier} "
              f"score={score_str} cost=${cost + judge_cost:.4f}")

    cost_after = cache.total_cost()
    total_cost = cost_after - cost_before
    elapsed = time.time() - t_start

    # Summary
    print()
    print("=" * 70)
    print(f"DONE in {elapsed:.1f}s, total fresh cost: ${total_cost:.4f}")
    print()

    by_tier: dict[str, list] = {}
    for r in results:
        if r["judge_score"] is not None:
            by_tier.setdefault(r["tier"], []).append(r["judge_score"])

    print("Average judge score by tier:")
    for t in ("T1", "T2", "T3", "T4", "T5", "T6", "T7", "T8"):
        scores = by_tier.get(t, [])
        if scores:
            avg = sum(scores) / len(scores)
            print(f"  {t}: {avg:.2f}  (n={len(scores)})")

    overall_scores = [r["judge_score"] for r in results if r["judge_score"] is not None]
    if overall_scores:
        print(f"\nOVERALL: {sum(overall_scores)/len(overall_scores):.2f}  (n={len(overall_scores)})")

    n_match = sum(1 for r in results if r["tier_match"])
    print(f"Router tier-match: {n_match}/{len(results)} ({100*n_match/len(results):.0f}%)")

    # Save
    runs_dir = DATA / "eval_runs"
    runs_dir.mkdir(exist_ok=True)
    timestamp = int(time.time())
    out = runs_dir / f"budget-{args.budget}_{timestamp}.json"
    out.write_text(json.dumps({
        "budget": args.budget,
        "timestamp": timestamp,
        "elapsed_seconds": elapsed,
        "total_cost_usd": total_cost,
        "n_questions": len(results),
        "results": results,
    }, indent=2))
    print(f"\nfull results: {out}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
