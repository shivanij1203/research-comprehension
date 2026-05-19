"""Run the eval at multiple budget levels and produce the cost-vs-quality curve.

Budget tiers (controlled by --budget on run_eval.py):
  - "0":   local model only (e.g., via Ollama), no paid API
  - "1":   fast model only, no narrative synthesis
  - "5":   fast model for solvers, reasoning model for narrative synthesis
  - "20":  reasoning model for hard-tier solvers + synthesis [default]

Output: data/cost_vs_budget.json and data/cost_vs_budget.png
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"


def run_eval_at_budget(budget: str) -> dict:
    """Invoke run_eval.py at a given budget and return the parsed results."""
    print(f"\n{'='*70}\nRunning eval at budget={budget}\n{'='*70}")
    proc = subprocess.run(
        ["python3", str(ROOT / "scripts" / "run_eval.py"), "--budget", budget],
        capture_output=True, text=True, cwd=str(ROOT),
    )
    if proc.returncode != 0:
        print(f"FAILED: {proc.stderr[-500:]}")
        return None

    # Find the most recent eval_runs file matching this budget
    runs_dir = DATA / "eval_runs"
    matches = sorted(
        runs_dir.glob(f"budget-{budget}_*.json"),
        key=lambda p: p.stat().st_mtime, reverse=True,
    )
    if not matches:
        return None
    return json.loads(matches[0].read_text())


def main() -> int:
    summary = []
    for budget in ["20", "5", "1", "0"]:
        r = run_eval_at_budget(budget)
        if r is None:
            print(f"  budget={budget} FAILED, skipping")
            continue
        scores = [x["judge_score"] for x in r["results"] if x["judge_score"] is not None]
        avg_score = sum(scores) / len(scores) if scores else 0
        summary.append({
            "budget": budget,
            "total_cost_usd": r["total_cost_usd"],
            "avg_score": avg_score,
            "n_questions": r["n_questions"],
            "by_tier": {},
        })
        # Per-tier scores
        by_tier: dict[str, list] = {}
        for x in r["results"]:
            if x["judge_score"] is not None:
                by_tier.setdefault(x["tier"], []).append(x["judge_score"])
        summary[-1]["by_tier"] = {
            t: sum(s) / len(s) for t, s in by_tier.items()
        }

    # Save
    out = DATA / "cost_vs_budget.json"
    out.write_text(json.dumps(summary, indent=2))

    # Plot
    if summary:
        # Use ACTUAL cost not budget label as x-axis for honest curve
        actual_costs = [s["total_cost_usd"] for s in summary]
        scores = [s["avg_score"] for s in summary]
        labels = [s["budget"] for s in summary]

        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(actual_costs, scores, "o-", linewidth=2, markersize=10)
        for x, y, label in zip(actual_costs, scores, labels):
            ax.annotate(f"${label}", (x, y), textcoords="offset points",
                        xytext=(8, 8), fontsize=10)
        ax.set_xlabel("Actual Cost (USD)")
        ax.set_ylabel("Average Judge Score (0-1)")
        ax.set_title("Quality vs Budget — FER Research Comprehension System")
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0, 1)
        plt.tight_layout()
        out_png = DATA / "cost_vs_budget.png"
        plt.savefig(out_png, dpi=120)
        print(f"\nplot saved: {out_png}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
