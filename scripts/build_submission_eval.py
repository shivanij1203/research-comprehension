"""Combine the eval set with the system's actual outputs into one file
with the structure the assessment asks for: question + gold + system output.

The default budget tier is the recommended one (budget=5 = sweet spot).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"


def main() -> int:
    eval_set = json.loads((DATA / "eval_set.json").read_text())

    # Pick the most recent budget=5 run (the recommended tier)
    runs_dir = DATA / "eval_runs"
    candidates = sorted(runs_dir.glob("budget-5_*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not candidates:
        # Fall back to budget=20 if no budget=5 run exists
        candidates = sorted(runs_dir.glob("budget-20_*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not candidates:
        print("no eval run files found in data/eval_runs/")
        return 1

    run_data = json.loads(candidates[0].read_text())
    by_id = {r["id"]: r for r in run_data["results"]}

    combined = []
    for q in eval_set:
        r = by_id.get(q["id"])
        item = {
            "id": q["id"],
            "tier": q["tier"],
            "question": q["question"],
            "gold_answer": q["gold_answer"],
            "system_answer": r["system_answer"] if r else "(not run)",
            "judge_score": r["judge_score"] if r else None,
            "judge_reasoning": r["judge_reasoning"] if r else None,
            "routed_tier": r["routed_tier"] if r else None,
            "notes_on_gold": q.get("notes", ""),
        }
        combined.append(item)

    out = DATA / "eval_with_outputs.json"
    out.write_text(json.dumps(combined, indent=2))
    print(f"wrote {out}")
    print(f"  source eval run: {candidates[0].name}")
    print(f"  questions: {len(combined)}")
    print(f"  with system answers: {sum(1 for c in combined if c['system_answer'] != '(not run)')}")

    # Also produce a human-readable markdown version
    md_lines = [
        "# Evaluation Set with System Outputs",
        "",
        f"Source eval run: `{candidates[0].name}` (budget tier $5).",
        "Each question has the gold answer (with notes on how it was derived), the system's actual output, and the automated judge's score and reasoning.",
        "",
    ]
    by_tier: dict[str, list[dict]] = {}
    for c in combined:
        by_tier.setdefault(c["tier"], []).append(c)

    for tier in ("T1", "T2", "T3", "T4", "T5", "T6", "T7", "T8"):
        items = by_tier.get(tier, [])
        if not items:
            continue
        md_lines.append(f"## {tier} ({len(items)} questions)")
        md_lines.append("")
        for c in items:
            md_lines.append(f"### {c['id']}: {c['question']}")
            md_lines.append("")
            md_lines.append(f"**Gold answer.** {c['gold_answer']}")
            md_lines.append("")
            md_lines.append(f"_Notes on how the gold was derived._ {c['notes_on_gold']}")
            md_lines.append("")
            md_lines.append("**System answer.**")
            md_lines.append("")
            md_lines.append("```")
            md_lines.append(c["system_answer"][:1500])
            md_lines.append("```")
            md_lines.append("")
            if c.get("judge_score") is not None:
                md_lines.append(f"_Judge score: {c['judge_score']:.2f}. {c.get('judge_reasoning', '')[:200]}_")
                md_lines.append("")

    md_path = DATA / "eval_with_outputs.md"
    md_path.write_text("\n".join(md_lines))
    print(f"  also wrote markdown: {md_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
