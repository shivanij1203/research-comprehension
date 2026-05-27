"""Probe judge nondeterminism by invoking it N times on identical inputs.

Bypasses the cache by calling the model client directly. For each target
question, we use the same (question, gold, system_answer) tuple that the
eval cached and ask the judge to score it N times. If scores vary across
calls, that is empirical evidence that judge non-associativity (temperature
0 GPU non-determinism) is the source of the per-question swings we saw
between baseline and migrated runs.
"""

from __future__ import annotations

import json
import os
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv

load_dotenv(ROOT / ".env")

from src.judge import JUDGE_MODEL, JUDGE_SYSTEM, _parse_judge_response

TARGETS = ["Q29", "Q35", "Q03", "Q12"]
N_TRIALS = 5


def load_eval(path: Path) -> dict[str, dict]:
    items = json.loads(path.read_text())
    return {it["id"]: it for it in items}


def build_user_prompt(item: dict) -> str:
    tier = item.get("tier") or item.get("tier_expected") or ""
    question = item.get("question", "")
    gold = item.get("gold_answer", "")
    system_answer = item.get("system_answer") or item.get("answer") or ""
    return (
        f"TIER: {tier}\n"
        f"QUESTION: {question}\n\n"
        f"GOLD ANSWER:\n{gold}\n\n"
        f"SYSTEM ANSWER:\n{system_answer}\n\n"
        f"Score and explain."
    )


def main() -> int:
    import anthropic

    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        print("ANTHROPIC_API_KEY missing", file=sys.stderr)
        return 1
    client = anthropic.Anthropic(api_key=api_key)

    eval_path = ROOT / "data" / "eval_with_outputs.json"
    eval_data = load_eval(eval_path)

    print(f"Probing {N_TRIALS} fresh judge calls per question, cache bypassed.\n")
    overall_rows = []

    for qid in TARGETS:
        item = eval_data.get(qid)
        if item is None:
            print(f"{qid}: not found, skipping")
            continue
        prompt = build_user_prompt(item)
        scores: list[float] = []
        for trial in range(N_TRIALS):
            resp = client.messages.create(
                model=JUDGE_MODEL,
                max_tokens=600,
                temperature=0.0,
                system=JUDGE_SYSTEM,
                messages=[{"role": "user", "content": prompt}],
            )
            text = resp.content[0].text if resp.content else ""
            parsed = _parse_judge_response(text)
            score = float(parsed.get("score", 0.5)) if parsed else 0.5
            scores.append(score)
            print(f"  {qid} trial {trial+1}: {score:.2f}")
        cached_score = item.get("judge_score")
        stdev = statistics.stdev(scores) if len(scores) > 1 else 0.0
        rng = max(scores) - min(scores)
        print(
            f"{qid}: trials={scores} mean={statistics.mean(scores):.3f} "
            f"stdev={stdev:.3f} range={rng:.2f} cached_baseline={cached_score}\n"
        )
        overall_rows.append((qid, scores, cached_score))

    print("=" * 60)
    print(f"{'qid':<6}{'baseline':>10}{'trials':>40}{'range':>8}")
    for qid, scores, cached in overall_rows:
        trials_str = ",".join(f"{s:.2f}" for s in scores)
        rng = max(scores) - min(scores)
        b = f"{cached:.2f}" if cached is not None else "n/a"
        print(f"{qid:<6}{b:>10}{trials_str:>40}{rng:>8.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
