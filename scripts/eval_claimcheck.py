"""Run the claim checker on Citation-Integrity and score it against the human labels.

    venv/bin/python -m scripts.eval_claimcheck --split dev --model claude-sonnet-4-6 --k 20
    venv/bin/python -m scripts.eval_claimcheck --split dev --model qwen3:8b --k 10 --limit 30
    venv/bin/python -m scripts.eval_claimcheck --split dev --model claude-haiku-4-5 --full   # whole article

Each run writes one line per claim to data/claimcheck_runs/<name>.jsonl and skips
claims already done, so an interrupted run picks up where it stopped. Model calls
go through the project's cache, so rerunning a finished config is free.
Tune on dev; report test once.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys

for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(name, "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from pathlib import Path

from claimcheck.benchmark import load
from claimcheck.judge import judge
from claimcheck.metrics import summarize
from claimcheck.retrieve import ArticleIndex

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "data" / "claimcheck_runs"
SAMPLE_SEED = 7  # a fixed sample, so small runs are comparable with each other


def make_llm():
    from dotenv import load_dotenv

    from src.cache import APICache
    from src.llm_client import LLMClient

    load_dotenv(ROOT / ".env")
    return LLMClient(APICache(ROOT / "cache"))


def run_name(args: argparse.Namespace) -> str:
    where = "full" if args.full else f"{args.method}{args.k}"
    rule = "" if args.quote_rule else "-noquote"
    sample = f"-n{args.limit}" if args.limit else ""
    return f"{args.split}-{args.model.replace(':', '_').replace('/', '_')}-{where}{rule}{sample}"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="dev", choices=["train", "dev", "test"])
    p.add_argument("--model", default="claude-sonnet-4-6")
    p.add_argument("--method", default="hybrid", choices=["bm25", "embed", "hybrid"])
    p.add_argument("--k", type=int, default=20)
    p.add_argument("--full", action="store_true", help="send the whole article instead of searched sentences")
    p.add_argument("--no-quote-rule", dest="quote_rule", action="store_false")
    p.add_argument("--limit", type=int, default=0, help="score a fixed random sample of this many claims")
    args = p.parse_args()

    items = load(args.split)
    if args.limit:
        items = sorted(random.Random(SAMPLE_SEED).sample(items, args.limit), key=lambda i: i.id)
    RUNS.mkdir(parents=True, exist_ok=True)
    out = RUNS / f"{run_name(args)}.jsonl"
    done = {r["id"]: r for r in map(json.loads, out.open())} if out.exists() else {}

    embed = None
    if not args.full and args.method != "bm25":
        from scripts.eval_claim_retrieval import cached_embedder
        embed = cached_embedder()
    llm, indexes, spent = make_llm(), {}, 0.0
    with out.open("a") as f:
        for n, item in enumerate(items, start=1):
            if item.id in done:
                continue
            picked = None
            if not args.full:
                if item.article.id not in indexes:
                    indexes[item.article.id] = ArticleIndex(item.article, embed)
                picked = indexes[item.article.id].top(item.claim, args.k, args.method)
            j = judge(item.claim, item.article, picked, llm, args.model, require_quote=args.quote_rule)
            spent += j.cost_usd
            row = {"id": item.id, "gold": item.label, "fine": item.fine_label, "multi": item.multi,
                   "pred": j.label, "verdict": j.verdict, "problem": j.problem, "quote_found": j.quote_found,
                   "evidence_shown": bool(picked is None or item.gold.intersection(picked)), "reason": j.reason}
            f.write(json.dumps(row) + "\n")
            f.flush()
            done[item.id] = row
            print(f"  {n}/{len(items)} gold={item.label:12} pred={j.label:12} spent=${spent:.3f}", file=sys.stderr)

    rows = [done[i.id] for i in items if i.id in done]
    report = {"run": run_name(args), "summary": summarize([r["gold"] for r in rows], [r["pred"] for r in rows]),
              "new_spend_usd": round(spent, 4)}
    (RUNS / f"{run_name(args)}.summary.json").write_text(json.dumps(report, indent=2))
    s = report["summary"]
    print(f"\n{report['run']}  n={s['n']}  answered={s['answered_share']:.0%}")
    print(f"strict:        micro {s['strict']['micro_f1']:.2f}  macro {s['strict']['macro_f1']:.2f}  "
          + "  ".join(f"{k} {v['f1']:.2f}" for k, v in s['strict']['per_label'].items()))
    print(f"when answered: micro {s['when_answered']['micro_f1']:.2f}  macro {s['when_answered']['macro_f1']:.2f}  "
          + "  ".join(f"{k} {v['f1']:.2f}" for k, v in s['when_answered']['per_label'].items()))


if __name__ == "__main__":
    main()
