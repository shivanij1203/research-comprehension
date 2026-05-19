"""Quick status check — corpus, indexes, cost so far."""

from __future__ import annotations

import csv
import json
import os
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# Load .env file so ANTHROPIC_API_KEY check actually works
try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except ImportError:
    pass

DATA = ROOT / "data"
PDF_DIR = DATA / "pdfs"
DB_PATH = DATA / "facts.db"
CACHE_DIR = ROOT / "cache"


def green(s: str) -> str:
    return f"\033[32m{s}\033[0m"


def red(s: str) -> str:
    return f"\033[31m{s}\033[0m"


def yellow(s: str) -> str:
    return f"\033[33m{s}\033[0m"


def main() -> int:
    print("=" * 60)
    print("FER Research Comprehension — Project Status")
    print("=" * 60)

    # Corpus
    print("\n[CORPUS]")
    pdfs = list(PDF_DIR.glob("*.pdf"))
    print(f"  PDFs on disk: {len(pdfs)}")
    if (DATA / "manifest.csv").exists():
        with (DATA / "manifest.csv").open() as f:
            rows = list(csv.DictReader(f))
        print(f"  Manifest entries: {len(rows)}")
        if rows:
            counts = sorted([int(r["citation_count"]) for r in rows], reverse=True)
            print(f"  Citation range: {counts[0]} -> {counts[-1]}")
            print(f"  Median: {counts[len(counts) // 2]}")
            years = [int(r["year"]) for r in rows if r.get("year")]
            if years:
                print(f"  Year span: {min(years)} -> {max(years)}")

    # Database
    print("\n[FACTS DATABASE]")
    if DB_PATH.exists():
        conn = sqlite3.connect(str(DB_PATH))
        for table in ("papers", "datasets", "metrics", "architectures",
                      "methodology", "sections", "refs", "field_canon"):
            try:
                n = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
                print(f"  {table:20s}: {n}")
            except sqlite3.OperationalError:
                print(f"  {table:20s}: (not created)")
        conn.close()
    else:
        print(f"  {yellow('not yet created')} — run extract_facts.py")

    # Indexes
    print("\n[INDEXES]")
    faiss_path = DATA / "faiss" / "sections.faiss"
    print(f"  FAISS index:    {green('YES') if faiss_path.exists() else yellow('NO')}")
    cg_path = DATA / "citation_graph.gpickle"
    print(f"  Citation graph: {green('YES') if cg_path.exists() else yellow('NO')}")

    # Cost
    print("\n[COST]")
    cost_log = CACHE_DIR / "_cost_log.jsonl"
    if cost_log.exists():
        total = 0.0
        breakdown: dict[str, float] = {}
        n_calls = 0
        with cost_log.open() as f:
            for line in f:
                try:
                    e = json.loads(line)
                    c = float(e.get("cost_usd", 0))
                    total += c
                    label = f"{e['provider']}/{e['model']}"
                    breakdown[label] = breakdown.get(label, 0) + c
                    n_calls += 1
                except (json.JSONDecodeError, KeyError):
                    continue
        print(f"  Total spend:   ${total:.4f}  ({n_calls} fresh API calls logged)")
        for label, c in sorted(breakdown.items(), key=lambda kv: -kv[1]):
            print(f"  {label}: ${c:.4f}")
        cap_remaining = 30.0 - total
        if cap_remaining < 5:
            print(f"  {red(f'CAP REMAINING: ${cap_remaining:.2f}')}")
        elif cap_remaining < 15:
            print(f"  {yellow(f'cap remaining: ${cap_remaining:.2f}')}")
        else:
            print(f"  {green(f'cap remaining: ${cap_remaining:.2f}')}")
    else:
        print(f"  Total spend:   $0.00  (no API calls yet)")

    # API key status
    print("\n[ENVIRONMENT]")
    env_file = ROOT / ".env"
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if env_file.exists():
        print(f"  .env exists:   {green('YES')}")
    else:
        print(f"  .env exists:   {yellow('NO')} — copy .env.example and add ANTHROPIC_API_KEY")
    if api_key:
        masked = api_key[:10] + "..." + api_key[-4:] if len(api_key) > 16 else "<short>"
        print(f"  ANTHROPIC_API_KEY in env: {green('SET')} ({masked})")
    else:
        print(f"  ANTHROPIC_API_KEY in env: {yellow('NOT SET')} — needed for Day 2")

    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
