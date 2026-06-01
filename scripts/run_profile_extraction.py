"""Run profile-driven extraction across the FER corpus.

For each parsed paper, calls extract_paper_with_profile with the induced
FER DomainProfile and writes the resulting facts into data/facts.db with
source='profile_extractor'. The migrated rows (source='fer_migration')
remain untouched.

Idempotent: re-running on the same papers clears the prior
profile_extractor rows for those papers and re-inserts. Every model
call goes through the cache, so reruns after the first pass cost $0.

Usage:
    python scripts/run_profile_extraction.py --limit 5
    python scripts/run_profile_extraction.py             # all papers
    python scripts/run_profile_extraction.py --paper Pxxxx
"""

from __future__ import annotations

import argparse
import os
import sqlite3
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
load_dotenv(ROOT / ".env")

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from src.cache import APICache  # noqa: E402
from src.domain_profile import load_profile  # noqa: E402
from src.llm_client import LLMClient  # noqa: E402
from src.pdf_parser import parse_pdf  # noqa: E402
from src.profile_extractor import (  # noqa: E402
    PROFILE_EXTRACTOR_SOURCE,
    extract_paper_with_profile,
    insert_facts,
)

DATA = ROOT / "data"
PDF_DIR = DATA / "pdfs"
DB_PATH = DATA / "facts.db"
PROFILE_PATH = DATA / "domain_profile.json"
CACHE_DIR = ROOT / "cache"


def _clear_profile_rows_for_paper(conn: sqlite3.Connection, paper_id: str) -> int:
    """Delete prior profile_extractor rows for one paper. Returns count."""
    cur = conn.execute(
        "DELETE FROM facts WHERE paper_id = ? AND source = ?",
        (paper_id, PROFILE_EXTRACTOR_SOURCE),
    )
    n = cur.rowcount
    conn.commit()
    return n


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None,
                        help="run only the first N papers (smoke testing)")
    parser.add_argument("--paper", type=str, default=None,
                        help="run a single paper by its ID, e.g. Pabc123")
    args = parser.parse_args()

    if not DB_PATH.exists():
        print(f"db not found: {DB_PATH}", file=sys.stderr)
        return 1
    if not PROFILE_PATH.exists():
        print(f"profile not found: {PROFILE_PATH}", file=sys.stderr)
        return 1

    profile = load_profile(PROFILE_PATH)
    print(f"profile: {profile.topic}, {len(profile.entity_types)} entity types")

    cache = APICache(CACHE_DIR)
    client = LLMClient(cache)

    conn = sqlite3.connect(str(DB_PATH))

    # Pick papers to run
    if args.paper:
        pdf_files = [PDF_DIR / f"{args.paper}.pdf"]
    else:
        pdf_files = sorted(PDF_DIR.glob("*.pdf"))
        if args.limit:
            pdf_files = pdf_files[: args.limit]

    print(f"running on {len(pdf_files)} papers")

    t0 = time.time()
    total_cost = 0.0
    total_facts = 0
    total_parse_errors = 0

    for i, pdf_path in enumerate(pdf_files, start=1):
        if not pdf_path.exists():
            print(f"  [{i}/{len(pdf_files)}] {pdf_path.name}: missing, skipping")
            continue

        paper_id = pdf_path.stem
        try:
            paper = parse_pdf(pdf_path, paper_id=paper_id)
        except Exception as e:  # noqa: BLE001
            print(f"  [{i}/{len(pdf_files)}] {pdf_path.name}: parse failed ({e})")
            continue

        result = extract_paper_with_profile(client, paper, profile)
        n_cleared = _clear_profile_rows_for_paper(conn, paper.paper_id)
        n_inserted = insert_facts(conn, paper.paper_id, result.facts)

        total_cost += result.cost_usd
        total_facts += n_inserted
        total_parse_errors += result.parse_errors

        # Per-entity-type breakdown for this paper
        type_counts: dict[str, int] = {}
        for fact in result.facts:
            type_counts[fact.entity_type] = type_counts.get(fact.entity_type, 0) + 1
        types_str = ", ".join(f"{k}={v}" for k, v in sorted(type_counts.items()))
        cache_marker = "(cache)" if result.cached else ""

        print(
            f"  [{i}/{len(pdf_files)}] {paper.paper_id}: "
            f"{n_inserted} facts {cache_marker} cost=${result.cost_usd:.4f} "
            f"parse_errors={result.parse_errors} | {types_str}"
        )

        if result.parse_errors:
            print(f"      WARN: {result.parse_errors} parse errors on this paper")

    elapsed = time.time() - t0
    print("\n" + "=" * 60)
    print(f"DONE in {elapsed:.1f}s")
    print(f"  papers processed: {len(pdf_files)}")
    print(f"  total facts written: {total_facts}")
    print(f"  total fresh cost: ${total_cost:.4f}")
    print(f"  total parse errors: {total_parse_errors}")

    # Post-extraction invariant: when running over the full corpus, the
    # profile_extractor source must cover exactly len(pdf_files) distinct
    # paper_ids. Mismatch means a paper silently produced zero facts
    # (parse errors that survived both prompts, an exception in the loop
    # the per-paper print did not catch, etc.) and the parity gate would
    # then compare a partial dataset against the full migration without
    # noticing.
    distinct_paper_count = conn.execute(
        "SELECT COUNT(DISTINCT paper_id) FROM facts WHERE source = ?",
        ("profile_extractor",),
    ).fetchone()[0]
    expected = len(pdf_files)
    if distinct_paper_count != expected:
        print(
            f"  INVARIANT FAILED: profile_extractor covers "
            f"{distinct_paper_count} distinct paper_ids, expected {expected}"
        )
    else:
        print(
            f"  invariant ok: profile_extractor covers "
            f"{distinct_paper_count} distinct paper_ids"
        )

    # Final source distribution
    rows = conn.execute(
        "SELECT source, COUNT(*) FROM facts GROUP BY source"
    ).fetchall()
    print("  source distribution in facts table:")
    for source, count in rows:
        print(f"    {source}: {count}")

    conn.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
