"""Run extraction across all 100 papers.

Orchestrates: PDF parse → self-consistent extraction → SQLite insert.

Idempotent — every model call goes through the cache. Re-running this script
after a partial failure costs $0 for already-extracted papers.

Usage:
    python scripts/extract_facts.py                # extract all
    python scripts/extract_facts.py --limit 5      # smoke test on 5 papers
    python scripts/extract_facts.py --paper Pabc   # single paper
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
load_dotenv(ROOT / ".env")

from src.cache import APICache  # noqa: E402
from src.extractor import extract_paper  # noqa: E402
from src.llm_client import LLMClient  # noqa: E402
from src.pdf_parser import parse_pdf  # noqa: E402
from src.schema import init_db  # noqa: E402

DATA = ROOT / "data"
PDF_DIR = DATA / "pdfs"
DB_PATH = DATA / "facts.db"
CACHE_DIR = ROOT / "cache"


def insert_extraction(conn, paper, extraction, citation_count: int, authors: str,
                      year: int | None = None, venue: str | None = None):
    """Insert one paper's facts into the database."""
    pid = paper.paper_id
    conn.execute("DELETE FROM datasets WHERE paper_id = ?", (pid,))
    conn.execute("DELETE FROM metrics WHERE paper_id = ?", (pid,))
    conn.execute("DELETE FROM architectures WHERE paper_id = ?", (pid,))
    conn.execute("DELETE FROM methodology WHERE paper_id = ?", (pid,))
    conn.execute("DELETE FROM sections WHERE paper_id = ?", (pid,))
    conn.execute("DELETE FROM papers WHERE id = ?", (pid,))

    conn.execute(
        "INSERT INTO papers (id, title, year, venue, authors, citation_count, abstract, n_pages, extracted_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (pid, paper.title, year, venue, authors, citation_count, paper.abstract, paper.n_pages, time.time()),
    )

    for d in extraction.datasets:
        conn.execute(
            "INSERT INTO datasets (paper_id, dataset_name, role, evidence_text, confidence) "
            "VALUES (?, ?, ?, ?, ?)",
            (pid, d.get("name"), d.get("role"), d.get("evidence"), d.get("confidence", 0.5)),
        )

    for m in extraction.metrics:
        try:
            value = float(m.get("value")) if m.get("value") is not None else None
        except (ValueError, TypeError):
            value = None
        conn.execute(
            "INSERT INTO metrics (paper_id, dataset, metric_name, value, conditions, evidence_text, confidence) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (pid, m.get("dataset"), m.get("metric_name"), value, m.get("conditions"),
             m.get("evidence"), m.get("confidence", 0.5)),
        )

    for a in extraction.architectures:
        try:
            params = float(a.get("params_millions")) if a.get("params_millions") is not None else None
        except (ValueError, TypeError):
            params = None
        conn.execute(
            "INSERT INTO architectures (paper_id, family, backbone, params_millions, evidence_text, confidence) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (pid, a.get("family"), a.get("backbone"), params, a.get("evidence"), a.get("confidence", 0.5)),
        )

    for x in extraction.methodology:
        conn.execute(
            "INSERT INTO methodology (paper_id, choice_name, choice_value, evidence_text, confidence) "
            "VALUES (?, ?, ?, ?, ?)",
            (pid, x.get("choice_name"), x.get("choice_value"), x.get("evidence"), x.get("confidence", 0.5)),
        )

    for s in paper.sections:
        # Limit section text storage to keep DB lean
        text = s["text"][:8000]
        conn.execute(
            "INSERT INTO sections (paper_id, section_name, text, embedding_id) "
            "VALUES (?, ?, ?, ?)",
            (pid, s["name"], text, None),
        )

    conn.commit()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None, help="extract only first N papers")
    parser.add_argument("--paper", type=str, default=None, help="extract a single paper by ID")
    args = parser.parse_args()

    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("ERROR: ANTHROPIC_API_KEY not set in environment / .env")
        return 2

    cache = APICache(CACHE_DIR)
    client = LLMClient(cache)
    conn = init_db(DB_PATH)

    manifest = json.loads((DATA / "manifest_full.json").read_text())
    by_id = {r["id"]: r for r in manifest}

    # Filter to papers that have a PDF on disk
    available_pdfs = {p.stem: p for p in PDF_DIR.glob("*.pdf") if p.stat().st_size > 1024}
    targets: list[dict] = []
    for rec in manifest:
        if rec["id"] not in available_pdfs:
            continue
        if args.paper and rec["id"] != args.paper:
            continue
        targets.append(rec)
    if args.limit:
        targets = targets[: args.limit]

    print(f"extracting from {len(targets)} papers")
    print(f"cost so far: ${cache.total_cost():.4f}")

    succeeded = 0
    failed = 0
    parse_error_count = 0
    fresh_calls = 0

    for i, rec in enumerate(targets, 1):
        pid = rec["id"]
        pdf_path = available_pdfs[pid]
        title = (rec.get("title") or "")[:60]
        try:
            paper = parse_pdf(pdf_path, pid, manifest_title=rec.get("title") or "")
        except Exception as e:  # noqa: BLE001
            print(f"  [{i:>3}/{len(targets)}] PARSE-FAIL {pid}: {type(e).__name__}: {e}")
            failed += 1
            continue

        try:
            extraction = extract_paper(client, paper)
        except Exception as e:  # noqa: BLE001
            print(f"  [{i:>3}/{len(targets)}] EXTRACT-FAIL {pid}: {type(e).__name__}: {e}")
            failed += 1
            continue

        authors = "; ".join(rec.get("authors") or [])
        cc = rec.get("citation_count") or 0
        year = rec.get("year")
        venue = rec.get("venue")
        insert_extraction(conn, paper, extraction, cc, authors, year=year, venue=venue)

        if extraction.parse_errors:
            parse_error_count += 1
        if not extraction.cached:
            fresh_calls += 1

        cache_str = "cache" if extraction.cached else f"${extraction.cost_usd:.4f}"
        n_facts = len(extraction.datasets) + len(extraction.metrics) + \
                  len(extraction.architectures) + len(extraction.methodology)
        print(f"  [{i:>3}/{len(targets)}] OK {pid} ({cache_str}, {n_facts} facts) | {title}")
        succeeded += 1

    print()
    print(f"extracted: {succeeded}, failed: {failed}, parse errors: {parse_error_count}")
    print(f"fresh API calls: {fresh_calls}, cached: {len(targets) - fresh_calls - failed}")
    print(f"cumulative cost: ${cache.total_cost():.4f}")
    print(f"cost breakdown:")
    for label, c in cache.cost_breakdown().items():
        print(f"  {label}: ${c:.4f}")

    return 0 if succeeded > 0 else 1


if __name__ == "__main__":
    sys.exit(main())
