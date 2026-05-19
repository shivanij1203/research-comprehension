"""Day 3 step 2: build FAISS index + citation graph + field_canon.

Run AFTER extract_facts.py. No paid API calls — uses local embeddings,
the OpenAlex free API for references, and SQL queries for canon derivation.
"""

from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.citation_graph import build_citation_graph  # noqa: E402
from src.embeddings import SectionIndex  # noqa: E402

DATA = ROOT / "data"
DB_PATH = DATA / "facts.db"


def derive_field_canon() -> None:
    """Identify standard FER benchmarks/datasets used by the most-cited papers.

    Heuristic: a dataset is "canonical" if used by >= 5 of the top-20 papers
    by citation count, OR by >= 15 papers across the whole corpus.

    This populates field_canon for Tier 7 (negation) queries —
    "which standard FER benchmark is conspicuously absent from this corpus".
    """
    conn = sqlite3.connect(str(DB_PATH))
    conn.execute("DELETE FROM field_canon")

    # Top 20 papers by citation count
    top20 = [r[0] for r in conn.execute(
        "SELECT id FROM papers ORDER BY citation_count DESC LIMIT 20"
    ).fetchall()]
    top20_set = set(top20)

    # Count dataset usage
    rows = conn.execute(
        "SELECT paper_id, dataset_name FROM datasets WHERE dataset_name IS NOT NULL"
    ).fetchall()

    top20_counts: dict[str, int] = {}
    all_counts: dict[str, int] = {}
    for paper_id, ds in rows:
        ds_norm = ds.strip().lower()
        if not ds_norm or len(ds_norm) > 100:
            continue
        all_counts[ds_norm] = all_counts.get(ds_norm, 0) + 1
        if paper_id in top20_set:
            top20_counts[ds_norm] = top20_counts.get(ds_norm, 0) + 1

    canon: list[tuple[str, str, str]] = []
    seen = set()
    for ds, n in sorted(top20_counts.items(), key=lambda kv: -kv[1]):
        if n >= 3 and ds not in seen:
            canon.append((ds, "benchmark", f"used by {n} of top 20 papers; {all_counts.get(ds, 0)} total"))
            seen.add(ds)

    # Also: any dataset used by >=10 papers across the corpus, even if not in top 20
    for ds, n in sorted(all_counts.items(), key=lambda kv: -kv[1]):
        if n >= 10 and ds not in seen:
            canon.append((ds, "benchmark", f"used by {n} corpus papers (long tail of canon)"))
            seen.add(ds)

    for name, category, desc in canon:
        conn.execute(
            "INSERT INTO field_canon (name, category, description) VALUES (?, ?, ?)",
            (name, category, desc),
        )
    conn.commit()
    conn.close()

    print(f"derived field_canon with {len(canon)} entries:")
    for name, _, desc in canon[:30]:
        print(f"  {name}: {desc}")


def main() -> int:
    if not DB_PATH.exists():
        print(f"ERROR: {DB_PATH} doesn't exist — run extract_facts.py first")
        return 1

    print("=" * 60)
    print("STEP 1: build FAISS section index")
    print("=" * 60)
    sec_idx = SectionIndex(DATA / "faiss", DB_PATH)
    sec_idx.build()

    print("\n" + "=" * 60)
    print("STEP 2: build citation graph from OpenAlex references")
    print("=" * 60)
    build_citation_graph(
        manifest_path=DATA / "manifest_full.json",
        out_path=DATA / "citation_graph.gpickle",
    )

    print("\n" + "=" * 60)
    print("STEP 3: derive field_canon (standard FER benchmarks)")
    print("=" * 60)
    derive_field_canon()

    print("\nall indexes built ✓")
    return 0


if __name__ == "__main__":
    sys.exit(main())
