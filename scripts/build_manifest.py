"""Build the corpus manifest from the strict-FER candidates.

Reads strict_fer_candidates.json, applies the manual reject list, takes the
top 100 by citation count among PDF-having papers, writes manifest.csv with
the schema required by the assessment.

Required columns: id, title, authors, year, venue, citation_count, source_url
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
from pathlib import Path
from typing import Any

DATA = Path(__file__).resolve().parent.parent / "data"

# Manual reject list (positions in the top 120 PDF-having list, 1-indexed).
# These are psychology/clinical/animal/speech papers that mention "facial
# expression" but aren't FER ML research.
REJECT_TITLE_PATTERNS = [
    r"simulation of smiles",
    r"emla cream",
    r"mapping the emotional face",
    r"age, gender, and puberty",
    r"expression intensity, gender",
    r"context-sensitive multimodal emotion recognition from speech",
]

TARGET_SIZE = 100


def make_paper_id(openalex_id: str | None, title: str) -> str:
    """Stable short ID derived from OpenAlex ID or title hash."""
    basis = openalex_id or title or ""
    h = hashlib.sha1(basis.encode("utf-8")).hexdigest()[:10]
    return f"P{h}"


def is_rejected(title: str) -> bool:
    title_l = (title or "").lower()
    return any(re.search(p, title_l) for p in REJECT_TITLE_PATTERNS)


def main() -> None:
    candidates_file = DATA / "strict_fer_candidates.json"
    candidates = json.loads(candidates_file.read_text())

    pdf_candidates = [p for p in candidates if p.get("has_oa_pdf")]
    pdf_candidates.sort(key=lambda p: p.get("citation_count", 0), reverse=True)
    print(f"PDF-having candidates: {len(pdf_candidates)}")

    # Apply rejects
    rejected = []
    kept = []
    for p in pdf_candidates:
        if is_rejected(p.get("title") or ""):
            rejected.append(p)
        else:
            kept.append(p)
    print(f"rejected by pattern: {len(rejected)}")
    for r in rejected:
        print(f"  - [{r['citation_count']}] {(r['title'] or '')[:70]}")

    # Take top N
    final = kept[:TARGET_SIZE]
    print(f"\nfinal corpus size: {len(final)}")
    if len(final) < TARGET_SIZE:
        print(f"WARNING: only {len(final)} kept, need {TARGET_SIZE}")

    # Citation distribution sanity
    counts = [p["citation_count"] for p in final]
    if counts:
        print(f"citation range: {counts[0]} -> {counts[-1]}")
        print(f"median: {counts[len(counts) // 2]}")

    # Write manifest
    manifest_path = DATA / "manifest.csv"
    with manifest_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "id", "title", "authors", "year", "venue",
            "citation_count", "source_url", "doi", "openalex_id", "pdf_url",
        ])
        writer.writeheader()
        for p in final:
            writer.writerow({
                "id": make_paper_id(p.get("id"), p.get("title", "")),
                "title": p.get("title") or "",
                "authors": "; ".join(p.get("authors") or []),
                "year": p.get("year") or "",
                "venue": p.get("venue") or "",
                "citation_count": p.get("citation_count") or 0,
                "source_url": p.get("id") or "",  # OpenAlex URL is the canonical source
                "doi": p.get("doi") or "",
                "openalex_id": p.get("id") or "",
                "pdf_url": p.get("pdf_url") or "",
            })
    print(f"\nwrote manifest to {manifest_path}")

    # Also write the full normalized records for the download script.
    # Note: the OpenAlex record has its own "id" field (a URL); we rename it
    # to "openalex_id" and use our generated short ID as the canonical "id".
    records_path = DATA / "manifest_full.json"
    final_records = []
    for p in final:
        rec = dict(p)
        openalex_url = rec.pop("id", None)
        rec["openalex_id"] = openalex_url
        rec["id"] = make_paper_id(openalex_url, rec.get("title", ""))
        final_records.append(rec)
    records_path.write_text(json.dumps(final_records, indent=2))
    print(f"wrote full records to {records_path}")


if __name__ == "__main__":
    main()
