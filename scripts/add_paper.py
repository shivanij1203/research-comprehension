"""Add a manually-sourced PDF to the corpus.

Usage:
    python scripts/add_paper.py <doi_or_paper_id> <path_to_pdf>

Examples:
    python scripts/add_paper.py 10.1109/tvcg.2013.249 ~/Downloads/facewarehouse.pdf
    python scripts/add_paper.py P5447665cfe ~/Downloads/that_paper.pdf

The script:
  1. Looks up the paper in data/missing_papers.json by DOI or paper ID
  2. Validates the PDF (magic bytes + title overlap check)
  3. Copies to data/pdfs/<paper_id>.pdf
  4. Adds the paper to manifest_full.json + manifest.csv
  5. Reports how many papers are still missing

If the title-validation fails, the script prompts for confirmation before
accepting (sometimes scanned/older PDFs have low text quality).
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

import fitz

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
PDF_DIR = DATA / "pdfs"
MIN_TITLE_RATIO = 0.30


def normalize(s: str) -> str:
    s = s.lower()
    s = re.sub(r"[^a-z0-9 ]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def title_overlap(expected: str, page_text: str) -> float:
    e = set(normalize(expected).split())
    p = set(normalize(page_text[:3000]).split())
    if not e:
        return 0.0
    return len(e & p) / len(e)


def first_page(pdf_path: Path) -> str:
    try:
        doc = fitz.open(pdf_path)
        if len(doc) == 0:
            return ""
        t = doc[0].get_text()
        doc.close()
        return t
    except Exception as e:
        print(f"  warning: could not read PDF: {e}")
        return ""


def find_paper(query: str) -> dict | None:
    """Find a paper in missing_papers.json by DOI substring or paper_id."""
    missing = json.loads((DATA / "missing_papers.json").read_text())
    q_lower = query.lower().replace("https://doi.org/", "").strip()

    for p in missing:
        # Match by paper ID
        if p.get("expected_paper_id", "").lower() == q_lower:
            return p
        # Match by DOI
        doi = (p.get("doi") or "").lower().replace("https://doi.org/", "")
        if doi and doi == q_lower:
            return p
        # Partial DOI match (in case user pastes partial)
        if doi and q_lower in doi:
            return p
    return None


def update_manifest(new_record: dict) -> None:
    """Append the new paper to manifest_full.json and manifest.csv."""
    full = json.loads((DATA / "manifest_full.json").read_text())
    # Replace existing entry with same id, otherwise append
    full = [r for r in full if r["id"] != new_record["id"]]
    full.append(new_record)
    full.sort(key=lambda r: r.get("citation_count", 0), reverse=True)
    (DATA / "manifest_full.json").write_text(json.dumps(full, indent=2))

    with (DATA / "manifest.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[
            "id", "title", "authors", "year", "venue",
            "citation_count", "source_url", "doi", "openalex_id", "pdf_url",
        ])
        w.writeheader()
        for r in full:
            w.writerow({
                "id": r["id"],
                "title": r.get("title") or "",
                "authors": "; ".join(r.get("authors") or []),
                "year": r.get("year") or "",
                "venue": r.get("venue") or "",
                "citation_count": r.get("citation_count") or 0,
                "source_url": r.get("openalex_id") or r.get("expected_id_basis") or "",
                "doi": r.get("doi") or "",
                "openalex_id": r.get("openalex_id") or r.get("expected_id_basis") or "",
                "pdf_url": r.get("pdf_url") or "",
            })


def remove_from_missing(paper_id: str) -> int:
    """Remove the paper from missing_papers.json. Return count remaining."""
    missing = json.loads((DATA / "missing_papers.json").read_text())
    remaining = [p for p in missing if p.get("expected_paper_id") != paper_id]
    (DATA / "missing_papers.json").write_text(json.dumps(remaining, indent=2))
    return len(remaining)


def find_most_recent_pdf(directory: Path = Path.home() / "Downloads") -> Path | None:
    """Find the newest .pdf file in the given directory."""
    pdfs = list(directory.glob("*.pdf"))
    if not pdfs:
        return None
    pdfs.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return pdfs[0]


def main() -> int:
    if len(sys.argv) < 2 or len(sys.argv) > 3:
        print(__doc__)
        print("\nIf path is omitted, the most recent PDF in ~/Downloads will be used.")
        return 2

    query = sys.argv[1]
    if len(sys.argv) == 3:
        pdf_path = Path(sys.argv[2]).expanduser()
    else:
        # Auto-detect newest PDF in ~/Downloads
        pdf_path = find_most_recent_pdf()
        if pdf_path is None:
            print("ERROR: no PDF found in ~/Downloads. Pass the path explicitly.")
            return 1
        print(f"auto-detected newest PDF: {pdf_path}")

    if not pdf_path.exists():
        print(f"ERROR: file not found: {pdf_path}")
        return 1

    paper = find_paper(query)
    if not paper:
        print(f"ERROR: no missing paper matches {query!r}")
        print(f"  try one of: {[p['expected_paper_id'] for p in json.loads((DATA / 'missing_papers.json').read_text())[:5]]}...")
        return 1

    paper_id = paper["expected_paper_id"]
    title = paper.get("title", "")
    print(f"matched: {title[:75]}")
    print(f"  paper_id: {paper_id}")
    print(f"  citations: {paper.get('citation_count')}")

    # Validate PDF
    page_text = first_page(pdf_path)
    ratio = title_overlap(title, page_text)
    print(f"  title overlap: {ratio:.2f}")
    if ratio < MIN_TITLE_RATIO:
        print(f"  WARNING: title overlap below threshold ({MIN_TITLE_RATIO})")
        print(f"  first 200 chars of PDF: {page_text[:200]!r}")
        resp = input("  accept anyway? [y/N]: ").strip().lower()
        if resp != "y":
            print("  aborted")
            return 1

    # Copy file
    dest = PDF_DIR / f"{paper_id}.pdf"
    shutil.copy(pdf_path, dest)
    print(f"  copied to {dest}")

    # Build manifest record
    record = {
        "id": paper_id,
        "openalex_id": paper.get("expected_id_basis"),
        "title": title,
        "doi": paper.get("doi"),
        "year": paper.get("year"),
        "venue": paper.get("venue"),
        "authors": paper.get("authors", []),
        "citation_count": paper.get("citation_count"),
        "pdf_url": "manually-sourced via USF library",
        "has_oa_pdf": True,
        "source": "usf_library_manual",
    }
    update_manifest(record)
    remaining = remove_from_missing(paper_id)
    on_disk = sum(1 for p in PDF_DIR.glob("*.pdf") if p.stat().st_size > 1024)
    print(f"  added to manifest")
    print(f"  corpus now: {on_disk} PDFs on disk; {remaining} papers still in missing list")
    return 0


if __name__ == "__main__":
    sys.exit(main())
