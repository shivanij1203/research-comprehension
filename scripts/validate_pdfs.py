"""Validate every downloaded PDF actually matches its expected title.

Problem: arXiv title-based search returned duplicate / wrong PDFs for many
recovery queries. This script:
  1. Parses the first page of each PDF to extract candidate text
  2. Fuzzy-matches against the expected title from manifest
  3. Marks mismatched and duplicate PDFs as INVALID
  4. Writes invalid IDs to data/invalid_pdfs.json for re-download
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from difflib import SequenceMatcher
from pathlib import Path

import fitz

DATA = Path(__file__).resolve().parent.parent / "data"
PDF_DIR = DATA / "pdfs"

MIN_TITLE_RATIO = 0.35  # fuzzy match threshold


def normalize_text(s: str) -> str:
    s = s.lower()
    s = re.sub(r"[^a-z0-9 ]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def get_first_page_text(pdf_path: Path) -> str:
    try:
        doc = fitz.open(pdf_path)
        if len(doc) == 0:
            return ""
        text = doc[0].get_text()
        doc.close()
        return text
    except Exception:
        return ""


def title_match_ratio(expected_title: str, first_page_text: str) -> float:
    """Best fuzzy match between expected title and any line in first page."""
    expected_norm = normalize_text(expected_title)
    if not expected_norm:
        return 0.0
    expected_words = set(expected_norm.split())

    # Word-overlap heuristic — robust against PDF formatting weirdness
    page_norm = normalize_text(first_page_text[:3000])
    page_words = set(page_norm.split())
    if not page_words or not expected_words:
        return 0.0

    overlap = len(expected_words & page_words) / len(expected_words)
    return overlap


def main() -> None:
    manifest = json.loads((DATA / "manifest_full.json").read_text())
    by_id = {r["id"]: r for r in manifest}

    pdfs = sorted(PDF_DIR.glob("*.pdf"))
    print(f"validating {len(pdfs)} PDFs against expected titles\n")

    # Step 1: hash all PDFs to find duplicates
    hashes: dict[str, list[str]] = defaultdict(list)
    for pdf in pdfs:
        h = hashlib.md5(pdf.read_bytes()).hexdigest()
        hashes[h].append(pdf.stem)

    dup_clusters = {h: ids for h, ids in hashes.items() if len(ids) > 1}
    print(f"unique content hashes: {len(hashes)}")
    print(f"duplicate clusters: {len(dup_clusters)}")
    print(f"papers in duplicate clusters: {sum(len(ids) for ids in dup_clusters.values())}\n")

    # Step 2: validate each PDF against expected title
    invalid_ids: list[dict] = []
    valid_ids: list[str] = []
    cluster_winners: dict[str, str] = {}  # for each duplicate cluster, the ID that legitimately matches

    for pdf in pdfs:
        pid = pdf.stem
        rec = by_id.get(pid)
        if not rec:
            invalid_ids.append({"id": pid, "reason": "not in manifest"})
            continue
        expected_title = rec.get("title") or ""
        first_page = get_first_page_text(pdf)
        ratio = title_match_ratio(expected_title, first_page)
        if ratio >= MIN_TITLE_RATIO:
            valid_ids.append(pid)
            # Track which paper "owns" this PDF content
            h = hashlib.md5(pdf.read_bytes()).hexdigest()
            if h not in cluster_winners:
                cluster_winners[h] = pid
        else:
            invalid_ids.append({
                "id": pid,
                "expected_title": expected_title[:80],
                "match_ratio": round(ratio, 2),
                "reason": "title mismatch",
            })

    # Step 3: in each duplicate cluster, keep ONLY the validated owner; mark
    # other IDs in the cluster as invalid (they got the wrong PDF)
    extra_invalid: list[dict] = []
    valid_set = set(valid_ids)
    for h, ids in dup_clusters.items():
        winner = cluster_winners.get(h)
        for pid in ids:
            if pid != winner and pid in valid_set:
                # Conflict — multiple valid IDs share content. Keep the winner.
                valid_set.discard(pid)
                extra_invalid.append({
                    "id": pid, "reason": "duplicate content with another valid paper",
                    "shared_with": winner,
                })

    invalid_ids.extend(extra_invalid)

    # Step 4: delete invalid PDFs so re-download works
    deleted = 0
    for entry in invalid_ids:
        pid = entry["id"]
        path = PDF_DIR / f"{pid}.pdf"
        if path.exists():
            path.unlink()
            deleted += 1

    valid_count = len(valid_set)
    print(f"valid PDFs: {valid_count}")
    print(f"invalid PDFs: {len(invalid_ids)} (deleted {deleted} bad files)")
    print()

    # Show breakdown
    by_reason: dict[str, int] = defaultdict(int)
    for e in invalid_ids:
        by_reason[e["reason"]] += 1
    for reason, n in by_reason.items():
        print(f"  {reason}: {n}")

    out = DATA / "invalid_pdfs.json"
    out.write_text(json.dumps(invalid_ids, indent=2))
    print(f"\ninvalid IDs logged to {out}")
    print(f"need to recover {len(invalid_ids)} more PDFs to reach 100")


if __name__ == "__main__":
    main()
