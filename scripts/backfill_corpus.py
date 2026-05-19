"""Backfill the corpus from lower-cited candidates when top picks fail.

Strategy:
  1. Identify which paper IDs in current manifest have valid PDFs
  2. Pull next-best candidates from strict_fer_candidates.json (positions 101+)
  3. Download with full recovery cascade + title validation
  4. Replace failed slots with successful backfills
  5. Rewrite manifest_full.json + manifest.csv with the FINAL 100

Repeats download attempts internally — designed to be the final corpus pass.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from urllib.parse import quote

import fitz
import requests

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
PDF_DIR = DATA / "pdfs"

EMAIL = "shivanijagannatham@gmail.com"
USER_AGENT = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
TIMEOUT = 25
MAX_SIZE_MB = 30
MIN_TITLE_RATIO = 0.35
TARGET = 100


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


def is_pdf_bytes(c: bytes) -> bool:
    return c[:5] == b"%PDF-"


def first_page_text_from_bytes(c: bytes) -> str:
    try:
        doc = fitz.open(stream=c, filetype="pdf")
        if len(doc) == 0:
            return ""
        t = doc[0].get_text()
        doc.close()
        return t
    except Exception:
        return ""


def fetch(url: str) -> tuple[bytes | None, str]:
    try:
        r = requests.get(
            url, headers={"User-Agent": USER_AGENT, "Accept": "application/pdf,*/*"},
            timeout=TIMEOUT, allow_redirects=True, stream=True,
        )
        if r.status_code != 200:
            return None, f"HTTP {r.status_code}"
        chunks, total = [], 0
        for chunk in r.iter_content(chunk_size=64 * 1024):
            chunks.append(chunk)
            total += len(chunk)
            if total > MAX_SIZE_MB * 1024 * 1024:
                return None, "too large"
        c = b"".join(chunks)
        if not is_pdf_bytes(c):
            return None, "not PDF"
        return c, ""
    except requests.RequestException as e:
        return None, type(e).__name__


def clean_doi(d: str) -> str:
    if not d:
        return ""
    m = re.search(r"10\.\S+", d)
    return m.group(0) if m else d


def get_candidate_urls(rec: dict) -> list[tuple[str, str]]:
    """Return list of (source, url) for trying. Most-reliable first."""
    urls: list[tuple[str, str]] = []
    title = rec.get("title") or ""
    doi = clean_doi(rec.get("doi") or "")
    pdf_url = rec.get("pdf_url")
    openalex_id = rec.get("openalex_id") or rec.get("id") or ""

    if pdf_url:
        urls.append(("openalex_direct", pdf_url))

    # Unpaywall
    if doi:
        try:
            r = requests.get(f"https://api.unpaywall.org/v2/{doi}?email={EMAIL}", timeout=10)
            if r.status_code == 200:
                d = r.json()
                for loc in (d.get("oa_locations") or []):
                    if loc.get("url_for_pdf"):
                        urls.append(("unpaywall_pdf", loc["url_for_pdf"]))
                    if loc.get("url"):
                        urls.append(("unpaywall_oa", loc["url"]))
        except Exception:  # noqa: BLE001
            pass

    # OpenAlex locations
    if openalex_id and openalex_id.startswith("http"):
        try:
            r = requests.get(openalex_id, params={"mailto": EMAIL}, timeout=10)
            if r.status_code == 200:
                d = r.json()
                for loc in (d.get("locations") or []):
                    if loc.get("pdf_url"):
                        urls.append(("openalex_locs", loc["pdf_url"]))
        except Exception:  # noqa: BLE001
            pass

    # arXiv title (last-resort, requires validation)
    if title:
        try:
            q = title.replace('"', "").replace(":", "")[:200]
            r = requests.get(
                f"https://export.arxiv.org/api/query?search_query=ti:{quote(q)}&max_results=2",
                timeout=10,
            )
            if r.status_code == 200:
                ids = re.findall(r"<id>https?://arxiv\.org/abs/([^<]+)</id>", r.text)
                for aid in ids:
                    urls.append(("arxiv", f"https://arxiv.org/pdf/{aid}.pdf"))
        except Exception:  # noqa: BLE001
            pass

    # Dedupe URLs
    seen = set()
    out = []
    for src, u in urls:
        if u not in seen:
            seen.add(u)
            out.append((src, u))
    return out


def download_validated(rec: dict, out_path: Path) -> tuple[bool, str]:
    """Try to download a paper, validating title match. Returns (success, reason)."""
    title = rec.get("title") or ""
    urls = get_candidate_urls(rec)
    if not urls:
        return False, "no urls"
    last_err = "no source worked"
    for source, url in urls[:6]:  # at most 6 sources per paper
        content, err = fetch(url)
        if content is None:
            last_err = f"{source}: {err}"
            continue
        page_text = first_page_text_from_bytes(content)
        ratio = title_overlap(title, page_text)
        if ratio >= MIN_TITLE_RATIO:
            out_path.write_bytes(content)
            return True, f"{source} (ratio={ratio:.2f})"
        last_err = f"{source}: title mismatch {ratio:.2f}"
        time.sleep(0.2)
    return False, last_err


def get_existing_content_hashes() -> set[str]:
    hashes = set()
    for pdf in PDF_DIR.glob("*.pdf"):
        try:
            hashes.add(hashlib.md5(pdf.read_bytes()).hexdigest())
        except Exception:  # noqa: BLE001
            pass
    return hashes


def main() -> int:
    # Current valid IDs = those with PDF on disk (validation already deleted bad ones)
    valid_ids = {p.stem for p in PDF_DIR.glob("*.pdf") if p.stat().st_size > 1024}
    print(f"current valid PDFs: {len(valid_ids)}")

    # Load full strict-FER candidate pool, sorted by citation
    candidates = json.loads((DATA / "strict_fer_candidates.json").read_text())
    pdf_candidates = [p for p in candidates if p.get("has_oa_pdf")]
    pdf_candidates.sort(key=lambda p: p.get("citation_count", 0), reverse=True)

    # Reject patterns from build_manifest
    REJECT_TITLE_PATTERNS = [
        r"simulation of smiles", r"emla cream", r"mapping the emotional face",
        r"age, gender, and puberty", r"expression intensity, gender",
        r"context-sensitive multimodal emotion recognition from speech",
    ]
    pdf_candidates = [
        p for p in pdf_candidates
        if not any(re.search(pat, (p.get("title") or "").lower()) for pat in REJECT_TITLE_PATTERNS)
    ]

    # Helper: stable ID
    def make_id(openalex_id, title):
        basis = openalex_id or title or ""
        return f"P{hashlib.sha1(basis.encode()).hexdigest()[:10]}"

    # Skip candidates that are already in the valid set
    existing_oa_ids = set()
    current_manifest = json.loads((DATA / "manifest_full.json").read_text())
    for r in current_manifest:
        if r["id"] in valid_ids:
            existing_oa_ids.add(r.get("openalex_id"))

    # Backfill loop: walk candidates, try downloading until we hit TARGET valid
    print(f"need {TARGET - len(valid_ids)} more papers")
    print(f"candidate pool size: {len(pdf_candidates)}")

    existing_content_hashes = get_existing_content_hashes()
    backfilled: list[dict] = []
    attempted = 0

    for cand in pdf_candidates:
        if len(valid_ids) >= TARGET:
            break
        oa_id = cand.get("id")  # OpenAlex URL
        if oa_id in existing_oa_ids:
            continue
        title_short = (cand.get("title") or "")[:55]
        new_id = make_id(oa_id, cand.get("title"))
        if new_id in valid_ids:
            continue
        out = PDF_DIR / f"{new_id}.pdf"
        # Build a "rec" dict with the right field names for download_validated
        rec = {
            "id": new_id,
            "openalex_id": oa_id,
            "title": cand.get("title"),
            "doi": cand.get("doi"),
            "pdf_url": cand.get("pdf_url"),
        }
        attempted += 1
        ok, reason = download_validated(rec, out)
        if not ok:
            print(f"  [{attempted}] FAIL [{cand.get('citation_count')}] {title_short}: {reason}")
            continue

        # Check it's not duplicate content with something already on disk
        h = hashlib.md5(out.read_bytes()).hexdigest()
        if h in existing_content_hashes:
            out.unlink()
            print(f"  [{attempted}] DUP  [{cand.get('citation_count')}] {title_short}: shares content with existing")
            continue
        existing_content_hashes.add(h)

        # Build the full record to add to manifest
        venue_obj = (cand.get("primary_location") or {}).get("source") or {}
        authors = []
        for a in cand.get("authorships", []) or []:
            au = a.get("author") or {}
            if au.get("display_name"):
                authors.append(au["display_name"])
        backfilled.append({
            "id": new_id,
            "openalex_id": oa_id,
            "title": cand.get("title"),
            "doi": cand.get("doi"),
            "year": cand.get("year"),
            "venue": venue_obj.get("display_name"),
            "authors": authors,
            "citation_count": cand.get("citation_count"),
            "pdf_url": cand.get("pdf_url"),
            "has_oa_pdf": True,
        })
        valid_ids.add(new_id)
        print(f"  [{attempted}] OK   [{cand.get('citation_count')}] {title_short} (now {len(valid_ids)}/{TARGET})")
        time.sleep(0.3)

    print(f"\nbackfill: {len(backfilled)} papers added (after {attempted} attempts)")
    print(f"final corpus: {len(valid_ids)} papers")

    # Rebuild manifest from valid IDs
    full_manifest = json.loads((DATA / "manifest_full.json").read_text())
    survivors = [r for r in full_manifest if r["id"] in valid_ids]
    final_manifest = survivors + backfilled

    # Sort by citation count desc, take TARGET
    final_manifest.sort(key=lambda r: r.get("citation_count", 0), reverse=True)
    final_manifest = final_manifest[:TARGET]

    (DATA / "manifest_full.json").write_text(json.dumps(final_manifest, indent=2))

    # Write CSV
    with (DATA / "manifest.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "id", "title", "authors", "year", "venue",
            "citation_count", "source_url", "doi", "openalex_id", "pdf_url",
        ])
        writer.writeheader()
        for r in final_manifest:
            writer.writerow({
                "id": r["id"],
                "title": r.get("title") or "",
                "authors": "; ".join(r.get("authors") or []),
                "year": r.get("year") or "",
                "venue": r.get("venue") or "",
                "citation_count": r.get("citation_count") or 0,
                "source_url": r.get("openalex_id") or "",
                "doi": r.get("doi") or "",
                "openalex_id": r.get("openalex_id") or "",
                "pdf_url": r.get("pdf_url") or "",
            })

    counts = [r["citation_count"] for r in final_manifest]
    print(f"\nFinal manifest: {len(final_manifest)} papers")
    if counts:
        print(f"  citation range: {counts[0]} -> {counts[-1]}")
        print(f"  median: {counts[len(counts)//2]}")

    # Cleanup: delete any PDFs not in final manifest
    final_ids = {r["id"] for r in final_manifest}
    for pdf in PDF_DIR.glob("*.pdf"):
        if pdf.stem not in final_ids:
            pdf.unlink()

    return 0 if len(final_manifest) >= 95 else 1


if __name__ == "__main__":
    sys.exit(main())
