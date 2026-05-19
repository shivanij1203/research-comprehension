"""Final backfill pass via Semantic Scholar API.

Semantic Scholar has its own OA crawl independent of OpenAlex. Many papers
that OpenAlex doesn't have a PDF for can be found via Semantic Scholar.

Searches for FER papers, filters to strict-FER, downloads with title
validation. Aims to close the gap from current count to 100.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
import sys
import time
from pathlib import Path

import fitz
import requests

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
PDF_DIR = DATA / "pdfs"
TARGET = 100
MIN_TITLE_RATIO = 0.30

SS_API = "https://api.semanticscholar.org/graph/v1/paper/search"
USER_AGENT = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 Chrome/120.0.0.0 Safari/537.36"


# Strict-FER filter (same as refine_corpus.py)
STRONG_POSITIVE = [
    r"facial expression recognition", r"facial action unit", r"facial affect",
    r"facial expression analysis", r"facial micro[- ]?expression",
    r"face emotion", r"affectnet", r"\bfer\d{4}", r"action unit detection",
    r"facial expression classification", r"facial emotion recognition",
]
EXCLUDE_TERMS = [
    r"\beeg\b", r"\belectroencephalogra", r"\bphysiological signal",
    r"\bspeech emotion\b", r"\bvocal\b", r"\bbodily\b", r"\bbody expression",
    r"\bgait\b", r"\bgalvanic\b", r"\becg\b", r"\bfmri\b", r"\bautism therapy\b",
]


def matches_any(text: str, patterns: list[str]) -> bool:
    return any(re.search(p, text, re.IGNORECASE) for p in patterns)


def is_strict_fer(title: str) -> bool:
    title_l = (title or "").lower()
    if matches_any(title_l, EXCLUDE_TERMS):
        return False
    if matches_any(title_l, STRONG_POSITIVE):
        return True
    if "facial" in title_l and ("expression" in title_l or "emotion" in title_l):
        return True
    return False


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


def first_page_text(c: bytes) -> str:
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
            timeout=20, allow_redirects=True, stream=True,
        )
        if r.status_code != 200:
            return None, f"HTTP {r.status_code}"
        chunks, total = [], 0
        for chunk in r.iter_content(chunk_size=64 * 1024):
            chunks.append(chunk)
            total += len(chunk)
            if total > 30 * 1024 * 1024:
                return None, "too large"
        c = b"".join(chunks)
        if not is_pdf_bytes(c):
            return None, "not PDF"
        return c, ""
    except requests.RequestException as e:
        return None, type(e).__name__


def search_ss(query: str, limit: int = 100) -> list[dict]:
    fields = "paperId,title,year,venue,citationCount,openAccessPdf,authors.name,externalIds"
    params = {"query": query, "limit": limit, "fields": fields, "year": "2010-"}
    for attempt in range(4):
        try:
            r = requests.get(SS_API, params=params, timeout=30)
            if r.status_code == 429:
                time.sleep(2 ** attempt)
                continue
            if r.status_code != 200:
                return []
            return r.json().get("data", [])
        except requests.RequestException:
            time.sleep(2 ** attempt)
    return []


def make_id(basis: str) -> str:
    return f"P{hashlib.sha1(basis.encode()).hexdigest()[:10]}"


def existing_state() -> tuple[set[str], set[str], set[str], set[str]]:
    """Return (existing paper IDs, existing OpenAlex URLs, existing titles, content hashes)."""
    valid_ids = {p.stem for p in PDF_DIR.glob("*.pdf")}
    manifest = json.loads((DATA / "manifest_full.json").read_text())
    existing_oa = {
        (r.get("openalex_id") or "").rstrip("/").lower()
        for r in manifest if r["id"] in valid_ids
    }
    existing_titles = {
        normalize(r.get("title") or "") for r in manifest if r["id"] in valid_ids
    }
    hashes = set()
    for pdf in PDF_DIR.glob("*.pdf"):
        try:
            hashes.add(hashlib.md5(pdf.read_bytes()).hexdigest())
        except Exception:
            pass
    return valid_ids, existing_oa, existing_titles, hashes


def main() -> int:
    valid_ids, _existing_oa, existing_titles, content_hashes = existing_state()
    print(f"current valid: {len(valid_ids)} (need {TARGET - len(valid_ids)} more)")

    if len(valid_ids) >= TARGET:
        print("already at target, nothing to do")
        return 0

    # Multiple narrow-focused queries to maximize coverage
    queries = [
        "facial expression recognition deep learning",
        "facial expression recognition CNN",
        "facial expression recognition transformer",
        "facial action unit detection",
        "facial micro expression",
        "facial emotion classification neural",
        "AffectNet facial expression",
        "FER2013 deep learning",
        "facial expression in the wild",
        "occlusion robust facial expression",
    ]

    all_candidates: dict[str, dict] = {}
    for q in queries:
        results = search_ss(q, limit=100)
        for p in results:
            pid = p.get("paperId")
            if not pid or pid in all_candidates:
                continue
            title = p.get("title") or ""
            if not is_strict_fer(title):
                continue
            cc = p.get("citationCount") or 0
            if cc < 50:
                continue
            all_candidates[pid] = p
        time.sleep(1)

    print(f"semantic scholar gathered {len(all_candidates)} candidates")

    # Filter out ones we already have
    new_candidates = []
    for p in all_candidates.values():
        title_norm = normalize(p.get("title") or "")
        if title_norm in existing_titles:
            continue
        if not p.get("openAccessPdf") or not p["openAccessPdf"].get("url"):
            continue
        new_candidates.append(p)

    new_candidates.sort(key=lambda p: p.get("citationCount", 0), reverse=True)
    print(f"after dedup + PDF filter: {len(new_candidates)} new candidates")

    # Try downloading
    backfilled: list[dict] = []
    for cand in new_candidates:
        if len(valid_ids) >= TARGET:
            break
        url = cand["openAccessPdf"]["url"]
        title = cand.get("title") or ""
        title_short = title[:55]
        content, err = fetch(url)
        if content is None:
            print(f"  FAIL [{cand['citationCount']}] {title_short}: {err}")
            continue
        ratio = title_overlap(title, first_page_text(content))
        if ratio < MIN_TITLE_RATIO:
            print(f"  REJECT [{cand['citationCount']}] {title_short}: title mismatch {ratio:.2f}")
            continue
        h = hashlib.md5(content).hexdigest()
        if h in content_hashes:
            print(f"  DUP [{cand['citationCount']}] {title_short}: shares content")
            continue
        content_hashes.add(h)

        new_id = make_id(cand["paperId"])
        (PDF_DIR / f"{new_id}.pdf").write_bytes(content)
        valid_ids.add(new_id)

        authors = [a.get("name") for a in cand.get("authors", []) if a.get("name")]
        backfilled.append({
            "id": new_id,
            "openalex_id": None,
            "semantic_scholar_id": cand["paperId"],
            "title": title,
            "doi": (cand.get("externalIds") or {}).get("DOI"),
            "year": cand.get("year"),
            "venue": cand.get("venue"),
            "authors": authors,
            "citation_count": cand.get("citationCount") or 0,
            "pdf_url": url,
            "has_oa_pdf": True,
        })
        print(f"  +{len(backfilled):>2} [{cand['citationCount']:>4}] {ratio:.2f} | {title_short}  (now {len(valid_ids)}/{TARGET})")
        time.sleep(0.3)

    print(f"\nbackfilled {len(backfilled)} via Semantic Scholar")
    print(f"final: {len(valid_ids)} papers")

    # Rebuild manifest
    full_manifest = json.loads((DATA / "manifest_full.json").read_text())
    survivors = [r for r in full_manifest if r["id"] in valid_ids]
    final = survivors + backfilled
    final.sort(key=lambda r: r.get("citation_count", 0), reverse=True)
    final = final[:TARGET]

    (DATA / "manifest_full.json").write_text(json.dumps(final, indent=2))

    with (DATA / "manifest.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[
            "id", "title", "authors", "year", "venue",
            "citation_count", "source_url", "doi", "openalex_id", "pdf_url",
        ])
        w.writeheader()
        for r in final:
            w.writerow({
                "id": r["id"],
                "title": r.get("title") or "",
                "authors": "; ".join(r.get("authors") or []),
                "year": r.get("year") or "",
                "venue": r.get("venue") or "",
                "citation_count": r.get("citation_count") or 0,
                "source_url": r.get("openalex_id") or r.get("semantic_scholar_id") or "",
                "doi": r.get("doi") or "",
                "openalex_id": r.get("openalex_id") or "",
                "pdf_url": r.get("pdf_url") or "",
            })

    final_ids = {r["id"] for r in final}
    for pdf in PDF_DIR.glob("*.pdf"):
        if pdf.stem not in final_ids:
            pdf.unlink()

    counts = [r.get("citation_count", 0) for r in final]
    print(f"\nFinal manifest: {len(final)} papers")
    if counts:
        print(f"  citation range: {counts[0]} -> {counts[-1]}")
        print(f"  median: {counts[len(counts)//2]}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
