"""Recover failed PDF downloads using Unpaywall + arXiv title search.

For each paper in download_failures.json, try:
  1. Unpaywall API (DOI → OA version) — free, designed for exactly this
  2. arXiv search by title — many ML/CS papers have arXiv preprints
  3. Semantic Scholar API (openAccessPdf field) — different OA crawl than OpenAlex

Idempotent: skips papers already on disk.
"""

from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path
from urllib.parse import quote

import requests

DATA = Path(__file__).resolve().parent.parent / "data"
PDF_DIR = DATA / "pdfs"

EMAIL = "shivanijagannatham@gmail.com"
USER_AGENT = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
TIMEOUT = 30
MAX_SIZE_MB = 30


def is_pdf(content: bytes) -> bool:
    return content[:5] == b"%PDF-"


def download_one(url: str) -> tuple[bytes | None, str]:
    """Download a URL. Same logic as download_pdfs.py."""
    try:
        headers = {"User-Agent": USER_AGENT, "Accept": "application/pdf,*/*"}
        r = requests.get(url, headers=headers, timeout=TIMEOUT, allow_redirects=True, stream=True)
        if r.status_code != 200:
            return None, f"HTTP {r.status_code}"
        chunks = []
        total = 0
        for chunk in r.iter_content(chunk_size=64 * 1024):
            chunks.append(chunk)
            total += len(chunk)
            if total > MAX_SIZE_MB * 1024 * 1024:
                return None, "too large"
        content = b"".join(chunks)
        if not is_pdf(content):
            preview = content[:200].decode("utf-8", errors="ignore")
            if "<html" in preview.lower():
                return None, "HTML"
            return None, f"not PDF: {content[:8]!r}"
        return content, ""
    except requests.RequestException as e:
        return None, f"req_err: {type(e).__name__}"


def clean_doi(doi: str) -> str:
    """Strip URL prefix from DOI."""
    if not doi:
        return ""
    m = re.search(r"10\.\S+", doi)
    return m.group(0) if m else doi


def try_unpaywall(doi: str) -> list[str]:
    """Query Unpaywall API. Returns candidate PDF URLs."""
    doi_clean = clean_doi(doi)
    if not doi_clean:
        return []
    url = f"https://api.unpaywall.org/v2/{doi_clean}?email={EMAIL}"
    try:
        r = requests.get(url, timeout=15)
        if r.status_code != 200:
            return []
        data = r.json()
    except (requests.RequestException, json.JSONDecodeError):
        return []
    candidates = []
    best = data.get("best_oa_location") or {}
    if best.get("url_for_pdf"):
        candidates.append(best["url_for_pdf"])
    if best.get("url"):
        candidates.append(best["url"])
    for loc in data.get("oa_locations", []) or []:
        if loc.get("url_for_pdf") and loc["url_for_pdf"] not in candidates:
            candidates.append(loc["url_for_pdf"])
    return candidates


def try_arxiv_title(title: str) -> list[str]:
    """Search arXiv by exact-ish title match."""
    if not title:
        return []
    # arXiv API expects URL-encoded query
    q = title.replace('"', "").replace(":", "")[:200]
    url = f"https://export.arxiv.org/api/query?search_query=ti:{quote(q)}&max_results=3"
    try:
        r = requests.get(url, timeout=15)
        if r.status_code != 200:
            return []
        text = r.text
    except requests.RequestException:
        return []
    # Parse arXiv IDs from atom feed
    ids = re.findall(r"<id>https?://arxiv\.org/abs/([^<]+)</id>", text)
    pdfs = [f"https://arxiv.org/pdf/{aid}.pdf" for aid in ids]
    return pdfs


def try_semantic_scholar(doi: str) -> list[str]:
    """Hit Semantic Scholar by DOI (different OA crawl than OpenAlex)."""
    doi_clean = clean_doi(doi)
    if not doi_clean:
        return []
    url = f"https://api.semanticscholar.org/graph/v1/paper/DOI:{doi_clean}"
    params = {"fields": "openAccessPdf,externalIds"}
    try:
        r = requests.get(url, params=params, timeout=15)
        if r.status_code != 200:
            return []
        data = r.json()
    except (requests.RequestException, json.JSONDecodeError):
        return []
    candidates = []
    oa = data.get("openAccessPdf") or {}
    if oa.get("url"):
        candidates.append(oa["url"])
    # Sometimes externalIds contains an arXiv ID we missed
    ext = data.get("externalIds") or {}
    if ext.get("ArXiv"):
        candidates.append(f"https://arxiv.org/pdf/{ext['ArXiv']}.pdf")
    return candidates


def main() -> int:
    failures = json.loads((DATA / "download_failures.json").read_text())
    full = {r["id"]: r for r in json.loads((DATA / "manifest_full.json").read_text())}

    recovered = 0
    still_failing: list[dict] = []

    for i, fail in enumerate(failures, 1):
        pid = fail["id"]
        out = PDF_DIR / f"{pid}.pdf"
        if out.exists() and out.stat().st_size > 1024:
            recovered += 1
            continue

        rec = full.get(pid, {})
        title = rec.get("title") or fail.get("title") or ""
        doi = rec.get("doi") or fail.get("doi") or ""

        # Try sources in order
        sources_tried: list[str] = []
        downloaded = False
        last_err = ""

        for source_name, getter in [
            ("unpaywall", lambda: try_unpaywall(doi)),
            ("arxiv_title", lambda: try_arxiv_title(title)),
            ("sem_scholar", lambda: try_semantic_scholar(doi)),
        ]:
            urls = getter()
            for url in urls:
                content, err = download_one(url)
                sources_tried.append(f"{source_name}({url[:60]}...)")
                if content is not None:
                    out.write_bytes(content)
                    print(f"  [{i:>3}/{len(failures)}] OK   {pid} via {source_name} | {title[:55]}")
                    downloaded = True
                    recovered += 1
                    break
                last_err = f"{source_name}: {err}"
            if downloaded:
                break
            time.sleep(0.3)

        if not downloaded:
            still_failing.append({
                "id": pid, "title": title, "doi": doi,
                "last_error": last_err, "sources_tried": sources_tried,
            })
            print(f"  [{i:>3}/{len(failures)}] FAIL {pid}: {last_err} | {title[:50]}")

        time.sleep(0.3)

    print()
    print(f"recovered: {recovered}")
    print(f"still failing: {len(still_failing)}")
    total_on_disk = sum(1 for p in (PDF_DIR.glob("*.pdf")) if p.stat().st_size > 1024)
    print(f"total PDFs on disk now: {total_on_disk} / 100")

    if still_failing:
        out_path = DATA / "download_failures_after_recovery.json"
        out_path.write_text(json.dumps(still_failing, indent=2))
        print(f"still-failing IDs logged to {out_path}")

    return 0 if total_on_disk >= 95 else 1


if __name__ == "__main__":
    sys.exit(main())
