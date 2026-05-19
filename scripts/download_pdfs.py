"""Download PDFs for the 100-paper corpus.

Strategy:
  1. Try the OpenAlex-provided pdf_url
  2. Fall back to arXiv if DOI looks arXiv-shaped
  3. Verify the file is actually a PDF (magic bytes), not an HTML redirect
  4. Skip papers already downloaded (resumable)
  5. Log failures to data/download_failures.json for manual recovery

Idempotent — safe to re-run.
"""

from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path
from urllib.parse import urlparse

import requests

DATA = Path(__file__).resolve().parent.parent / "data"
PDF_DIR = DATA / "pdfs"
PDF_DIR.mkdir(parents=True, exist_ok=True)

USER_AGENT = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
TIMEOUT = 30
MAX_SIZE_MB = 30
PDF_MAGIC = b"%PDF-"


def is_pdf(content: bytes) -> bool:
    """Check magic bytes — guards against HTML pages returned with PDF URLs."""
    return content[:5] == PDF_MAGIC


def is_arxiv_doi(doi: str) -> str | None:
    """If DOI is arXiv-shaped, return the arXiv ID."""
    if not doi:
        return None
    m = re.search(r"arxiv\.\d{4}\.\d{4,5}", doi.lower())
    if m:
        return m.group(0).replace("arxiv.", "")
    # Also: 10.48550/arxiv.YYYY.NNNNN
    m = re.search(r"arxiv[/.](\d{4}\.\d{4,5})", doi.lower())
    if m:
        return m.group(1)
    return None


def try_arxiv(doi: str) -> str | None:
    arxiv_id = is_arxiv_doi(doi)
    if arxiv_id:
        return f"https://arxiv.org/pdf/{arxiv_id}.pdf"
    return None


def download_one(url: str) -> tuple[bytes | None, str]:
    """Download a URL, return (content, error_msg). content is None on failure."""
    try:
        headers = {"User-Agent": USER_AGENT, "Accept": "application/pdf,*/*"}
        r = requests.get(url, headers=headers, timeout=TIMEOUT, allow_redirects=True, stream=True)
        if r.status_code != 200:
            return None, f"HTTP {r.status_code}"
        content_length = int(r.headers.get("content-length") or 0)
        if content_length and content_length > MAX_SIZE_MB * 1024 * 1024:
            return None, f"too large: {content_length / 1e6:.1f}MB"
        chunks = []
        total = 0
        for chunk in r.iter_content(chunk_size=64 * 1024):
            chunks.append(chunk)
            total += len(chunk)
            if total > MAX_SIZE_MB * 1024 * 1024:
                return None, f"streamed too large: {total / 1e6:.1f}MB"
        content = b"".join(chunks)
        if not is_pdf(content):
            preview = content[:200].decode("utf-8", errors="ignore")
            if "<html" in preview.lower():
                return None, "HTML returned (paywall or redirect)"
            return None, f"not a PDF (magic: {content[:8]!r})"
        return content, ""
    except requests.RequestException as e:
        return None, f"request error: {type(e).__name__}: {e}"


def main() -> int:
    records = json.loads((DATA / "manifest_full.json").read_text())
    print(f"loaded {len(records)} records")

    failures: list[dict] = []
    success = 0
    cached = 0
    failed = 0

    for i, rec in enumerate(records, 1):
        pid = rec["id"]
        out_path = PDF_DIR / f"{pid}.pdf"
        if out_path.exists() and out_path.stat().st_size > 1024:
            cached += 1
            continue

        title = (rec.get("title") or "")[:60]
        urls_to_try = []
        if rec.get("pdf_url"):
            urls_to_try.append(("openalex", rec["pdf_url"]))
        arxiv_url = try_arxiv(rec.get("doi") or "")
        if arxiv_url and arxiv_url not in [u for _, u in urls_to_try]:
            urls_to_try.append(("arxiv", arxiv_url))

        if not urls_to_try:
            failures.append({"id": pid, "title": title, "reason": "no URL available"})
            failed += 1
            print(f"  [{i:>3}/100] FAIL {pid}: no URL")
            continue

        downloaded = False
        last_error = ""
        for source, url in urls_to_try:
            content, err = download_one(url)
            if content is not None:
                out_path.write_bytes(content)
                size_kb = len(content) / 1024
                print(f"  [{i:>3}/100] OK   {pid} ({source}, {size_kb:.0f}KB) {title}")
                downloaded = True
                success += 1
                break
            last_error = f"{source}: {err}"

        if not downloaded:
            failures.append({
                "id": pid, "title": title,
                "reason": last_error,
                "tried_urls": [u for _, u in urls_to_try],
                "doi": rec.get("doi"),
            })
            failed += 1
            print(f"  [{i:>3}/100] FAIL {pid}: {last_error} | {title}")

        # Be polite — small delay between requests
        time.sleep(0.5)

    print()
    print(f"summary: {success} downloaded, {cached} cached, {failed} failed")
    print(f"total successful PDFs on disk: {success + cached} / 100")

    if failures:
        fail_path = DATA / "download_failures.json"
        fail_path.write_text(json.dumps(failures, indent=2))
        print(f"failures logged to {fail_path}")

    return 0 if (success + cached) >= 95 else 1  # 95% threshold


if __name__ == "__main__":
    sys.exit(main())
