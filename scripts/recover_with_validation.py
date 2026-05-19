"""Smarter recovery: validates each downloaded PDF against expected title
before accepting it. Tries multiple sources per paper.

For each invalid paper:
  1. Hit Unpaywall — try ALL oa_locations (not just best_oa_location)
  2. Hit Semantic Scholar by DOI (different OA crawl)
  3. arXiv search by title — but only accept if returned PDF title-matches expected
  4. Try OpenAlex's locations[] array

After download, validate first-page text against expected title (overlap >= 0.35).
Reject if mismatched — don't keep wrong PDFs.
"""

from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path
from urllib.parse import quote

import fitz
import requests

DATA = Path(__file__).resolve().parent.parent / "data"
PDF_DIR = DATA / "pdfs"
EMAIL = "shivanijagannatham@gmail.com"
USER_AGENT = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
TIMEOUT = 25
MAX_SIZE_MB = 30
MIN_TITLE_RATIO = 0.35


def normalize(s: str) -> str:
    s = s.lower()
    s = re.sub(r"[^a-z0-9 ]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def title_overlap(expected: str, page_text: str) -> float:
    e_words = set(normalize(expected).split())
    p_words = set(normalize(page_text[:3000]).split())
    if not e_words:
        return 0.0
    return len(e_words & p_words) / len(e_words)


def is_pdf_bytes(content: bytes) -> bool:
    return content[:5] == b"%PDF-"


def first_page_from_bytes(content: bytes) -> str:
    """Extract first page text from PDF bytes (memory-only)."""
    try:
        doc = fitz.open(stream=content, filetype="pdf")
        if len(doc) == 0:
            return ""
        text = doc[0].get_text()
        doc.close()
        return text
    except Exception:
        return ""


def fetch_url(url: str) -> tuple[bytes | None, str]:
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
        if not is_pdf_bytes(content):
            return None, "not PDF"
        return content, ""
    except requests.RequestException as e:
        return None, f"req_err: {type(e).__name__}"


def clean_doi(doi: str) -> str:
    if not doi:
        return ""
    m = re.search(r"10\.\S+", doi)
    return m.group(0) if m else doi


def unpaywall_urls(doi: str) -> list[str]:
    doi_clean = clean_doi(doi)
    if not doi_clean:
        return []
    try:
        r = requests.get(f"https://api.unpaywall.org/v2/{doi_clean}?email={EMAIL}", timeout=15)
        if r.status_code != 200:
            return []
        data = r.json()
    except (requests.RequestException, json.JSONDecodeError):
        return []
    out: list[str] = []
    for loc in (data.get("oa_locations") or []):
        if loc.get("url_for_pdf"):
            out.append(loc["url_for_pdf"])
        if loc.get("url"):
            out.append(loc["url"])
    return out


def semantic_scholar_urls(doi: str) -> list[str]:
    doi_clean = clean_doi(doi)
    if not doi_clean:
        return []
    try:
        r = requests.get(
            f"https://api.semanticscholar.org/graph/v1/paper/DOI:{doi_clean}",
            params={"fields": "openAccessPdf,externalIds"}, timeout=15,
        )
        if r.status_code != 200:
            return []
        data = r.json()
    except (requests.RequestException, json.JSONDecodeError):
        return []
    out = []
    if (data.get("openAccessPdf") or {}).get("url"):
        out.append(data["openAccessPdf"]["url"])
    arxiv_id = (data.get("externalIds") or {}).get("ArXiv")
    if arxiv_id:
        out.append(f"https://arxiv.org/pdf/{arxiv_id}.pdf")
    return out


def arxiv_title_urls(title: str) -> list[str]:
    if not title:
        return []
    q = title.replace('"', "").replace(":", "")[:200]
    try:
        r = requests.get(
            f"https://export.arxiv.org/api/query?search_query=ti:{quote(q)}&max_results=3",
            timeout=15,
        )
        if r.status_code != 200:
            return []
    except requests.RequestException:
        return []
    ids = re.findall(r"<id>https?://arxiv\.org/abs/([^<]+)</id>", r.text)
    return [f"https://arxiv.org/pdf/{aid}.pdf" for aid in ids]


def openalex_locations(openalex_id: str) -> list[str]:
    if not openalex_id:
        return []
    try:
        r = requests.get(f"{openalex_id}", timeout=15)
        if r.status_code != 200:
            return []
        data = r.json()
    except (requests.RequestException, json.JSONDecodeError):
        return []
    out = []
    for loc in (data.get("locations") or []):
        if loc.get("pdf_url"):
            out.append(loc["pdf_url"])
    return out


def try_recover_one(rec: dict) -> tuple[bytes | None, str]:
    """Try every source. Returns (pdf_bytes, source_name) or (None, last_err)."""
    title = rec.get("title") or ""
    doi = rec.get("doi") or ""
    openalex_id = rec.get("openalex_id") or ""
    last_err = "no sources"

    sources = [
        ("unpaywall", lambda: unpaywall_urls(doi)),
        ("openalex_locs", lambda: openalex_locations(openalex_id)),
        ("sem_scholar", lambda: semantic_scholar_urls(doi)),
        ("arxiv_title", lambda: arxiv_title_urls(title)),
    ]

    for source_name, get_urls in sources:
        urls = get_urls()
        for url in urls[:3]:  # try up to 3 URLs per source
            content, err = fetch_url(url)
            if content is None:
                last_err = f"{source_name}: {err}"
                continue
            # Validate title match BEFORE accepting
            page_text = first_page_from_bytes(content)
            ratio = title_overlap(title, page_text)
            if ratio >= MIN_TITLE_RATIO:
                return content, f"{source_name} (ratio={ratio:.2f})"
            last_err = f"{source_name}: title mismatch {ratio:.2f}"
        time.sleep(0.3)

    return None, last_err


def main() -> int:
    invalid = json.loads((DATA / "invalid_pdfs.json").read_text())
    full = {r["id"]: r for r in json.loads((DATA / "manifest_full.json").read_text())}

    print(f"attempting recovery for {len(invalid)} invalid papers\n")

    recovered = 0
    still_failed: list[dict] = []

    for i, entry in enumerate(invalid, 1):
        pid = entry["id"]
        out_path = PDF_DIR / f"{pid}.pdf"
        if out_path.exists() and out_path.stat().st_size > 1024:
            recovered += 1
            continue

        rec = full.get(pid)
        if not rec:
            still_failed.append({"id": pid, "reason": "not in manifest"})
            continue

        title = (rec.get("title") or "")[:55]
        content, source = try_recover_one(rec)
        if content is not None:
            out_path.write_bytes(content)
            print(f"  [{i:>3}/{len(invalid)}] OK   {pid} via {source} | {title}")
            recovered += 1
        else:
            still_failed.append({"id": pid, "title": title, "last_error": source})
            print(f"  [{i:>3}/{len(invalid)}] FAIL {pid}: {source} | {title}")

    print()
    on_disk = sum(1 for p in PDF_DIR.glob("*.pdf") if p.stat().st_size > 1024)
    print(f"recovered: {recovered}/{len(invalid)}")
    print(f"PDFs on disk now: {on_disk}/100")

    if still_failed:
        (DATA / "still_failed.json").write_text(json.dumps(still_failed, indent=2))

    return 0


if __name__ == "__main__":
    sys.exit(main())
