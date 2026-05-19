"""Extended backfill — tries every strict-FER candidate, not just PDF-flagged ones.

The OpenAlex `has_oa_pdf` flag reflects only OpenAlex's own index. Unpaywall
often has OA copies OpenAlex didn't know about. This script extends the pool
to all 309 strict-FER candidates and tries Unpaywall + arXiv on every one.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
import sys
import time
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
MIN_TITLE_RATIO = 0.30  # slightly relaxed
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


def get_urls(rec: dict) -> list[tuple[str, str]]:
    urls: list[tuple[str, str]] = []
    title = rec.get("title") or ""
    doi = clean_doi(rec.get("doi") or "")

    if rec.get("pdf_url"):
        urls.append(("openalex", rec["pdf_url"]))

    if doi:
        try:
            r = requests.get(f"https://api.unpaywall.org/v2/{doi}?email={EMAIL}", timeout=10)
            if r.status_code == 200:
                d = r.json()
                for loc in (d.get("oa_locations") or []):
                    if loc.get("url_for_pdf"):
                        urls.append(("unpaywall_pdf", loc["url_for_pdf"]))
        except Exception:
            pass

    # arXiv title — last resort, validates against title anyway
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
        except Exception:
            pass

    seen, out = set(), []
    for src, u in urls:
        if u not in seen:
            seen.add(u)
            out.append((src, u))
    return out


def existing_hashes() -> set[str]:
    out = set()
    for pdf in PDF_DIR.glob("*.pdf"):
        try:
            out.add(hashlib.md5(pdf.read_bytes()).hexdigest())
        except Exception:
            pass
    return out


def make_id(openalex_id: str | None, title: str) -> str:
    basis = openalex_id or title or ""
    return f"P{hashlib.sha1(basis.encode()).hexdigest()[:10]}"


def main() -> int:
    valid_ids = {p.stem for p in PDF_DIR.glob("*.pdf") if p.stat().st_size > 1024}
    current_manifest = json.loads((DATA / "manifest_full.json").read_text())
    existing_oa_ids = {r.get("openalex_id") for r in current_manifest if r["id"] in valid_ids}

    print(f"current valid PDFs: {len(valid_ids)} (need {TARGET - len(valid_ids)} more)")

    # Use the FULL strict-FER candidate pool — including those without has_oa_pdf
    candidates = json.loads((DATA / "strict_fer_candidates.json").read_text())
    candidates.sort(key=lambda p: p.get("citation_count", 0), reverse=True)

    REJECT_PATTERNS = [
        r"simulation of smiles", r"emla cream", r"mapping the emotional face",
        r"age, gender, and puberty", r"expression intensity, gender",
        r"context-sensitive multimodal emotion recognition from speech",
    ]
    candidates = [
        p for p in candidates
        if not any(re.search(pat, (p.get("title") or "").lower()) for pat in REJECT_PATTERNS)
    ]

    print(f"full candidate pool: {len(candidates)}")

    seen_hashes = existing_hashes()
    backfilled: list[dict] = []
    attempted = 0

    for cand in candidates:
        if len(valid_ids) >= TARGET:
            break
        oa_id = cand.get("id")
        if oa_id in existing_oa_ids:
            continue
        new_id = make_id(oa_id, cand.get("title"))
        if new_id in valid_ids:
            continue

        rec = {
            "id": new_id, "openalex_id": oa_id,
            "title": cand.get("title"), "doi": cand.get("doi"),
            "pdf_url": cand.get("pdf_url"),
        }
        urls = get_urls(rec)
        if not urls:
            continue

        title_short = (cand.get("title") or "")[:55]
        downloaded = False
        for source, url in urls[:5]:
            attempted += 1
            content, err = fetch(url)
            if content is None:
                continue
            ratio = title_overlap(cand.get("title", ""), first_page_text(content))
            if ratio < MIN_TITLE_RATIO:
                continue
            h = hashlib.md5(content).hexdigest()
            if h in seen_hashes:
                continue
            seen_hashes.add(h)
            (PDF_DIR / f"{new_id}.pdf").write_bytes(content)
            authors = [(a.get("author") or {}).get("display_name") for a in (cand.get("authorships") or [])]
            authors = [a for a in authors if a]
            venue_obj = (cand.get("primary_location") or {}).get("source") or {}
            backfilled.append({
                "id": new_id, "openalex_id": oa_id,
                "title": cand.get("title"), "doi": cand.get("doi"),
                "year": cand.get("year"), "venue": venue_obj.get("display_name"),
                "authors": authors, "citation_count": cand.get("citation_count"),
                "pdf_url": cand.get("pdf_url"), "has_oa_pdf": True,
            })
            valid_ids.add(new_id)
            print(f"  +{len(backfilled):>2} [{cand.get('citation_count'):>4}] {source} {ratio:.2f} | {title_short}  (now {len(valid_ids)}/{TARGET})")
            downloaded = True
            break
        time.sleep(0.2)

    print(f"\nbackfilled {len(backfilled)} more papers (after {attempted} url attempts)")
    print(f"final: {len(valid_ids)} papers")

    # Rebuild manifest from valid IDs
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
                "source_url": r.get("openalex_id") or "",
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

    return 0 if len(final) >= 95 else 1


if __name__ == "__main__":
    sys.exit(main())
