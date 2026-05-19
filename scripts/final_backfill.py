"""Final corpus backfill — re-query OpenAlex with citation_count >= 50
to find mid-tier FER papers we missed in the initial pass.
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
TARGET = 100
MIN_TITLE_RATIO = 0.30


STRONG_POSITIVE = [
    r"facial expression recognition", r"facial action unit", r"facial affect",
    r"facial expression analysis", r"facial micro[- ]?expression",
    r"face emotion", r"affectnet", r"\bfer\d{4}", r"action unit detection",
    r"facial expression classification", r"facial emotion recognition",
]
EXCLUDE_TERMS = [
    r"\beeg\b", r"\belectroencephalogra", r"\bphysiological signal",
    r"\bspeech emotion\b", r"\bvocal\b", r"\bbodily\b", r"\bbody expression",
]


def is_strict_fer(title: str) -> bool:
    title_l = (title or "").lower()
    if any(re.search(p, title_l) for p in EXCLUDE_TERMS):
        return False
    if any(re.search(p, title_l) for p in STRONG_POSITIVE):
        return True
    if "facial" in title_l and ("expression" in title_l or "emotion" in title_l):
        return True
    return False


def normalize(s: str) -> str:
    s = s.lower()
    s = re.sub(r"[^a-z0-9 ]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def title_overlap(expected: str, page: str) -> float:
    e = set(normalize(expected).split())
    p = set(normalize(page[:3000]).split())
    return len(e & p) / len(e) if e else 0.0


def is_pdf(c: bytes) -> bool:
    return c[:5] == b"%PDF-"


def fetch(url: str, timeout: int = 20) -> bytes | None:
    try:
        r = requests.get(
            url, headers={"User-Agent": "Mozilla/5.0", "Accept": "application/pdf,*/*"},
            timeout=timeout, allow_redirects=True, stream=True,
        )
        if r.status_code != 200:
            return None
        chunks, total = [], 0
        for chunk in r.iter_content(chunk_size=64 * 1024):
            chunks.append(chunk)
            total += len(chunk)
            if total > 30 * 1024 * 1024:
                return None
        c = b"".join(chunks)
        return c if is_pdf(c) else None
    except requests.RequestException:
        return None


def first_page(c: bytes) -> str:
    try:
        d = fitz.open(stream=c, filetype="pdf")
        if len(d) == 0:
            return ""
        t = d[0].get_text()
        d.close()
        return t
    except Exception:
        return ""


def fetch_oa_candidates(min_cite: int, target_pool: int = 400) -> list[dict]:
    """Hit OpenAlex broadly for strict-FER papers with citation >= min_cite."""
    out: dict[str, dict] = {}
    queries = [
        "facial expression recognition",
        "facial action unit detection",
        "facial micro-expression",
        "facial emotion classification",
        "facial affect detection",
    ]
    for q in queries:
        cursor = "*"
        for page in range(3):
            params = {
                "search": q,
                "filter": f"cited_by_count:>{min_cite - 1},from_publication_date:2010-01-01",
                "per-page": 200, "cursor": cursor, "mailto": EMAIL,
                "sort": "cited_by_count:desc",
            }
            try:
                r = requests.get("https://api.openalex.org/works", params=params, timeout=30)
                if r.status_code != 200:
                    break
                data = r.json()
            except requests.RequestException:
                break
            for p in data.get("results", []):
                pid = p.get("id")
                if pid and pid not in out:
                    out[pid] = p
            next_c = data.get("meta", {}).get("next_cursor")
            if not next_c or next_c == cursor or len(out) >= target_pool:
                break
            cursor = next_c
            time.sleep(0.3)
        if len(out) >= target_pool:
            break
    return list(out.values())


def get_pdf_url(p: dict) -> str | None:
    oa = p.get("open_access") or {}
    if oa.get("oa_url"):
        return oa["oa_url"]
    best = p.get("best_oa_location") or {}
    if best.get("pdf_url"):
        return best["pdf_url"]
    primary = p.get("primary_location") or {}
    if primary.get("pdf_url"):
        return primary["pdf_url"]
    for loc in (p.get("locations") or []):
        if loc.get("pdf_url"):
            return loc["pdf_url"]
    return None


def main() -> int:
    valid_ids = {p.stem for p in PDF_DIR.glob("*.pdf") if p.stat().st_size > 1024}
    manifest = json.loads((DATA / "manifest_full.json").read_text())
    existing_titles = {
        normalize(r.get("title") or "") for r in manifest if r["id"] in valid_ids
    }
    content_hashes = {
        hashlib.md5(p.read_bytes()).hexdigest()
        for p in PDF_DIR.glob("*.pdf") if p.stat().st_size > 1024
    }
    print(f"current: {len(valid_ids)} (need {TARGET - len(valid_ids)} more)")

    if len(valid_ids) >= TARGET:
        print("already at target")
        return 0

    print("fetching mid-tier candidates from OpenAlex (citations >= 50)...")
    raw = fetch_oa_candidates(min_cite=50, target_pool=600)
    print(f"got {len(raw)} raw candidates")

    candidates = []
    for p in raw:
        title = p.get("title") or ""
        if not is_strict_fer(title):
            continue
        if normalize(title) in existing_titles:
            continue
        cc = p.get("cited_by_count", 0)
        if cc < 50:
            continue
        candidates.append(p)

    candidates.sort(key=lambda p: p.get("cited_by_count", 0), reverse=True)
    print(f"strict-FER, novel, citations>=50: {len(candidates)}")

    backfilled = []
    for cand in candidates:
        if len(valid_ids) >= TARGET:
            break
        title = cand.get("title", "")
        title_short = title[:55]
        cc = cand.get("cited_by_count", 0)

        # Try multiple URL sources
        urls = []
        if pu := get_pdf_url(cand):
            urls.append(pu)
        # Unpaywall
        doi_raw = (cand.get("doi") or "").lower()
        m = re.search(r"10\.\S+", doi_raw)
        doi = m.group(0) if m else ""
        if doi:
            try:
                r = requests.get(f"https://api.unpaywall.org/v2/{doi}?email={EMAIL}", timeout=10)
                if r.status_code == 200:
                    d = r.json()
                    for loc in (d.get("oa_locations") or []):
                        if loc.get("url_for_pdf"):
                            urls.append(loc["url_for_pdf"])
            except Exception:
                pass

        # Dedupe URLs
        seen: set[str] = set()
        deduped: list[str] = []
        for u in urls:
            if u not in seen:
                seen.add(u)
                deduped.append(u)
        urls = deduped

        downloaded = False
        for url in urls[:4]:
            content = fetch(url)
            if content is None:
                continue
            ratio = title_overlap(title, first_page(content))
            if ratio < MIN_TITLE_RATIO:
                continue
            h = hashlib.md5(content).hexdigest()
            if h in content_hashes:
                continue
            content_hashes.add(h)
            new_id = f"P{hashlib.sha1(cand['id'].encode()).hexdigest()[:10]}"
            (PDF_DIR / f"{new_id}.pdf").write_bytes(content)
            valid_ids.add(new_id)
            authors = []
            for a in (cand.get("authorships") or []):
                au = a.get("author") or {}
                if au.get("display_name"):
                    authors.append(au["display_name"])
            venue_obj = (cand.get("primary_location") or {}).get("source") or {}
            backfilled.append({
                "id": new_id,
                "openalex_id": cand["id"],
                "title": title,
                "doi": cand.get("doi"),
                "year": cand.get("publication_year"),
                "venue": venue_obj.get("display_name"),
                "authors": authors,
                "citation_count": cc,
                "pdf_url": url,
                "has_oa_pdf": True,
            })
            print(f"  +{len(backfilled):>2} [{cc:>4}] {ratio:.2f} | {title_short}  (now {len(valid_ids)}/{TARGET})")
            downloaded = True
            break
        time.sleep(0.2)

    print(f"\nbackfilled {len(backfilled)} via mid-tier requery")
    print(f"final: {len(valid_ids)}")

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
                "id": r["id"], "title": r.get("title") or "",
                "authors": "; ".join(r.get("authors") or []),
                "year": r.get("year") or "", "venue": r.get("venue") or "",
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
    print(f"\nFinal manifest: {len(final)} papers, citations {counts[0]} -> {counts[-1] if counts else '?'}, median {counts[len(counts)//2] if counts else '?'}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
