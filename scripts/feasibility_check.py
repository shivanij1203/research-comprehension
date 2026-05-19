"""Day 0 feasibility check for FER topic.

Uses OpenAlex (https://api.openalex.org) — free, no rate limit, comprehensive.
Cross-checks with Semantic Scholar where useful.

Decision rule:
  - >= 120 candidates with citation_count >= 100 AND open-access PDF → GO
  - 80-119 candidates → MARGINAL
  - < 80 candidates → NO-GO, pivot topic
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import requests

OPENALEX_BASE = "https://api.openalex.org/works"
# Polite pool: include email for faster, more reliable service
EMAIL = "shivanijagannatham@gmail.com"

# OpenAlex concept IDs for FER-related topics (curated):
# C2776401178 = Facial expression recognition
# C2780451532 = Affective computing
# C2778757176 = Emotion recognition
# C124504099  = Facial expression
CONCEPT_IDS = ["C2776401178", "C2780451532", "C2778757176"]

MIN_CITATIONS = 100
MIN_YEAR = 2010
MAX_PER_PAGE = 200


def fetch_by_concept(concept_id: str, max_pages: int = 5) -> list[dict[str, Any]]:
    """Fetch top-cited papers tagged with a concept."""
    out: list[dict[str, Any]] = []
    cursor = "*"
    page = 0
    while page < max_pages:
        params = {
            "filter": f"concepts.id:{concept_id},cited_by_count:>{MIN_CITATIONS - 1},from_publication_date:{MIN_YEAR}-01-01",
            "per-page": MAX_PER_PAGE,
            "sort": "cited_by_count:desc",
            "cursor": cursor,
            "mailto": EMAIL,
        }
        try:
            r = requests.get(OPENALEX_BASE, params=params, timeout=30)
            r.raise_for_status()
        except requests.RequestException as e:
            print(f"  request failed: {e}")
            break
        data = r.json()
        results = data.get("results", [])
        if not results:
            break
        out.extend(results)
        next_cursor = data.get("meta", {}).get("next_cursor")
        if not next_cursor or next_cursor == cursor:
            break
        cursor = next_cursor
        page += 1
        time.sleep(0.3)  # be polite
    return out


def fetch_by_keyword(keyword: str, max_pages: int = 3) -> list[dict[str, Any]]:
    """Fetch by title/abstract search as fallback."""
    out: list[dict[str, Any]] = []
    cursor = "*"
    page = 0
    while page < max_pages:
        params = {
            "search": keyword,
            "filter": f"cited_by_count:>{MIN_CITATIONS - 1},from_publication_date:{MIN_YEAR}-01-01",
            "per-page": MAX_PER_PAGE,
            "cursor": cursor,
            "mailto": EMAIL,
        }
        try:
            r = requests.get(OPENALEX_BASE, params=params, timeout=30)
            r.raise_for_status()
        except requests.RequestException as e:
            print(f"  request failed: {e}")
            break
        data = r.json()
        results = data.get("results", [])
        if not results:
            break
        out.extend(results)
        next_cursor = data.get("meta", {}).get("next_cursor")
        if not next_cursor or next_cursor == cursor:
            break
        cursor = next_cursor
        page += 1
        time.sleep(0.3)
    return out


def is_relevant(paper: dict[str, Any]) -> bool:
    """Filter false positives by checking title + abstract."""
    title = (paper.get("title") or "").lower()
    abs_inv = paper.get("abstract_inverted_index") or {}
    # OpenAlex stores abstracts inverted; flatten just enough to match
    abs_words = " ".join(abs_inv.keys()).lower() if abs_inv else ""
    blob = title + " " + abs_words
    relevant_terms = [
        "facial expression",
        "facial action",
        "emotion recognition",
        "affect recognition",
        "facial affect",
        "emotion classification",
        "expression classification",
        "au detection",  # action unit detection
    ]
    return any(t in blob for t in relevant_terms)


def has_oa_pdf(paper: dict[str, Any]) -> bool:
    """Check whether an open-access PDF URL is available."""
    oa = paper.get("open_access") or {}
    if oa.get("oa_url"):
        return True
    # Also check primary location
    primary = paper.get("primary_location") or {}
    if primary.get("pdf_url"):
        return True
    # Best OA location
    best_oa = paper.get("best_oa_location") or {}
    if best_oa.get("pdf_url"):
        return True
    return False


def get_pdf_url(paper: dict[str, Any]) -> str | None:
    oa = paper.get("open_access") or {}
    if oa.get("oa_url"):
        return oa["oa_url"]
    best_oa = paper.get("best_oa_location") or {}
    if best_oa.get("pdf_url"):
        return best_oa["pdf_url"]
    primary = paper.get("primary_location") or {}
    if primary.get("pdf_url"):
        return primary["pdf_url"]
    return None


def normalize(paper: dict[str, Any]) -> dict[str, Any]:
    authors = []
    for a in paper.get("authorships", []) or []:
        author = a.get("author") or {}
        if author.get("display_name"):
            authors.append(author["display_name"])
    venue_obj = (paper.get("primary_location") or {}).get("source") or {}
    return {
        "id": paper.get("id"),
        "doi": paper.get("doi"),
        "title": paper.get("title"),
        "year": paper.get("publication_year"),
        "venue": venue_obj.get("display_name"),
        "authors": authors,
        "citation_count": paper.get("cited_by_count", 0),
        "pdf_url": get_pdf_url(paper),
        "has_oa_pdf": has_oa_pdf(paper),
        "concepts": [c.get("display_name") for c in paper.get("concepts", []) or [] if c.get("score", 0) > 0.3],
    }


def main() -> int:
    out_dir = Path(__file__).resolve().parent.parent / "data"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"OpenAlex polite pool: {EMAIL}\n")

    all_papers: dict[str, dict[str, Any]] = {}

    # Strategy 1: by concept ID (most precise)
    for cid in CONCEPT_IDS:
        print(f"querying concept {cid}")
        results = fetch_by_concept(cid, max_pages=4)
        print(f"  got {len(results)} results")
        for p in results:
            pid = p.get("id")
            if pid and pid not in all_papers:
                all_papers[pid] = p

    # Strategy 2: by keyword (catches papers that aren't concept-tagged)
    keywords = [
        "facial expression recognition",
        "facial action unit detection",
        "facial expression classification",
    ]
    for kw in keywords:
        print(f"querying keyword: {kw!r}")
        results = fetch_by_keyword(kw, max_pages=2)
        print(f"  got {len(results)} results")
        for p in results:
            pid = p.get("id")
            if pid and pid not in all_papers:
                all_papers[pid] = p

    print(f"\ntotal unique papers gathered: {len(all_papers)}")

    # Filter for relevance
    relevant = [p for p in all_papers.values() if is_relevant(p)]
    print(f"after relevance filter: {len(relevant)}")

    # Sort by citations
    relevant.sort(key=lambda p: p.get("cited_by_count", 0), reverse=True)

    # PDF availability
    with_pdf = [p for p in relevant if has_oa_pdf(p)]
    print(f"with open-access PDF: {len(with_pdf)}")

    top120 = relevant[:120]
    top120_with_pdf = [p for p in top120 if has_oa_pdf(p)]
    print(f"of top 120: {len(top120_with_pdf)} have open-access PDF")

    # Year distribution of top 120
    year_dist: dict[int, int] = {}
    for p in top120:
        y = p.get("publication_year") or 0
        year_dist[y] = year_dist.get(y, 0) + 1
    print("\nyear distribution of top 120:")
    for y in sorted(year_dist):
        print(f"  {y}: {year_dist[y]}")

    if top120:
        counts = [p.get("cited_by_count", 0) for p in top120]
        print(f"\ncitation counts (top 120): max={counts[0]}, median={counts[len(counts)//2]}, min={counts[-1]}")

    # Top 15 sample
    print("\ntop 15 by citations:")
    for i, p in enumerate(relevant[:15], 1):
        title = (p.get("title") or "")[:75]
        cc = p.get("cited_by_count", 0)
        year = p.get("publication_year") or "?"
        pdf = "PDF" if has_oa_pdf(p) else "---"
        print(f"  {i:2}. [{cc:>5}] [{year}] [{pdf}] {title}")

    # Decision
    print("\n" + "=" * 60)
    n_relevant = len(relevant)
    n_top_pdf = len(top120_with_pdf)
    print(f"DECISION CRITERIA:")
    print(f"  relevant papers with citations >= {MIN_CITATIONS}: {n_relevant}")
    print(f"  of top 120, with open-access PDF: {n_top_pdf}")

    if n_relevant >= 120 and n_top_pdf >= 100:
        verdict = "GO ✓ — FER topic is feasible"
    elif n_relevant >= 100 and n_top_pdf >= 80:
        verdict = "MARGINAL-GO — workable, will need to source 10-20 PDFs from arXiv/author pages"
    elif n_relevant >= 80:
        verdict = "MARGINAL — broaden queries or include action-unit-detection more aggressively"
    else:
        verdict = "NO-GO — pivot topic before sunk cost"
    print(f"  VERDICT: {verdict}")
    print("=" * 60)

    # Save normalized candidates for next step (corpus assembly)
    normalized = [normalize(p) for p in relevant]
    out_file = out_dir / "feasibility_candidates.json"
    out_file.write_text(json.dumps(normalized, indent=2))
    print(f"\nsaved {len(normalized)} candidates to {out_file}")
    print(f"top 120 with PDFs: {len([n for n in normalized[:120] if n['has_oa_pdf']])}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
