"""Tier 4 — temporal / evolution.

Group facts by year, compute trends. Examples:
  - "How has parameter count grown 2015 → 2022?"  → AVG(params_millions) GROUP BY year
  - "SOTA in 2018 vs 2024 on FER2013"              → MAX(value) WHERE year IN (...)
  - "Trace transformer adoption chronologically"   → COUNT papers using ViT/transformer per year
"""

from __future__ import annotations

import re
import sqlite3

from .base import SolverContext, SolverResult


def _detect_year_range(q: str) -> tuple[int | None, int | None]:
    """Pull explicit year range from the question if any."""
    years = re.findall(r"\b(20[0-2][0-9])\b", q)
    if len(years) >= 2:
        return int(years[0]), int(years[-1])
    if len(years) == 1:
        return int(years[0]), int(years[0])
    return None, None


def _detect_quantity(q: str) -> str:
    """What metric to track over time."""
    q_lower = q.lower()
    if "param" in q_lower or "model size" in q_lower:
        return "params"
    if "architecture" in q_lower or "transform" in q_lower or "vit" in q_lower or "cnn" in q_lower or "rnn" in q_lower or "gan" in q_lower:
        return "architecture_family"
    if "attention" in q_lower:
        return "methodology_choice"
    if "accuracy" in q_lower or "f1" in q_lower or "score" in q_lower or "performance" in q_lower:
        return "accuracy"
    if "dataset" in q_lower:
        return "datasets"
    if "evolve" in q_lower or "evolution" in q_lower or "trace" in q_lower or "chronological" in q_lower:
        return "architecture_family"  # default for evolution questions
    return "general"


def solve(question: str, ctx: SolverContext) -> SolverResult:
    conn = ctx.conn()
    year_lo, year_hi = _detect_year_range(question)
    quantity = _detect_quantity(question)

    where_year = ""
    params: tuple = ()
    if year_lo and year_hi:
        where_year = "AND p.year BETWEEN ? AND ?"
        params = (year_lo, year_hi)

    text_parts: list[str] = []
    paper_ids: set[str] = set()
    evidence: list[dict] = []

    if quantity == "params":
        sql = f"""
            SELECT p.year,
                   COUNT(*) AS n,
                   ROUND(AVG(a.params_millions), 2) AS avg_params,
                   ROUND(MAX(a.params_millions), 2) AS max_params,
                   ROUND(MIN(a.params_millions), 2) AS min_params
            FROM architectures a JOIN papers p ON a.paper_id = p.id
            WHERE a.params_millions IS NOT NULL {where_year}
            GROUP BY p.year ORDER BY p.year
        """
        rows = conn.execute(sql, params).fetchall()
        text_parts.append(f"Parameter count by year (M = millions):")
        for r in rows:
            text_parts.append(f"  {r[0]}: avg={r[2]}M, range={r[4]}M-{r[3]}M (n={r[1]})")
            evidence.append({"year": r[0], "avg": r[2], "min": r[4], "max": r[3], "n": r[1]})

    elif quantity == "architecture_family":
        sql = f"""
            SELECT p.year, a.family, COUNT(DISTINCT a.paper_id) AS n
            FROM architectures a JOIN papers p ON a.paper_id = p.id
            WHERE a.family IS NOT NULL {where_year}
            GROUP BY p.year, LOWER(a.family) ORDER BY p.year, n DESC
        """
        rows = conn.execute(sql, params).fetchall()
        text_parts.append(f"Architecture family adoption by year:")
        for r in rows:
            text_parts.append(f"  {r[0]} {r[1]}: {r[2]} paper{'s' if r[2] != 1 else ''}")
            evidence.append({"year": r[0], "family": r[1], "count": r[2]})

    elif quantity == "methodology_choice":
        # Track methodology choices over time (e.g., attention)
        keywords = ["attention", "augmentation", "alignment", "transformer"]
        target = next((k for k in keywords if k in question.lower()), "attention")
        sql = f"""
            SELECT p.year, COUNT(DISTINCT m.paper_id) AS n
            FROM methodology m JOIN papers p ON m.paper_id = p.id
            WHERE LOWER(m.choice_name) LIKE ? OR LOWER(m.choice_value) LIKE ?
            {where_year}
            GROUP BY p.year ORDER BY p.year
        """
        rows = conn.execute(sql, (f"%{target}%", f"%{target}%") + params).fetchall()
        text_parts.append(f"Adoption of '{target}' over time:")
        for r in rows:
            text_parts.append(f"  {r[0]}: {r[1]} paper{'s' if r[1] != 1 else ''}")
            evidence.append({"year": r[0], "count": r[1], "topic": target})

    elif quantity == "datasets":
        sql = f"""
            SELECT p.year, d.dataset_name, COUNT(*) AS n
            FROM datasets d JOIN papers p ON d.paper_id = p.id
            WHERE d.dataset_name IS NOT NULL {where_year}
            GROUP BY p.year, LOWER(d.dataset_name)
            HAVING n >= 1 ORDER BY p.year, n DESC
        """
        rows = conn.execute(sql, params).fetchall()
        text_parts.append("Dataset usage by year (top per year):")
        # Show top-3 per year
        from collections import defaultdict
        by_year: dict[int, list] = defaultdict(list)
        for r in rows:
            by_year[r[0]].append((r[1], r[2]))
        for year in sorted(by_year):
            top3 = by_year[year][:3]
            txt = ", ".join(f"{ds}({n})" for ds, n in top3)
            text_parts.append(f"  {year}: {txt}")
            evidence.append({"year": year, "top_datasets": [{"name": n, "count": c} for n, c in top3]})

    else:  # general — survey of activity per year
        sql = f"""
            SELECT p.year, COUNT(DISTINCT p.id) AS n_papers,
                   ROUND(AVG(p.citation_count), 1) AS avg_cites
            FROM papers p WHERE 1=1 {where_year.replace('p.year', 'p.year')}
            GROUP BY p.year ORDER BY p.year
        """
        rows = conn.execute(sql, params).fetchall()
        text_parts.append("Corpus activity by year:")
        for r in rows:
            text_parts.append(f"  {r[0]}: {r[1]} papers, avg {r[2]} citations")
            evidence.append({"year": r[0], "n_papers": r[1], "avg_cites": r[2]})

    # Pull associated paper IDs
    if year_lo and year_hi:
        pid_rows = conn.execute(
            "SELECT id FROM papers WHERE year BETWEEN ? AND ?",
            (year_lo, year_hi),
        ).fetchall()
        paper_ids.update(r[0] for r in pid_rows)

    conn.close()
    return SolverResult(
        text="\n".join(text_parts) if text_parts else "No temporal data found.",
        paper_ids=sorted(paper_ids),
        evidence=evidence,
        confidence=0.85 if evidence else 0.3,
        tier="T4",
    )
