"""Tier 3 — comparative / contradiction.

Find papers that disagree on the same benchmark+metric. Self-join on
metrics table grouped by (dataset, metric_name); flag when value spread > 0.05.

This is a key originality move: contradiction is a FIRST-CLASS OUTPUT,
not just retrieved text. Other approaches return one consensus answer;
ours surfaces the disagreement explicitly.
"""

from __future__ import annotations

import re
import sqlite3

from .base import SolverContext, SolverResult


def _is_sota_question(q: str) -> bool:
    return bool(re.search(r"\bsota\b|state[- ]of[- ]the[- ]art|claim.*best|claim.*highest", q, re.I))


def _extract_benchmark(q: str) -> str | None:
    """Pull a likely benchmark name out of the question."""
    candidates = re.findall(
        r"\b(fer-?2013|affectnet|raf-?db|ck\+?|ck-plus|jaffe|kdef|sfew|"
        r"oulu-?casia|mmi|disfa|bp4d|aff-wild2?|emotionet|expw|caer)\b",
        q, re.I,
    )
    return candidates[0].lower() if candidates else None


def _find_contradictions(conn: sqlite3.Connection, benchmark: str | None) -> list[dict]:
    """Find datasets+metrics where corpus papers report disagreeing values."""
    where = ""
    params: tuple = ()
    if benchmark:
        where = "AND LOWER(dataset) LIKE ?"
        params = (f"%{benchmark}%",)

    sql = f"""
        SELECT m.dataset, m.metric_name,
               GROUP_CONCAT(p.id || '|' || COALESCE(p.year,'?') || '|' || ROUND(m.value, 3)),
               MIN(m.value), MAX(m.value), COUNT(*)
        FROM metrics m
        JOIN papers p ON m.paper_id = p.id
        WHERE m.value IS NOT NULL
          AND m.dataset IS NOT NULL AND m.metric_name IS NOT NULL
          {where}
        GROUP BY LOWER(m.dataset), LOWER(m.metric_name)
        HAVING COUNT(*) >= 2 AND (MAX(m.value) - MIN(m.value)) > 0.05
        ORDER BY (MAX(m.value) - MIN(m.value)) DESC
        LIMIT 20
    """
    rows = conn.execute(sql, params).fetchall()
    return [
        {
            "dataset": r[0], "metric": r[1],
            "papers": r[2], "min": r[3], "max": r[4], "count": r[5],
        }
        for r in rows
    ]


def solve(question: str, ctx: SolverContext) -> SolverResult:
    conn = ctx.conn()
    benchmark = _extract_benchmark(question)
    contras = _find_contradictions(conn, benchmark)

    if not contras:
        conn.close()
        return SolverResult(
            text="No contradictions found in the corpus for this query.",
            confidence=0.7, tier="T3",
        )

    paper_ids: set[str] = set()
    lines = []
    for c in contras[:5]:
        spread = c["max"] - c["min"]
        lines.append(
            f"\n**{c['dataset']} / {c['metric']}** "
            f"({c['count']} papers, spread {spread:.3f}, range {c['min']:.3f} → {c['max']:.3f}):"
        )
        for entry in (c["papers"] or "").split(","):
            parts = entry.split("|")
            if len(parts) == 3:
                pid, year, val = parts
                paper_ids.add(pid)
                lines.append(f"  - {pid} ({year}): {val}")

    text = (
        f"Found {len(contras)} contradiction cluster{'s' if len(contras) != 1 else ''} in the corpus."
        + "\n".join(lines)
    )

    conn.close()
    return SolverResult(
        text=text,
        paper_ids=sorted(paper_ids),
        evidence=[{"contradiction": c} for c in contras],
        confidence=0.85,
        tier="T3",
    )
