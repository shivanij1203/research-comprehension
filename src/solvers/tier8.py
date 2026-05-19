"""Tier 8 — quantitative computation.

SUM, AVG, COUNT, correlation. Examples:
  - "Sum the parameter counts of all transformer-based models" → SUM WHERE family='transformer'
  - "Correlation between dataset size and accuracy"             → Pearson on metric values
  - "Average number of datasets per paper"                      → AVG over GROUP BY
"""

from __future__ import annotations

import re
import sqlite3
import statistics
from typing import Any

from .base import SolverContext, SolverResult


def _detect_aggregate(q: str) -> str:
    q_lower = q.lower()
    if "correlation" in q_lower or "correlate" in q_lower:
        return "correlation"
    if "sum" in q_lower or "total" in q_lower:
        return "sum"
    if "median" in q_lower:
        return "median"
    if "average" in q_lower or "mean " in q_lower or " avg" in q_lower:
        return "avg"
    # Check max/min BEFORE count, since "parameter count" contains "count"
    # but the actual aggregation may be max/min/etc.
    if "maximum" in q_lower or "max " in q_lower or "highest" in q_lower or "largest" in q_lower:
        return "max"
    if "minimum" in q_lower or "min " in q_lower or "lowest" in q_lower or "smallest" in q_lower:
        return "min"
    if "how many" in q_lower:
        return "count"
    if "count" in q_lower:
        # Disambiguate: "X count" as a metric noun phrase is NOT aggregation
        if any(p in q_lower for p in (" count of ", " count is ", "count across")):
            return "count"
        return "count"
    return "count"  # safe default


def _detect_target(q: str) -> str:
    q_lower = q.lower()
    if "param" in q_lower:
        return "params_millions"
    if "accuracy" in q_lower or "f1" in q_lower or "precision" in q_lower or "recall" in q_lower:
        return "metric_value"
    if "citation" in q_lower:
        return "citation_count"
    if "year" in q_lower:
        return "year"
    if "dataset" in q_lower:
        return "datasets"
    return "papers"


def _detect_arch_filter(q: str) -> str | None:
    """If question mentions architecture family, return SQL LIKE pattern."""
    q_lower = q.lower()
    if "transformer" in q_lower or "vit" in q_lower:
        return "%transformer%"  # also matches 'vision transformer'
    if "cnn" in q_lower:
        return "%cnn%"
    if "rnn" in q_lower or "lstm" in q_lower:
        return "%rnn%"  # caller may need a separate match for LSTM
    return None


def _pearson(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 3 or len(xs) != len(ys):
        return None
    try:
        return statistics.correlation(xs, ys)
    except (statistics.StatisticsError, ValueError):
        return None


def solve(question: str, ctx: SolverContext) -> SolverResult:
    conn = ctx.conn()
    agg = _detect_aggregate(question)
    target = _detect_target(question)
    arch_filter = _detect_arch_filter(question)

    if agg == "correlation":
        # Currently support: dataset count vs accuracy mean per paper
        rows = conn.execute("""
            SELECT p.id,
                   (SELECT COUNT(*) FROM datasets WHERE paper_id = p.id) AS n_ds,
                   (SELECT AVG(value) FROM metrics WHERE paper_id = p.id AND metric_name LIKE '%accur%') AS avg_acc
            FROM papers p
        """).fetchall()
        xs = [r[1] for r in rows if r[1] is not None and r[2] is not None]
        ys = [r[2] for r in rows if r[1] is not None and r[2] is not None]
        corr = _pearson(xs, ys)
        text = (
            f"Pearson correlation between dataset count and mean accuracy: "
            f"{corr:.3f} (n={len(xs)})" if corr is not None
            else "Insufficient data for correlation."
        )
        conn.close()
        return SolverResult(
            text=text,
            evidence=[{"n": len(xs), "correlation": corr}],
            confidence=0.85 if corr is not None else 0.4,
            tier="T8",
        )

    if target == "params_millions":
        sql = "SELECT params_millions FROM architectures WHERE params_millions IS NOT NULL"
        params: tuple = ()
        if arch_filter:
            sql += " AND LOWER(family) LIKE ?"
            params = (arch_filter,)
        rows = conn.execute(sql, params).fetchall()
        values = [r[0] for r in rows]
        if not values:
            conn.close()
            return SolverResult(
                text=f"No architectures matched filter='{arch_filter}'.",
                confidence=0.4, tier="T8",
            )
        result = _aggregate(agg, values)
        text = f"{agg} of params_millions ({arch_filter or 'all'}, n={len(values)}): {result:.2f}M"
        conn.close()
        return SolverResult(
            text=text, evidence=[{"agg": agg, "n": len(values), "value": result}],
            confidence=0.9, tier="T8",
        )

    if target == "metric_value":
        sql = "SELECT value FROM metrics WHERE value IS NOT NULL"
        rows = conn.execute(sql).fetchall()
        values = [r[0] for r in rows]
        if not values:
            conn.close()
            return SolverResult(text="No metric values in DB.", confidence=0.3, tier="T8")
        result = _aggregate(agg, values)
        text = f"{agg} of all metric values (n={len(values)}): {result:.4f}"
        conn.close()
        return SolverResult(
            text=text, evidence=[{"agg": agg, "n": len(values), "value": result}],
            confidence=0.85, tier="T8",
        )

    if target == "citation_count":
        sql = "SELECT citation_count FROM papers WHERE citation_count IS NOT NULL"
        rows = conn.execute(sql).fetchall()
        values = [r[0] for r in rows]
        result = _aggregate(agg, values)
        conn.close()
        return SolverResult(
            text=f"{agg} citation count across corpus (n={len(values)}): {result}",
            evidence=[{"agg": agg, "n": len(values), "value": result}],
            confidence=0.95, tier="T8",
        )

    if target == "datasets":
        # Count datasets per paper, aggregate
        sql = "SELECT paper_id, COUNT(*) FROM datasets GROUP BY paper_id"
        rows = conn.execute(sql).fetchall()
        values = [r[1] for r in rows]
        result = _aggregate(agg, values) if values else 0
        conn.close()
        return SolverResult(
            text=f"{agg} datasets per paper (n={len(values)}): {result:.1f}",
            evidence=[{"agg": agg, "n": len(values), "value": result}],
            confidence=0.9, tier="T8",
        )

    # Default: count papers
    sql = "SELECT COUNT(*) FROM papers"
    n = conn.execute(sql).fetchone()[0]
    conn.close()
    return SolverResult(
        text=f"Total papers in corpus: {n}",
        evidence=[{"agg": "count", "value": n}],
        confidence=0.95, tier="T8",
    )


def _aggregate(agg: str, values: list[float]) -> float:
    if not values:
        return 0.0
    if agg == "sum":
        return sum(values)
    if agg == "avg":
        return sum(values) / len(values)
    if agg == "median":
        return statistics.median(values)
    if agg == "min":
        return min(values)
    if agg == "max":
        return max(values)
    if agg == "count":
        return len(values)
    return sum(values) / len(values)
