"""Tier 8 - quantitative computation.

SUM, AVG, COUNT, correlation, etc. Reads the EAV `facts` table filtered to
source='profile_extractor', via entity types from the reviewed domain
profile. The branches that hit the `papers` table directly (citation_count,
default count) stay unchanged because the migration did not touch papers.

Examples:
  - "Sum the parameter counts of all transformer-based models"
        -> SUM(json_extract(attributes, '$.params_millions'))
           on entity_type='neural_network_architecture' filtered by
           architecture_type LIKE '%transformer%'
  - "Correlation between dataset size and accuracy"
        -> Pearson on per-paper (count of dataset facts, avg of accuracy
           values from evaluation_metric facts)
  - "Average number of datasets per paper"
        -> AVG over COUNT(*) GROUP BY paper_id on entity_type='dataset'

The query dispatch logic (_detect_aggregate / _detect_target /
_detect_arch_filter / _aggregate / _pearson) is pure question
classification with no schema knowledge, so it carries over unchanged
from the legacy solver.

Two invariants applied to every facts-table query:

  SOURCE-INVARIANT: every query filters on source = PROFILE_EXTRACTOR_SOURCE.
    Migrated rows (source='fer_migration') must not contaminate
    profile-side aggregates. Search for SOURCE-INVARIANT across the
    solvers/ tree to confirm consistency once Tier 2/4/5/7 land.

  COERCION-GUARD: every numeric read from the JSON `attributes` blob
    filters NULL and empty string before CAST AS REAL. SQLite's
    CAST('' AS REAL) returns 0.0 silently, which would inflate counts
    and skew averages. The guard makes the cast safe.
"""

from __future__ import annotations

import re
import sqlite3
import statistics
from typing import Any

from .base import SolverContext, SolverResult


# SOURCE-INVARIANT: every facts-table query in this file uses this source.
PROFILE_EXTRACTOR_SOURCE = "profile_extractor"

# Entity-type names from the reviewed FER profile. When this solver gets
# generalized for a second domain (P6 onward), these become inputs from
# the profile rather than constants.
ENTITY_TYPE_DATASET = "dataset"
ENTITY_TYPE_METRIC = "evaluation_metric"
ENTITY_TYPE_ARCHITECTURE = "neural_network_architecture"


# --------------------------------------------------------------------------
# Question classification (unchanged from legacy; no schema knowledge)
# --------------------------------------------------------------------------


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
    if "maximum" in q_lower or "max " in q_lower or "highest" in q_lower or "largest" in q_lower:
        return "max"
    if "minimum" in q_lower or "min " in q_lower or "lowest" in q_lower or "smallest" in q_lower:
        return "min"
    if "how many" in q_lower:
        return "count"
    if "count" in q_lower:
        if any(p in q_lower for p in (" count of ", " count is ", "count across")):
            return "count"
        return "count"
    return "count"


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
    """If the question mentions an architecture family, return a SQL LIKE pattern.

    The legacy solver filtered on the typed `architectures.family` column.
    In the profile schema the same dimension is `architecture_type`. The
    pattern format is similar; the column it targets has moved.

    CNN uses a prefix match (`cnn%`) rather than a substring match
    (`%cnn%`) to avoid admitting hybrid architectures like
    "Transformer with CNN feature fusion", which substring-match would
    wrongly include in the CNN aggregate. The Tier 8 iteration 3 audit
    surfaced this false positive on Q37: a VTFF row tagged as a
    Transformer-with-CNN-features was being counted toward the CNN
    parameter average. With the prefix pattern, "CNN" and
    "CNN with Inception" still match (they start with CNN), and the
    hybrid transformer correctly does not.

    Transformer and RNN keep substring patterns because no false
    positive has surfaced for them on the current corpus. The same
    prefix tightening should apply if a future audit identifies an
    analogous false positive in either filter.
    """
    q_lower = q.lower()
    if "transformer" in q_lower or "vit" in q_lower:
        return "%transformer%"
    if "cnn" in q_lower:
        return "cnn%"
    if "rnn" in q_lower or "lstm" in q_lower:
        return "%rnn%"
    return None


def _pearson(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 3 or len(xs) != len(ys):
        return None
    try:
        return statistics.correlation(xs, ys)
    except (statistics.StatisticsError, ValueError):
        return None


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


# --------------------------------------------------------------------------
# Solver entry point
# --------------------------------------------------------------------------


def solve(question: str, ctx: SolverContext) -> SolverResult:
    conn = ctx.conn()
    agg = _detect_aggregate(question)
    target = _detect_target(question)
    arch_filter = _detect_arch_filter(question)

    if agg == "correlation":
        return _solve_correlation(conn)

    if target == "params_millions":
        return _solve_arch_params(conn, agg, arch_filter)

    if target == "metric_value":
        return _solve_metric_values(conn, agg)

    if target == "citation_count":
        return _solve_citation_count(conn, agg)

    if target == "datasets":
        return _solve_datasets_per_paper(conn, agg)

    # No recognized quantitative target. The question did not name a
    # parameter count, metric value, citation count, dataset count, or a
    # correlation, so Tier 8 has nothing to aggregate. Return low
    # confidence and NO stand-in count: emitting "Total papers in corpus"
    # here is a wrong answer to questions like "median latency", not a
    # low-confidence one. The pipeline confidence floor converts this into
    # a structured limited-evidence response (see qa.py CONFIDENCE_FLOOR).
    conn.close()
    return SolverResult(
        text=(
            "No recognized quantitative attribute in the question. Tier 8 "
            "can aggregate parameter counts, metric values, citation "
            "counts, or dataset counts."
        ),
        evidence=[],
        confidence=0.3, tier="T8",
    )


# --------------------------------------------------------------------------
# Branch implementations
# --------------------------------------------------------------------------


_CORRELATION_SQL = """
SELECT p.id,
       (SELECT COUNT(*) FROM facts
          WHERE paper_id = p.id
            AND source = ?
            AND entity_type = ?) AS n_ds,
       (SELECT AVG(CAST(json_extract(attributes, '$.value') AS REAL))
          FROM facts
          WHERE paper_id = p.id
            AND source = ?
            AND entity_type = ?
            AND LOWER(name) LIKE '%accur%'
            AND json_extract(attributes, '$.value') IS NOT NULL
            AND json_extract(attributes, '$.value') != ''
       ) AS avg_acc
FROM papers p
"""


def _solve_correlation(conn: sqlite3.Connection) -> SolverResult:
    """Correlation between dataset count per paper and mean accuracy per paper."""
    rows = conn.execute(
        _CORRELATION_SQL,
        (PROFILE_EXTRACTOR_SOURCE, ENTITY_TYPE_DATASET,
         PROFILE_EXTRACTOR_SOURCE, ENTITY_TYPE_METRIC),
    ).fetchall()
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


_ARCH_PARAMS_SQL = """
SELECT CAST(json_extract(attributes, '$.params_millions') AS REAL)
FROM facts
WHERE source = ?
  AND entity_type = ?
  AND json_extract(attributes, '$.params_millions') IS NOT NULL
  AND json_extract(attributes, '$.params_millions') != ''
"""

_ARCH_PARAMS_BY_TYPE_SQL = """
SELECT CAST(json_extract(attributes, '$.params_millions') AS REAL)
FROM facts
WHERE source = ?
  AND entity_type = ?
  AND LOWER(json_extract(attributes, '$.architecture_type')) LIKE ?
  AND json_extract(attributes, '$.params_millions') IS NOT NULL
  AND json_extract(attributes, '$.params_millions') != ''
"""


def _solve_arch_params(
    conn: sqlite3.Connection, agg: str, arch_filter: str | None
) -> SolverResult:
    """Aggregate parameter counts on neural_network_architecture facts.

    arch_filter, when present, is a SQL LIKE pattern (e.g., '%transformer%')
    applied to the `architecture_type` attribute. When absent, the
    aggregate runs across every architecture row with a present
    params_millions value.
    """
    if arch_filter:
        rows = conn.execute(
            _ARCH_PARAMS_BY_TYPE_SQL,
            (PROFILE_EXTRACTOR_SOURCE, ENTITY_TYPE_ARCHITECTURE, arch_filter),
        ).fetchall()
    else:
        rows = conn.execute(
            _ARCH_PARAMS_SQL,
            (PROFILE_EXTRACTOR_SOURCE, ENTITY_TYPE_ARCHITECTURE),
        ).fetchall()

    values = [r[0] for r in rows if r[0] is not None]
    if not values:
        conn.close()
        return SolverResult(
            text=f"No architectures matched filter='{arch_filter}'.",
            confidence=0.4, tier="T8",
        )

    result = _aggregate(agg, values)
    text = (
        f"{agg} of params_millions ({arch_filter or 'all'}, "
        f"n={len(values)}): {result:.2f}M"
    )
    conn.close()
    return SolverResult(
        text=text,
        evidence=[{"agg": agg, "n": len(values), "value": result}],
        confidence=0.9, tier="T8",
    )


_METRIC_VALUES_SQL = """
SELECT CAST(json_extract(attributes, '$.value') AS REAL)
FROM facts
WHERE source = ?
  AND entity_type = ?
  AND json_extract(attributes, '$.value') IS NOT NULL
  AND json_extract(attributes, '$.value') != ''
"""


def _solve_metric_values(
    conn: sqlite3.Connection, agg: str
) -> SolverResult:
    """Aggregate over every numeric metric value in the corpus."""
    rows = conn.execute(
        _METRIC_VALUES_SQL,
        (PROFILE_EXTRACTOR_SOURCE, ENTITY_TYPE_METRIC),
    ).fetchall()
    values = [r[0] for r in rows if r[0] is not None]
    if not values:
        conn.close()
        return SolverResult(
            text="No metric values in DB.", confidence=0.3, tier="T8",
        )
    result = _aggregate(agg, values)
    text = f"{agg} of all metric values (n={len(values)}): {result:.4f}"
    conn.close()
    return SolverResult(
        text=text,
        evidence=[{"agg": agg, "n": len(values), "value": result}],
        confidence=0.85, tier="T8",
    )


def _solve_citation_count(
    conn: sqlite3.Connection, agg: str
) -> SolverResult:
    """Aggregate over citation_count on papers. Unaffected by the migration."""
    rows = conn.execute(
        "SELECT citation_count FROM papers WHERE citation_count IS NOT NULL"
    ).fetchall()
    values = [r[0] for r in rows]
    result = _aggregate(agg, values)
    conn.close()
    return SolverResult(
        text=f"{agg} citation count across corpus (n={len(values)}): {result}",
        evidence=[{"agg": agg, "n": len(values), "value": result}],
        confidence=0.95, tier="T8",
    )


_DATASETS_PER_PAPER_SQL = """
SELECT paper_id, COUNT(*)
FROM facts
WHERE source = ? AND entity_type = ?
GROUP BY paper_id
"""


def _solve_datasets_per_paper(
    conn: sqlite3.Connection, agg: str
) -> SolverResult:
    """Aggregate over the number of distinct dataset facts per paper."""
    rows = conn.execute(
        _DATASETS_PER_PAPER_SQL,
        (PROFILE_EXTRACTOR_SOURCE, ENTITY_TYPE_DATASET),
    ).fetchall()
    values = [r[1] for r in rows]
    result = _aggregate(agg, values) if values else 0
    conn.close()
    return SolverResult(
        text=f"{agg} datasets per paper (n={len(values)}): {result:.1f}",
        evidence=[{"agg": agg, "n": len(values), "value": result}],
        confidence=0.9, tier="T8",
    )
