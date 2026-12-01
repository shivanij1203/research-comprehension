"""Build a benchmark leaderboard from results already extracted into facts.db.

Rows are papers, columns are benchmarks, and each cell is the highest top-1
accuracy that paper reports on that benchmark, with every number it reported
and the sentence each one came from. No model calls: the leaderboard is
deterministic and free to rebuild.

Flags, so a reader knows which numbers to double-check:
  not_in_quote    the number isn't in the sentence it was extracted from
  outlier_high/low  far from the other papers' numbers on the same benchmark
"""

from __future__ import annotations

import re
import sqlite3
import statistics
from collections import Counter, defaultdict
from typing import Any

from leaderboard.normalize import (
    canonical_dataset,
    is_top1_accuracy,
    number_in_text,
    protocol_tags,
    to_percent,
)

MIN_PAPERS_PER_COLUMN = 2
OUTLIER_MIN_CELLS = 4
OUTLIER_Z = 3.5          # robust z-score (median and MAD), the usual cut-off
OUTLIER_MIN_POINTS = 8.0  # and at least this many accuracy points from the median
QUOTE_CHARS = 400
# Results that look like the benchmark but measure something else.
_CROSS_DATASET = re.compile(r"trained on|transfer|cross[- ]?(?:dataset|database|corpus)|\b\w[\w+-]* to \w[\w+-]*\b(?= transfer)", re.IGNORECASE)
_SINGLE_EMOTION = re.compile(r"\bfor (?:the )?(?:happy|happiness|sad|sadness|anger|angry|fear|disgust|surprise|contempt|neutral)\b"
                             r"|\b(?:happy|sad|anger|fear|disgust|surprise|contempt|neutral) class\b", re.IGNORECASE)
_BASELINE = re.compile(r"\bbaseline\b", re.IGNORECASE)


def _entries(conn: sqlite3.Connection) -> tuple[dict[tuple[str, str], list[dict[str, Any]]], int]:
    cells: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    rows = conn.execute("SELECT paper_id, dataset, metric_name, value, conditions, evidence_text FROM metrics").fetchall()
    for paper_id, dataset, metric, value, conditions, evidence in rows:
        name = canonical_dataset(dataset)
        if name is None or not is_top1_accuracy(metric):
            continue
        percent = to_percent(value)
        if percent is None:
            continue
        pct, converted = percent
        context = f"{conditions or ''} {evidence or ''}"
        if _CROSS_DATASET.search(context) or _SINGLE_EMOTION.search(context):
            continue
        tags = protocol_tags(dataset, metric, conditions or "")
        if _BASELINE.search(context):
            tags.append("baseline")
        cells[(paper_id, name)].append({
            "value": round(pct, 2), "metric": metric, "dataset_as_written": dataset,
            "conditions": conditions or "", "quote": (evidence or "")[:QUOTE_CHARS],
            "verified": number_in_text(pct, evidence or ""), "converted_from_fraction": converted,
            "tags": tags,
        })
    return cells, len(rows)


def _headline(entries: list[dict[str, Any]]) -> dict[str, Any]:
    """The best number the paper reports, preferring ones its own quote confirms."""
    verified = [e for e in entries if e["verified"]]
    pool = verified or entries
    best = max(pool, key=lambda e: e["value"])
    ordered = sorted(entries, key=lambda e: (e is not best, not e["verified"], -e["value"]))
    return {"value": best["value"], "verified": best["verified"], "tags": best["tags"],
            "n_reported": len(entries), "entries": ordered, "flags": [] if best["verified"] else ["not_in_quote"]}


def _flag_outliers(cells: list[dict[str, Any]]) -> None:
    if len(cells) < OUTLIER_MIN_CELLS:
        return
    values = [c["value"] for c in cells]
    median = statistics.median(values)
    mad = statistics.median(abs(v - median) for v in values)
    for cell in cells:
        gap = cell["value"] - median
        z = 0.6745 * gap / mad if mad else (float("inf") if gap else 0.0)
        if abs(z) > OUTLIER_Z and abs(gap) >= OUTLIER_MIN_POINTS:
            cell["flags"].append("outlier_high" if gap > 0 else "outlier_low")


def build_leaderboard(conn: sqlite3.Connection) -> dict[str, Any]:
    raw_cells, rows_seen = _entries(conn)
    papers_per_dataset = Counter(name for _, name in raw_cells)
    columns = sorted((d for d, n in papers_per_dataset.items() if n >= MIN_PAPERS_PER_COLUMN),
                     key=lambda d: (-papers_per_dataset[d], d))
    keep = set(columns)

    by_paper: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    by_column: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for (paper_id, name), entries in raw_cells.items():
        if name in keep:
            cell = _headline(entries)
            by_paper[paper_id][name] = cell
            by_column[name].append(cell)
    for cells in by_column.values():
        _flag_outliers(cells)

    info = {pid: (title, year, cites) for pid, title, year, cites in
            conn.execute("SELECT id, title, year, citation_count FROM papers").fetchall()}
    rows = [{"paper_id": pid, "title": info.get(pid, (pid, None, None))[0], "year": info.get(pid, (None, None, None))[1],
             "citations": info.get(pid, (None, None, None))[2], "cells": cells}
            for pid, cells in by_paper.items()]
    rows.sort(key=lambda r: (-len(r["cells"]), -(r["citations"] or 0)))

    datasets = []
    for name in columns:
        cells = by_column[name]
        counts = Counter(t.split("-")[0] for c in cells for t in c["tags"] if t.endswith("-class"))
        datasets.append({"name": name, "papers": len(cells),
                         "best": max(c["value"] for c in cells), "median": round(statistics.median(c["value"] for c in cells), 2),
                         "class_counts": dict(sorted(counts.items()))})

    all_cells = [c for cells in by_column.values() for c in cells]
    return {
        "datasets": datasets, "rows": rows,
        "stats": {
            "papers": len(rows), "cells": len(all_cells), "results_considered": rows_seen,
            "results_used": sum(c["n_reported"] for c in all_cells),
            "flagged_cells": sum(bool(c["flags"]) for c in all_cells),
            "not_in_quote": sum("not_in_quote" in c["flags"] for c in all_cells),
            "outliers": sum(any(f.startswith("outlier") for f in c["flags"]) for c in all_cells),
        },
    }
