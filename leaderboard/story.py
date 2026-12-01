"""Turn the leaderboard into answers a reader can use.

For each benchmark: what it is, the typical result, the best results (skipping
numbers that need a second look), and how the best result moved over time. Across
benchmarks: lab sets against real-world sets. Plus the numbers worth double-checking,
each with a reason in plain words.
"""

from __future__ import annotations

import statistics
from typing import Any

from leaderboard.benchmarks import BENCHMARKS, SETTING_LABELS

TOP_N = 3
REASONS = {
    "not_in_quote": "The number isn't in the sentence it was taken from, so it couldn't be confirmed.",
    "outlier_high": "Far above what other papers report on this benchmark. Often a different test setup or an extraction mistake.",
    "outlier_low": "Far below what other papers report on this benchmark. Often a baseline, a harder setup or an extraction mistake.",
}


def _results(board: dict[str, Any], name: str) -> list[dict[str, Any]]:
    out = []
    for row in board["rows"]:
        cell = row["cells"].get(name)
        if cell:
            out.append({"paper_id": row["paper_id"], "title": row["title"], "year": row["year"],
                        "value": cell["value"], "flags": cell["flags"], "baseline": "baseline" in cell["tags"],
                        "quote": cell["entries"][0]["quote"]})
    return out


def _progress(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Results in year order; record=True where a paper beat every earlier one."""
    best = float("-inf")
    out = []
    for r in sorted((r for r in results if r["year"] and not r["flags"] and not r["baseline"]),
                    key=lambda r: (r["year"], r["value"])):
        record = r["value"] > best
        best = max(best, r["value"])
        out.append({"paper_id": r["paper_id"], "title": r["title"], "year": r["year"], "value": r["value"], "record": record})
    return out


def build_story(board: dict[str, Any]) -> dict[str, Any]:
    benchmarks = []
    for column in board["datasets"]:
        name = column["name"]
        info = BENCHMARKS.get(name, {"setting": "lab", "about": ""})
        results = _results(board, name)
        trusted = [r for r in results if not r["flags"] and not r["baseline"]]
        top = sorted(trusted, key=lambda r: -r["value"])[:TOP_N]
        benchmarks.append({
            "name": name, "setting": info["setting"], "setting_label": SETTING_LABELS[info["setting"]],
            "about": info["about"], "papers": column["papers"],
            # The typical result counts only confirmed numbers from the papers' own methods.
            "median": round(statistics.median(r["value"] for r in trusted), 2) if trusted else column["median"],
            "class_counts": column["class_counts"], "top": top, "progress": _progress(results),
            "results": [{k: r[k] for k in ("paper_id", "title", "year", "value", "flags", "baseline")} for r in results],
        })

    settings = {}
    for key, label in SETTING_LABELS.items():
        group = [b for b in benchmarks if b["setting"] == key]
        if group:
            settings[key] = {"label": label, "benchmarks": [b["name"] for b in group],
                             "median": round(statistics.median(b["median"] for b in group), 1)}

    to_check = []
    for b in benchmarks:
        for r in _results(board, b["name"]):
            for flag in r["flags"]:
                to_check.append({"paper_id": r["paper_id"], "title": r["title"], "year": r["year"], "benchmark": b["name"],
                                 "value": r["value"], "flag": flag, "reason": REASONS.get(flag, flag), "quote": r["quote"]})
    return {"benchmarks": benchmarks, "settings": settings, "to_check": to_check, "stats": board["stats"]}
