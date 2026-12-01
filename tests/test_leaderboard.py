"""Results leaderboard: normalization, provenance checks and flags. Uses a small in-memory database."""

from __future__ import annotations

import sqlite3

import pytest

from leaderboard.build import build_leaderboard
from leaderboard.normalize import (
    canonical_dataset,
    class_count,
    is_top1_accuracy,
    number_in_text,
    to_percent,
)


@pytest.mark.parametrize("raw,expected", [
    ("FER2013", "FER2013"), ("FER-2013", "FER2013"), ("FER 2013", "FER2013"),
    ("CK+", "CK+"), ("Extended Cohn-Kanade (CK+)", "CK+"), ("CK+ 7 expressions", "CK+"),
    ("CK", "CK"), ("Cohn-Kanade", None),                  # original CK is not CK+; unstated version stays out
    ("Occlusion-RAF-DB", None), ("RAF-DB", "RAF-DB"),
    ("AffectNet-8", "AffectNet"), ("BU3DFE", "BU-3DFE"), ("MultiPIE", "Multi-PIE"),
    ("BP4D to GFT", None),                                 # cross-dataset transfer is a different task
])
def test_dataset_names_are_merged_only_when_they_mean_the_same_benchmark(raw, expected):
    assert canonical_dataset(raw) == expected


@pytest.mark.parametrize("name,ok", [
    ("Accuracy", True), ("recognition_rate", True), ("top-1_accuracy", True), ("subject-dependent accuracy", True),
    ("top-2_accuracy", False), ("accuracy_happy", False), ("baseline_accuracy", False),
    ("average_cross_dataset_accuracy", False), ("accuracy improvement over EAC-Net", False), ("F1", False),
])
def test_only_top1_overall_accuracy_counts(name, ok):
    assert is_top1_accuracy(name) is ok


def test_fractions_become_percents_and_impossible_values_are_dropped():
    assert to_percent(0.724) == (pytest.approx(72.4), True)
    assert to_percent(72.4) == (72.4, False)
    assert to_percent(140.0) is None


def test_number_must_appear_in_its_evidence():
    assert number_in_text(66.4, "Table 3: FER2013 Top-1 66.4±0.6")
    assert number_in_text(72.4, "reaches an accuracy of 0.724 on the test set")
    assert not number_in_text(90.16, "the accuracy rate is 2.21%, 45.60%, 9.79%")


@pytest.mark.parametrize("text,expected", [("7-class classification", 7), ("CK+ 6 expressions", 6),
                                            ("AffectNet-8", 8), ("subject-independent", None)])
def test_class_count_is_read_from_names_and_conditions(text, expected):
    assert class_count(text) == expected


def make_db(rows):
    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE TABLE papers (id TEXT, title TEXT, year INTEGER, citation_count INTEGER)")
    conn.execute("CREATE TABLE metrics (paper_id TEXT, dataset TEXT, metric_name TEXT, value REAL, conditions TEXT, evidence_text TEXT, confidence REAL)")
    papers = {r[0] for r in rows}
    conn.executemany("INSERT INTO papers VALUES (?,?,?,?)", [(p, f"Paper {p}", 2020, 10) for p in sorted(papers)])
    conn.executemany("INSERT INTO metrics VALUES (?,?,?,?,?,?,?)", rows)
    return conn


ROWS = [
    ("P1", "FER2013", "accuracy", 66.4, "Top-1", "Table 3: FER2013 Top-1 66.4", 0.5),
    ("P1", "FER2013", "top-2_accuracy", 81.7, "", "Table 3: FER2013 81.7", 0.5),
    ("P2", "FER-2013", "accuracy", 0.7002, "", "achieved 70.02% accuracy on FER-2013", 1.0),
    ("P3", "FER 2013", "accuracy", 72.1, "", "best model reaches 72.1% on FER 2013", 1.0),
    ("P4", "FER2013", "accuracy", 73.0, "", "we obtain 73.0 on FER2013", 1.0),
    ("P5", "FER2013", "accuracy", 90.16, "", "accuracy rate is 2.21%, 45.60%", 1.0),
    ("P2", "CK+", "accuracy", 98.0, "7-class", "98.0% on CK+", 1.0),
    ("P3", "CK+ 6 expressions", "accuracy", 97.5, "", "97.5 on CK+", 1.0),
]


def test_leaderboard_cells_use_the_best_top1_accuracy_with_its_quote():
    board = build_leaderboard(make_db(ROWS))
    assert board["datasets"][0]["name"] == "FER2013"           # most-reported benchmark first
    rows = {r["paper_id"]: r for r in board["rows"]}
    p1 = rows["P1"]["cells"]["FER2013"]
    assert p1["value"] == 66.4 and p1["verified"] and p1["n_reported"] == 1   # top-2 excluded
    p2 = rows["P2"]["cells"]["FER2013"]
    assert p2["value"] == pytest.approx(70.02) and p2["entries"][0]["converted_from_fraction"]


def test_flags_numbers_missing_from_their_quote_and_outliers():
    board = build_leaderboard(make_db(ROWS))
    p5 = {r["paper_id"]: r for r in board["rows"]}["P5"]["cells"]["FER2013"]
    assert "not_in_quote" in p5["flags"] and "outlier_high" in p5["flags"]
    assert board["stats"]["flagged_cells"] >= 1


def test_columns_warn_when_papers_use_different_class_counts():
    board = build_leaderboard(make_db(ROWS))
    ck = next(d for d in board["datasets"] if d["name"] == "CK+")
    assert ck["class_counts"] == {"6": 1, "7": 1}


def test_cross_dataset_and_single_emotion_results_are_left_out_and_baselines_tagged():
    rows = ROWS + [
        ("P6", "FER2013", "accuracy", 61.7, "", "FER2013 test with 61.7% accuracy when trained on MMI", 1.0),
        ("P7", "FER2013", "accuracy", 52.3, "", "CK+ to FER2013 transfer achieves 52.3%", 1.0),
        ("P8", "AffectNet-7", "accuracy", 87.4, "", "Confusion matrix showing 87.40% accuracy for Happy class", 1.0),
        ("P8", "AffectNet-7", "accuracy", 65.7, "", "DAN reaches 65.7% on AffectNet-7", 1.0),
        ("P2", "AffectNet", "accuracy", 63.0, "", "63.0% on AffectNet", 1.0),   # a column needs two papers
        ("P9", "FER2013", "accuracy", 19.0, "", "The baseline classification accuracy is 19.0", 1.0),
    ]
    board = build_leaderboard(make_db(rows))
    papers = {r["paper_id"]: r for r in board["rows"]}
    assert "P6" not in papers and "P7" not in papers
    assert papers["P8"]["cells"]["AffectNet"]["value"] == 65.7
    assert "baseline" in papers["P9"]["cells"]["FER2013"]["tags"]
