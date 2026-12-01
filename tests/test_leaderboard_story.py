"""The plain-language layer over the leaderboard: settings, top results, progress, things to check."""

from __future__ import annotations

from test_leaderboard import make_db

from leaderboard.benchmarks import BENCHMARKS
from leaderboard.build import build_leaderboard
from leaderboard.story import build_story

ROWS = [
    ("P1", "CK+", "accuracy", 95.0, "", "95.0% on CK+", 1.0),
    ("P2", "CK+", "accuracy", 97.0, "", "97.0% on CK+", 1.0),
    ("P3", "CK+", "accuracy", 99.0, "", "99.0% on CK+", 1.0),
    ("P1", "AffectNet", "accuracy", 58.0, "", "58.0% on AffectNet", 1.0),
    ("P2", "AffectNet", "accuracy", 63.0, "", "63.0% on AffectNet", 1.0),
    ("P3", "AffectNet", "accuracy", 61.0, "", "61.0 on AffectNet", 1.0),
    ("P4", "AffectNet", "accuracy", 40.0, "", "a number not in the quote", 1.0),
]
YEARS = {"P1": 2014, "P2": 2018, "P3": 2021, "P4": 2019}


def story():
    conn = make_db(ROWS)
    for pid, year in YEARS.items():
        conn.execute("UPDATE papers SET year = ? WHERE id = ?", (year, pid))
    return build_story(build_leaderboard(conn))


def test_every_benchmark_has_a_setting_and_a_plain_description():
    for name, info in BENCHMARKS.items():
        assert info["setting"] in {"lab", "real-world"}, name
        assert len(info["about"]) > 20, name


def test_benchmarks_are_grouped_by_setting_with_their_typical_result():
    s = story()
    ck = next(b for b in s["benchmarks"] if b["name"] == "CK+")
    assert ck["setting"] == "lab" and ck["median"] == 97.0
    assert s["settings"]["lab"]["median"] == 97.0 and s["settings"]["real-world"]["median"] == 61.0


def test_top_results_skip_numbers_that_need_a_second_look():
    affect = next(b for b in story()["benchmarks"] if b["name"] == "AffectNet")
    assert [t["paper_id"] for t in affect["top"]] == ["P2", "P3", "P1"]


def test_progress_marks_each_new_best_in_year_order():
    ck = next(b for b in story()["benchmarks"] if b["name"] == "CK+")
    assert [(p["year"], p["value"], p["record"]) for p in ck["progress"]] == [
        (2014, 95.0, True), (2018, 97.0, True), (2021, 99.0, True)]
    affect = next(b for b in story()["benchmarks"] if b["name"] == "AffectNet")
    assert [p["record"] for p in affect["progress"]] == [True, True, False]   # 2021's 61 is below 2018's 63


def test_numbers_to_check_explain_themselves():
    checks = story()["to_check"]
    assert checks and checks[0]["paper_id"] == "P4" and checks[0]["reason"]
