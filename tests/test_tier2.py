"""Tests for the Tier 2 confidence downgrade on no-evidence results.

A clean SELECT that returns zero rows, or a single scalar that is zero or
NULL, executed successfully but carries no evidence. The legacy solver
reported 0.9 for these, which let empty-retrieval questions (e.g. "how
many papers report GPU-hours?") clear the pipeline confidence floor with
an empty answer. The fix downgrades these to 0.3 so the pipeline routes
them to a structured limited-evidence response.

These tests drive the solver through the hand-tuned SQL shortcuts only
(llm_client=None), so they run offline with no API call and no metrics.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.schema import init_db  # noqa: E402
from src.solvers.base import SolverContext  # noqa: E402
from src.solvers.tier2 import _is_empty_scalar, solve  # noqa: E402


# --------------------------------------------------------------------------
# Fixtures
# --------------------------------------------------------------------------


def _fresh_db(with_fer2013: bool = False) -> Path:
    """Build a fresh DB with one paper and (optionally) one dataset row.

    datasets and architectures are left empty by default so the hand-tuned
    "list all datasets" and "median model size" queries return,
    respectively, zero rows and a single NULL scalar.
    """
    tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
    tmp.close()
    path = Path(tmp.name)
    conn = init_db(path)
    conn.execute(
        "INSERT INTO papers (id, title, year, citation_count) VALUES (?, ?, ?, ?)",
        ("p1", "Paper One", 2020, 100),
    )
    if with_fer2013:
        conn.execute(
            "INSERT INTO datasets (paper_id, dataset_name, role, confidence) "
            "VALUES (?, ?, ?, ?)",
            ("p1", "FER2013", "eval", 1.0),
        )
    conn.commit()
    conn.close()
    return path


def _ctx(db_path: Path) -> SolverContext:
    # llm_client=None forces the hand-tuned-only path; no API call.
    return SolverContext(db_path=db_path, llm_client=None)


# --------------------------------------------------------------------------
# Zero-row result
# --------------------------------------------------------------------------


def test_zero_rows_returns_low_confidence():
    """A GROUP BY over an empty table returns zero rows. The query ran
    cleanly but found nothing, so confidence drops to the floor band."""
    db = _fresh_db(with_fer2013=False)
    r = solve("List all datasets used in the corpus?", _ctx(db))
    assert r.evidence == []  # zero rows -> no evidence
    assert r.confidence == 0.3


# --------------------------------------------------------------------------
# Single zero scalar (COUNT=0)
# --------------------------------------------------------------------------


def test_count_zero_returns_low_confidence():
    """COUNT(DISTINCT paper_id) over a dataset name that is not present
    returns a single row [(0,)]. A zero count is empty evidence, not a
    confident answer."""
    db = _fresh_db(with_fer2013=False)
    r = solve("How many papers use Nonexistentset?", _ctx(db))
    assert r.evidence == [{"row": (0,)}]
    assert r.confidence == 0.3


# --------------------------------------------------------------------------
# Single NULL scalar (aggregate over empty set)
# --------------------------------------------------------------------------


def test_null_scalar_returns_low_confidence():
    """The median model-size query over an empty architectures table
    returns a single row [(None,)]. A NULL aggregate is structurally
    identical to a zero count: empty evidence, low confidence."""
    db = _fresh_db(with_fer2013=False)
    r = solve("What is the median model size?", _ctx(db))
    assert r.evidence == [{"row": (None,)}]
    assert r.confidence == 0.3


# --------------------------------------------------------------------------
# No regression: a real, non-empty result keeps full confidence
# --------------------------------------------------------------------------


def test_nonzero_count_keeps_full_confidence():
    """A COUNT that finds a present dataset returns [(1,)] and must keep
    full confidence. Pins the boundary so the empty-result downgrade does
    not over-fire on legitimate small results."""
    db = _fresh_db(with_fer2013=True)
    r = solve("How many papers use FER2013?", _ctx(db))
    assert r.evidence == [{"row": (1,)}]
    assert r.confidence == 0.9


# --------------------------------------------------------------------------
# Boolean-column guard for the empty-scalar predicate
# --------------------------------------------------------------------------


def test_single_zero_flag_not_misread():
    """_is_empty_scalar must treat a boolean flag column as a real value,
    not as empty. False == 0 in Python, so without the bool exclusion a
    legitimate 0/1 flag would be wrongly downgraded."""
    # Empty values
    assert _is_empty_scalar(0) is True
    assert _is_empty_scalar(0.0) is True
    assert _is_empty_scalar(None) is True
    # Non-empty values, including booleans and non-numeric strings
    assert _is_empty_scalar(False) is False
    assert _is_empty_scalar(True) is False
    assert _is_empty_scalar(5) is False
    assert _is_empty_scalar(3.14) is False
    assert _is_empty_scalar("0") is False


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"  {name} ok")
    print("all tier 2 tests passed")
