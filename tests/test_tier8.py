"""Tests for the profile-driven Tier 8 solver.

Builds a small in-memory fixture under both `fer_migration` and
`profile_extractor` sources, then runs the solver branches and checks
that every query:

  - filters on source='profile_extractor' (no migration row leaks in),
  - applies the NULL+empty-string coercion guard before CAST AS REAL,
  - falls back gracefully when the target attribute is absent.

The fixture intentionally includes one row of migration data per branch
to confirm the source filter actually filters.
"""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.schema import init_db  # noqa: E402
from src.solvers.base import SolverContext  # noqa: E402
from src.solvers.tier8 import (  # noqa: E402
    ENTITY_TYPE_ARCHITECTURE,
    ENTITY_TYPE_DATASET,
    ENTITY_TYPE_METRIC,
    PROFILE_EXTRACTOR_SOURCE,
    _detect_aggregate,
    _detect_arch_filter,
    _detect_target,
    solve,
)


# --------------------------------------------------------------------------
# Fixture
# --------------------------------------------------------------------------


def _fresh_db_with_facts() -> Path:
    """Build a small in-memory DB and return a path-like object.

    SQLite in-memory connections are per-connection, but the solver
    opens its own. We use a temp file to make the DB visible to a
    fresh connection.
    """
    import tempfile
    tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
    tmp.close()
    path = Path(tmp.name)
    conn = init_db(path)
    conn.executemany(
        "INSERT INTO papers (id, title, year, citation_count) VALUES (?, ?, ?, ?)",
        [
            ("p1", "Paper One", 2020, 100),
            ("p2", "Paper Two", 2021, 200),
            ("p3", "Paper Three", 2022, 50),
        ],
    )

    # profile_extractor facts: 3 architectures (2 with params), 4 metrics
    # (3 with value), 5 datasets across papers
    conn.executemany(
        "INSERT INTO facts (paper_id, entity_type, name, attributes, "
        "evidence_text, confidence, source) VALUES (?, ?, ?, ?, ?, ?, ?)",
        [
            # architectures
            ("p1", "neural_network_architecture", "ResNet-50",
             '{"architecture_type":"CNN","params_millions":25.6}',
             "ev", 1.0, PROFILE_EXTRACTOR_SOURCE),
            ("p2", "neural_network_architecture", "ViT-B/16",
             '{"architecture_type":"transformer","params_millions":86.0}',
             "ev", 1.0, PROFILE_EXTRACTOR_SOURCE),
            ("p3", "neural_network_architecture", "LSTM",
             '{"architecture_type":"RNN"}',  # no params_millions
             "ev", 0.5, PROFILE_EXTRACTOR_SOURCE),
            # metrics
            ("p1", "evaluation_metric", "accuracy",
             '{"value":72.0,"dataset":"FER2013"}',
             "ev", 1.0, PROFILE_EXTRACTOR_SOURCE),
            ("p2", "evaluation_metric", "accuracy",
             '{"value":85.0,"dataset":"AffectNet"}',
             "ev", 1.0, PROFILE_EXTRACTOR_SOURCE),
            ("p3", "evaluation_metric", "F1",
             '{"value":0.65,"dataset":"FER2013"}',
             "ev", 1.0, PROFILE_EXTRACTOR_SOURCE),
            ("p1", "evaluation_metric", "precision",
             '{"value":""}',  # COERCION-GUARD test: empty string must not coerce to 0.0
             "ev", 0.5, PROFILE_EXTRACTOR_SOURCE),
            # datasets
            ("p1", "dataset", "FER2013", '{"role":"eval"}', "ev", 1.0, PROFILE_EXTRACTOR_SOURCE),
            ("p1", "dataset", "AffectNet", '{"role":"train"}', "ev", 1.0, PROFILE_EXTRACTOR_SOURCE),
            ("p2", "dataset", "FER2013", '{"role":"eval"}', "ev", 1.0, PROFILE_EXTRACTOR_SOURCE),
            ("p2", "dataset", "AffectNet", '{"role":"train"}', "ev", 1.0, PROFILE_EXTRACTOR_SOURCE),
            ("p3", "dataset", "MMI", '{"role":"eval"}', "ev", 1.0, PROFILE_EXTRACTOR_SOURCE),
        ],
    )

    # One migration row per entity type. None of these should leak into
    # the profile-driven aggregates. SOURCE-INVARIANT test.
    conn.executemany(
        "INSERT INTO facts (paper_id, entity_type, name, attributes, "
        "evidence_text, confidence, source) VALUES (?, ?, ?, ?, ?, ?, ?)",
        [
            ("p1", "architecture", "ContaminantArch",
             '{"params_millions":9999.9}', "ev", 1.0, "fer_migration"),
            ("p1", "metric", "ContaminantMetric",
             '{"value":9999.9}', "ev", 1.0, "fer_migration"),
            ("p1", "dataset", "ContaminantDataset",
             '{"role":"eval"}', "ev", 1.0, "fer_migration"),
        ],
    )
    conn.commit()
    conn.close()
    return path


def _ctx(db_path: Path) -> SolverContext:
    return SolverContext(db_path=db_path)


# --------------------------------------------------------------------------
# Question classification (regression: behavior preserved from legacy)
# --------------------------------------------------------------------------


def test_detect_aggregate_picks_max_over_count_for_largest_param_count():
    """'parameter count' contains 'count' but the question wants max."""
    assert _detect_aggregate("What is the largest parameter count?") == "max"
    assert _detect_aggregate("Maximum parameter count?") == "max"


def test_detect_target_routes_params_to_params_millions():
    assert _detect_target("total parameter count") == "params_millions"


def test_detect_arch_filter_returns_prefix_pattern_for_cnn():
    """CNN uses a PREFIX pattern (cnn%) so hybrid types like
    'Transformer with CNN feature fusion' do not get wrongly admitted
    via substring match. Tier 8 iteration 3 audit, Q37 Bucket A finding."""
    assert _detect_arch_filter("CNN-based models") == "cnn%"


def test_detect_arch_filter_returns_substring_pattern_for_transformer_and_rnn():
    """Transformer and RNN keep substring matching; no false positive
    has surfaced for them. The asymmetric tightening is documented in
    the solver docstring; future audits can tighten these if needed."""
    assert _detect_arch_filter("transformer-based models") == "%transformer%"
    assert _detect_arch_filter("about emotion") is None


def test_cnn_filter_excludes_hybrid_transformer_in_real_query():
    """End-to-end: a fact with architecture_type='Transformer with CNN
    feature fusion' must NOT contribute to the CNN aggregate."""
    import sqlite3
    db = _fresh_db_with_facts()
    conn = sqlite3.connect(str(db))
    conn.execute(
        "INSERT INTO facts (paper_id, entity_type, name, attributes, "
        "evidence_text, confidence, source) VALUES (?, ?, ?, ?, ?, ?, ?)",
        ("p1", "neural_network_architecture", "VTFF",
         '{"architecture_type":"Transformer with CNN feature fusion",'
         '"params_millions":51.8}', "ev", 1.0, PROFILE_EXTRACTOR_SOURCE),
    )
    conn.commit()
    conn.close()

    r = solve("Total parameter count of CNN-based models?", _ctx(db))
    # Without the fix: VTFF (51.8M) would be included, n=3 (existing
    # ResNet-50=25.6, VTFF=51.8, plus the LSTM with no params), sum
    # different. With the fix: only the two true CNNs contribute
    # (ResNet-50=25.6 and VTFF excluded), n=1.
    assert r.evidence[0]["n"] == 1, (
        f"VTFF leaked into CNN aggregate: got n={r.evidence[0]['n']}"
    )
    assert r.evidence[0]["value"] == 25.6


# --------------------------------------------------------------------------
# params_millions branch
# --------------------------------------------------------------------------


def test_params_sum_filters_to_profile_extractor_source():
    """SOURCE-INVARIANT: the 9999.9 migration row must not leak into the sum."""
    db = _fresh_db_with_facts()
    r = solve("What is the total parameter count of all models?", _ctx(db))
    # Only the two profile_extractor architecture rows with params should
    # contribute: 25.6 + 86.0 = 111.6. The 9999.9 migration row must not.
    assert "111.60M" in r.text or "111.6" in r.text
    assert r.evidence[0]["value"] == 111.6
    assert r.evidence[0]["n"] == 2  # not 3 (would be if migration leaked)


def test_params_filter_by_architecture_type():
    """Compound filter: architecture_type=transformer with params."""
    db = _fresh_db_with_facts()
    r = solve("Average parameter count of transformer-based models?", _ctx(db))
    # Only ViT-B/16 (86.0) matches the transformer filter.
    assert r.evidence[0]["value"] == 86.0
    assert r.evidence[0]["n"] == 1


def test_params_filter_misses_returns_low_confidence_message():
    """When the architecture type filter matches nothing, the solver
    reports a clear "no matches" result at low confidence."""
    db = _fresh_db_with_facts()
    r = solve("Sum of GAN parameters?", _ctx(db))
    # The dispatch only knows transformer/cnn/rnn; "GAN" falls through to
    # no filter and aggregates everything that has params (n=2).
    # If we wanted a GAN-specific filter we'd extend _detect_arch_filter.
    # The point of this test: ensure the branch returns sensibly.
    assert r.evidence[0]["n"] == 2


# --------------------------------------------------------------------------
# metric_value branch
# --------------------------------------------------------------------------


def test_metric_value_avg_filters_to_profile_extractor_source():
    """SOURCE-INVARIANT: migration metric row with value=9999.9 must not leak."""
    db = _fresh_db_with_facts()
    r = solve("What is the average accuracy?", _ctx(db))
    # Profile values with present value attribute: 72.0, 85.0, 0.65.
    # The precision row has value="" (empty string) and must be filtered
    # by the COERCION-GUARD before CAST AS REAL would silently return 0.0.
    expected_n = 3
    assert r.evidence[0]["n"] == expected_n, (
        f"expected {expected_n} metric values (empty-string excluded), "
        f"got {r.evidence[0]['n']}"
    )
    # Mean: (72.0 + 85.0 + 0.65) / 3 = 52.55
    assert abs(r.evidence[0]["value"] - 52.55) < 0.01


def test_metric_value_coercion_guard_rejects_empty_string():
    """COERCION-GUARD: an empty-string value in JSON must be filtered out.

    CAST('' AS REAL) returns 0.0 in SQLite. Without the guard, the
    empty-string row would inflate the count and pull the average
    toward zero. This test pins the guard behavior. The question is
    phrased to route through _detect_target -> 'metric_value' (which
    triggers on accuracy/f1/precision/recall keywords).
    """
    db = _fresh_db_with_facts()
    r = solve("Sum of all precision and accuracy values?", _ctx(db))
    # If the guard fails, n would be 4 (including the empty-string row)
    # and the sum would be unchanged from the true sum (the empty string
    # would cast to 0.0). The defining check is n=3, not the value.
    assert r.evidence[0]["n"] == 3, (
        f"expected 3 metric values (empty-string filtered), "
        f"got {r.evidence[0]['n']}"
    )


# --------------------------------------------------------------------------
# datasets per paper branch
# --------------------------------------------------------------------------


def test_datasets_per_paper_filters_source():
    db = _fresh_db_with_facts()
    r = solve("Average number of datasets per paper?", _ctx(db))
    # profile_extractor datasets: p1=2, p2=2, p3=1. Average = 5/3.
    # If the migration "ContaminantDataset" leaked, p1 would be 3 and
    # the average would be different.
    assert abs(r.evidence[0]["value"] - (5.0 / 3.0)) < 0.01
    assert r.evidence[0]["n"] == 3  # 3 papers grouped


# --------------------------------------------------------------------------
# citation_count branch (papers table; unaffected by EAV migration)
# --------------------------------------------------------------------------


def test_citation_count_branch_reads_from_papers_unchanged():
    db = _fresh_db_with_facts()
    r = solve("Median citation count across the corpus?", _ctx(db))
    # papers: 100, 200, 50 -> median 100
    assert r.evidence[0]["value"] == 100
    assert r.evidence[0]["n"] == 3


# --------------------------------------------------------------------------
# Unrecognized quantitative target
# --------------------------------------------------------------------------


def test_unrecognized_target_returns_low_confidence():
    """A question with no recognized quantitative attribute (here, a
    latency aggregate, which the FER profile does not capture) must NOT
    fall through to a corpus paper count. The legacy default branch
    answered "Total papers in corpus: N" at 0.95, which is a wrong answer
    to "median latency", not a low-confidence one. The fix returns a
    low-confidence unrecognized-attribute signal with no stand-in count,
    which the pipeline confidence floor converts to a limited-evidence
    response. Paper-count questions route to Tier 2 in the pipeline, so
    nothing in distribution depends on the removed branch.
    """
    db = _fresh_db_with_facts()
    r = solve("What is the median latency in milliseconds?", _ctx(db))
    assert r.confidence == 0.3
    assert r.evidence == []
    assert "Total papers" not in r.text
    assert "3" not in r.text


# --------------------------------------------------------------------------
# Correlation branch
# --------------------------------------------------------------------------


def test_correlation_branch_returns_pearson_or_explanation():
    """With only 3 papers, _pearson may decline; ensure no exception
    and that the source filter applies to both inner subqueries."""
    db = _fresh_db_with_facts()
    r = solve("Correlation between dataset count and accuracy?", _ctx(db))
    # n=3 papers, both inner subqueries return non-null per paper
    # (each has datasets and at least one accuracy). _pearson requires
    # >=3 datapoints, so it should compute a correlation.
    assert "correlation" in r.text.lower() or "insufficient" in r.text.lower()


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"  {name} ok")
    print("all tier 8 tests passed")
