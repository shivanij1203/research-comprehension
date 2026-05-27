"""Unit tests for the facts-store migration.

Builds an in-memory SQLite DB, populates the FER-era tables with small
fixtures, runs the migration, and verifies row counts, entity types, names,
JSON-encoded attributes, and idempotency behavior.
"""

from __future__ import annotations

import json
import sqlite3
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.migration import (
    MIGRATION_SOURCE,
    clear_new_tables,
    migrate,
    new_tables_row_count,
)
from src.schema import init_db

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from add_source_column import upgrade as upgrade_source_column  # noqa: E402


# --------------------------------------------------------------------------
# Fixtures
# --------------------------------------------------------------------------


def _fresh_db() -> sqlite3.Connection:
    """A fresh SQLite DB with the full schema, all tables empty."""
    conn = init_db(":memory:")
    return conn


def _populate(conn: sqlite3.Connection) -> None:
    """Insert a small fixture across all FER-era tables for migration tests."""
    conn.execute("INSERT INTO papers (id, title, year) VALUES ('p1', 'Paper One', 2020)")
    conn.execute("INSERT INTO papers (id, title, year) VALUES ('p2', 'Paper Two', 2021)")

    conn.executemany(
        "INSERT INTO datasets (paper_id, dataset_name, role, evidence_text, "
        "confidence) VALUES (?, ?, ?, ?, ?)",
        [
            ("p1", "FER2013", "eval", "evidence A", 1.0),
            ("p1", "AffectNet", "train", "evidence B", 0.5),
            ("p2", "FER2013", "eval", "evidence C", 1.0),
        ],
    )

    conn.executemany(
        "INSERT INTO metrics (paper_id, dataset, metric_name, value, conditions, "
        "evidence_text, confidence) VALUES (?, ?, ?, ?, ?, ?, ?)",
        [
            ("p1", "FER2013", "accuracy", 0.7203, "7-class", "ev", 1.0),
            ("p1", "AffectNet", "f1", 0.65, None, "ev", 0.5),
            ("p2", "FER2013", "accuracy", 0.75, None, "ev", 1.0),
        ],
    )

    conn.executemany(
        "INSERT INTO architectures (paper_id, family, backbone, params_millions, "
        "evidence_text, confidence) VALUES (?, ?, ?, ?, ?, ?)",
        [
            ("p1", "CNN", "ResNet-50", 25.6, "ev", 1.0),
            ("p2", "transformer", None, None, "ev", 0.5),
        ],
    )

    conn.executemany(
        "INSERT INTO methodology (paper_id, choice_name, choice_value, "
        "evidence_text, confidence) VALUES (?, ?, ?, ?, ?)",
        [
            ("p1", "data_augmentation", "yes", "ev", 1.0),
            ("p1", "face_alignment", "no", "ev", 0.5),
            ("p2", "loss_function", "cross_entropy", "ev", 1.0),
        ],
    )

    conn.executemany(
        "INSERT INTO field_canon (name, category, description) VALUES (?, ?, ?)",
        [
            ("FER2013", "benchmark", "standard FER dataset"),
            ("AffectNet", "benchmark", "in-the-wild FER dataset"),
        ],
    )
    conn.commit()


# --------------------------------------------------------------------------
# Tests
# --------------------------------------------------------------------------


def test_init_db_creates_new_tables():
    conn = _fresh_db()
    tables = {
        r[0] for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        ).fetchall()
    }
    assert {"facts", "canon", "domain_meta"}.issubset(tables)
    # Old tables still exist (kept during the P2/P3 transition window).
    assert {"datasets", "metrics", "architectures", "methodology",
            "field_canon"}.issubset(tables)


def test_migration_row_counts_match_inputs():
    conn = _fresh_db()
    _populate(conn)
    stats = migrate(conn)
    assert stats.datasets == 3
    assert stats.metrics == 3
    assert stats.architectures == 2
    assert stats.methodology == 3
    assert stats.canon == 2
    assert stats.total_facts == 11

    # Verify the actual table holds those rows.
    n_facts = conn.execute("SELECT COUNT(*) FROM facts").fetchone()[0]
    assert n_facts == 11
    n_canon = conn.execute("SELECT COUNT(*) FROM canon").fetchone()[0]
    assert n_canon == 2


def test_migration_entity_types_partition_correctly():
    conn = _fresh_db()
    _populate(conn)
    migrate(conn)
    rows = conn.execute(
        "SELECT entity_type, COUNT(*) FROM facts GROUP BY entity_type"
    ).fetchall()
    by_type = dict(rows)
    assert by_type == {
        "dataset": 3,
        "metric": 3,
        "architecture": 2,
        "methodology": 3,
    }


def test_migration_preserves_dataset_attributes():
    conn = _fresh_db()
    _populate(conn)
    migrate(conn)
    row = conn.execute(
        "SELECT name, attributes, evidence_text, confidence FROM facts "
        "WHERE entity_type='dataset' AND paper_id='p1' AND name='AffectNet'"
    ).fetchone()
    assert row[0] == "AffectNet"
    assert json.loads(row[1]) == {"role": "train"}
    assert row[2] == "evidence B"
    assert row[3] == 0.5


def test_migration_preserves_metric_attributes_and_omits_nulls():
    conn = _fresh_db()
    _populate(conn)
    migrate(conn)
    # f1 row has conditions=None; the null must be omitted from the JSON.
    row = conn.execute(
        "SELECT attributes FROM facts WHERE entity_type='metric' "
        "AND paper_id='p1' AND name='f1'"
    ).fetchone()
    attrs = json.loads(row[0])
    assert attrs == {"dataset": "AffectNet", "value": 0.65}
    assert "conditions" not in attrs


def test_migration_architecture_name_falls_back_to_family_when_no_backbone():
    conn = _fresh_db()
    _populate(conn)
    migrate(conn)
    # p2's architecture row had backbone=None; name should fall back to family.
    row = conn.execute(
        "SELECT name, attributes FROM facts WHERE entity_type='architecture' "
        "AND paper_id='p2'"
    ).fetchone()
    assert row[0] == "transformer"
    attrs = json.loads(row[1])
    assert attrs == {"family": "transformer"}  # nulls omitted


def test_migration_methodology_uses_choice_name_as_name():
    conn = _fresh_db()
    _populate(conn)
    migrate(conn)
    rows = conn.execute(
        "SELECT name, attributes FROM facts WHERE entity_type='methodology' "
        "AND paper_id='p1' ORDER BY name"
    ).fetchall()
    names = [r[0] for r in rows]
    values = [json.loads(r[1])["value"] for r in rows]
    assert names == ["data_augmentation", "face_alignment"]
    assert values == ["yes", "no"]


def test_migration_copies_canon_entries():
    conn = _fresh_db()
    _populate(conn)
    migrate(conn)
    rows = sorted(
        conn.execute("SELECT name, category FROM canon").fetchall()
    )
    assert rows == [
        ("AffectNet", "benchmark"),
        ("FER2013", "benchmark"),
    ]


def test_migration_numeric_attributes_survive_json_roundtrip():
    """Tier 8 quantitative queries depend on numeric values surviving the
    JSON encoding so json_extract + CAST AS REAL recovers them."""
    conn = _fresh_db()
    _populate(conn)
    migrate(conn)
    row = conn.execute(
        "SELECT CAST(json_extract(attributes, '$.value') AS REAL) FROM facts "
        "WHERE entity_type='metric' AND paper_id='p1' AND name='accuracy'"
    ).fetchone()
    assert row[0] == 0.7203

    row = conn.execute(
        "SELECT CAST(json_extract(attributes, '$.params_millions') AS REAL) "
        "FROM facts WHERE entity_type='architecture' AND paper_id='p1'"
    ).fetchone()
    assert row[0] == 25.6


def test_clear_new_tables_only_touches_eav_tables():
    conn = _fresh_db()
    _populate(conn)
    migrate(conn)

    # Sanity: facts/canon non-empty, old tables also non-empty.
    assert new_tables_row_count(conn) > 0
    assert conn.execute("SELECT COUNT(*) FROM datasets").fetchone()[0] == 3

    clear_new_tables(conn)
    assert new_tables_row_count(conn) == 0
    # Old tables untouched by the clear.
    assert conn.execute("SELECT COUNT(*) FROM datasets").fetchone()[0] == 3
    assert conn.execute("SELECT COUNT(*) FROM metrics").fetchone()[0] == 3


def test_insert_without_source_fails():
    """Structural protection: the facts table rejects rows that omit `source`.

    This is the test that the no-default tightening is meant to make pass.
    Without it, a buggy code path could silently insert profile-extractor
    rows under the migrated label and contaminate the P3 parity comparison.
    """
    conn = _fresh_db()
    try:
        conn.execute(
            "INSERT INTO facts (paper_id, entity_type, name, attributes, "
            "evidence_text, confidence) VALUES (?, ?, ?, ?, ?, ?)",
            ("p1", "dataset", "FER2013", "{}", "ev", 1.0),
        )
        raise AssertionError(
            "insert without source did not raise IntegrityError"
        )
    except sqlite3.IntegrityError as e:
        assert "NOT NULL" in str(e) or "source" in str(e)


def test_migrate_labels_every_row_with_fer_migration_source():
    conn = _fresh_db()
    _populate(conn)
    migrate(conn)
    rows = conn.execute(
        "SELECT source, COUNT(*) FROM facts GROUP BY source"
    ).fetchall()
    by_source = dict(rows)
    assert by_source == {MIGRATION_SOURCE: 11}


def test_facts_table_can_filter_by_source():
    """The P3 parity comparison runs WHERE source = ..., so the column must
    be filterable. Smoke test that both filtered and unfiltered queries work
    and that a different source filter returns nothing."""
    conn = _fresh_db()
    _populate(conn)
    migrate(conn)

    n_all = conn.execute("SELECT COUNT(*) FROM facts").fetchone()[0]
    n_migrated = conn.execute(
        "SELECT COUNT(*) FROM facts WHERE source = ?",
        (MIGRATION_SOURCE,),
    ).fetchone()[0]
    n_other = conn.execute(
        "SELECT COUNT(*) FROM facts WHERE source = ?",
        ("profile_extractor",),
    ).fetchone()[0]
    assert n_all == n_migrated == 11
    assert n_other == 0


# --------------------------------------------------------------------------
# The add_source_column upgrade script
# --------------------------------------------------------------------------


def _old_shape_db_with_facts() -> sqlite3.Connection:
    """Build a DB whose `facts` table lacks the `source` column.

    Simulates the pre-upgrade state of data/facts.db so we can run the
    add_source_column upgrade and verify backfill + protection.
    """
    conn = sqlite3.connect(":memory:")
    conn.executescript(
        """
        CREATE TABLE papers (id TEXT PRIMARY KEY, title TEXT, year INTEGER);
        CREATE TABLE facts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            paper_id TEXT,
            entity_type TEXT,
            name TEXT,
            attributes TEXT,
            evidence_text TEXT,
            confidence REAL,
            FOREIGN KEY (paper_id) REFERENCES papers(id)
        );
        CREATE INDEX idx_facts_paper ON facts(paper_id);
        CREATE INDEX idx_facts_type ON facts(entity_type);
        """
    )
    conn.executemany(
        "INSERT INTO facts (paper_id, entity_type, name, attributes, "
        "evidence_text, confidence) VALUES (?, ?, ?, ?, ?, ?)",
        [
            ("p1", "dataset", "FER2013", '{"role":"eval"}', "ev", 1.0),
            ("p1", "metric", "accuracy", '{"value":0.72}', "ev", 1.0),
            ("p2", "dataset", "AffectNet", '{"role":"train"}', "ev", 0.5),
        ],
    )
    conn.commit()
    return conn


def test_add_source_column_backfills_existing_rows_with_fer_migration():
    conn = _old_shape_db_with_facts()
    n_before = conn.execute("SELECT COUNT(*) FROM facts").fetchone()[0]

    result = upgrade_source_column(conn)

    assert result["status"] == "upgraded"
    assert result["facts_rows"] == n_before
    rows = conn.execute(
        "SELECT source, COUNT(*) FROM facts GROUP BY source"
    ).fetchall()
    assert dict(rows) == {MIGRATION_SOURCE: n_before}


def test_add_source_column_post_state_rejects_insert_without_source():
    """After upgrade, the column is NOT NULL with no default, so omitting
    source must raise. This is the structural protection on real DBs."""
    conn = _old_shape_db_with_facts()
    upgrade_source_column(conn)

    try:
        conn.execute(
            "INSERT INTO facts (paper_id, entity_type, name, attributes, "
            "evidence_text, confidence) VALUES (?, ?, ?, ?, ?, ?)",
            ("p3", "dataset", "RAF-DB", "{}", "ev", 1.0),
        )
        raise AssertionError(
            "insert without source did not raise after upgrade"
        )
    except sqlite3.IntegrityError as e:
        assert "NOT NULL" in str(e) or "source" in str(e)


def test_add_source_column_is_idempotent():
    """Running the upgrade twice is safe: the second call detects the
    no-default state and exits cleanly without touching data."""
    conn = _old_shape_db_with_facts()
    upgrade_source_column(conn)
    n_after_first = conn.execute("SELECT COUNT(*) FROM facts").fetchone()[0]

    second = upgrade_source_column(conn)
    assert second["status"] == "already_upgraded"
    n_after_second = conn.execute("SELECT COUNT(*) FROM facts").fetchone()[0]
    assert n_after_second == n_after_first


def test_migration_after_clear_yields_same_counts():
    """Re-running migrate() after clear_new_tables() reproduces the same rows."""
    conn = _fresh_db()
    _populate(conn)
    first = migrate(conn)
    clear_new_tables(conn)
    second = migrate(conn)
    assert (first.datasets, first.metrics, first.architectures,
            first.methodology, first.canon) == (
        second.datasets, second.metrics, second.architectures,
        second.methodology, second.canon
    )


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"  {name} ✓")
    print("all migration tests passed ✓")
