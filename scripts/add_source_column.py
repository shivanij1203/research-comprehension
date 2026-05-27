"""One-shot upgrade: add a NOT NULL `source` column to the facts table.

The P3 parity comparison filters migrated rows from profile-extractor rows
via `WHERE source = ...`. Existing rows (from the P2 migration) all came
from the legacy typed tables, so they backfill to source='fer_migration'.

SQLite does not support ALTER COLUMN DROP DEFAULT, so we do the upgrade in
two SQLite-level steps:

  1. ALTER TABLE facts ADD COLUMN source TEXT NOT NULL DEFAULT 'fer_migration'
     - SQLite backfills every existing row with the literal default.
  2. Recreate the facts table without the column default:
        - CREATE TABLE facts_new with the no-default schema
        - INSERT INTO facts_new SELECT ... FROM facts
        - DROP TABLE facts
        - ALTER TABLE facts_new RENAME TO facts
        - re-create indexes

After step 2, any INSERT that omits `source` fails with a NOT NULL constraint
violation, which is the protection we want.

Idempotent: if the column already exists with no default, the script exits
cleanly. Safe to run multiple times.
"""

from __future__ import annotations

import argparse
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# The post-upgrade table definition. Mirrors src/schema.py exactly so this
# script and the baseline schema cannot drift apart.
_FACTS_NEW_SQL = """
CREATE TABLE facts_new (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    paper_id TEXT,
    entity_type TEXT,
    name TEXT,
    attributes TEXT,
    evidence_text TEXT,
    confidence REAL,
    source TEXT NOT NULL,
    FOREIGN KEY (paper_id) REFERENCES papers(id)
)
"""

_INDEX_SQL = [
    "CREATE INDEX IF NOT EXISTS idx_facts_paper ON facts(paper_id)",
    "CREATE INDEX IF NOT EXISTS idx_facts_type ON facts(entity_type)",
    "CREATE INDEX IF NOT EXISTS idx_facts_source ON facts(source)",
]


def _has_source_column(conn: sqlite3.Connection) -> bool:
    cols = conn.execute("PRAGMA table_info(facts)").fetchall()
    return any(row[1] == "source" for row in cols)


def _source_column_has_default(conn: sqlite3.Connection) -> bool:
    """True if `source` is declared with a DEFAULT clause."""
    cols = conn.execute("PRAGMA table_info(facts)").fetchall()
    for cid, name, ctype, notnull, dflt, pk in cols:
        if name == "source":
            return dflt is not None
    return False


def upgrade(conn: sqlite3.Connection) -> dict[str, int | str]:
    """Run the two-step upgrade. Returns a small status dict for logging."""
    if _has_source_column(conn) and not _source_column_has_default(conn):
        n = conn.execute("SELECT COUNT(*) FROM facts").fetchone()[0]
        return {"status": "already_upgraded", "facts_rows": n}

    if not _has_source_column(conn):
        conn.execute(
            "ALTER TABLE facts ADD COLUMN source TEXT NOT NULL "
            "DEFAULT 'fer_migration'"
        )
        conn.commit()

    # Recreate the table without the default. Drop dependent indexes first,
    # then rebuild after the rename.
    for index_name in ("idx_facts_paper", "idx_facts_type", "idx_facts_source"):
        conn.execute(f"DROP INDEX IF EXISTS {index_name}")
    conn.execute(_FACTS_NEW_SQL)
    conn.execute(
        "INSERT INTO facts_new "
        "(id, paper_id, entity_type, name, attributes, evidence_text, "
        "confidence, source) "
        "SELECT id, paper_id, entity_type, name, attributes, evidence_text, "
        "confidence, source FROM facts"
    )
    conn.execute("DROP TABLE facts")
    conn.execute("ALTER TABLE facts_new RENAME TO facts")
    for sql in _INDEX_SQL:
        conn.execute(sql)
    conn.commit()

    n = conn.execute("SELECT COUNT(*) FROM facts").fetchone()[0]
    n_migrated = conn.execute(
        "SELECT COUNT(*) FROM facts WHERE source = 'fer_migration'"
    ).fetchone()[0]
    return {
        "status": "upgraded",
        "facts_rows": n,
        "rows_labelled_fer_migration": n_migrated,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--db",
        default=str(ROOT / "data" / "facts.db"),
        help="path to the SQLite database to upgrade",
    )
    args = parser.parse_args()

    db_path = Path(args.db)
    if not db_path.exists():
        print(f"db not found: {db_path}", file=sys.stderr)
        return 1

    conn = sqlite3.connect(str(db_path))
    try:
        result = upgrade(conn)
        print(f"upgrade result: {result}")
        if result["status"] == "upgraded":
            # Self-check: an INSERT without source must now fail.
            try:
                conn.execute(
                    "INSERT INTO facts (paper_id, entity_type, name, attributes, "
                    "evidence_text, confidence) VALUES (?, ?, ?, ?, ?, ?)",
                    ("test", "test", "test", "{}", "test", 1.0),
                )
                conn.rollback()
                print(
                    "self-check FAILED: insert without source did not raise",
                    file=sys.stderr,
                )
                return 2
            except sqlite3.IntegrityError:
                conn.rollback()
                print("self-check ok: insert without source raises IntegrityError")
        return 0
    finally:
        conn.close()


if __name__ == "__main__":
    raise SystemExit(main())
