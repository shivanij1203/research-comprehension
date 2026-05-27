"""Migrate FER-era typed tables into the EAV facts store.

Usage:
    python scripts/migrate_to_facts.py
    python scripts/migrate_to_facts.py --force      # re-migrate, clearing new tables
    python scripts/migrate_to_facts.py --db path/to/facts.db

The script refuses to run if the new tables already hold data, so it is
safe to run repeatedly. Pass --force to clear and re-migrate.

See docs/RFC-domain-general.md sections 6 and 9.
"""

from __future__ import annotations

import argparse
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.migration import (  # noqa: E402
    clear_new_tables,
    migrate,
    new_tables_row_count,
)
from src.schema import init_db  # noqa: E402

DATA = ROOT / "data"


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Copy old-schema rows into the EAV facts and canon tables."
    )
    parser.add_argument("--db", default=str(DATA / "facts.db"),
                        help="SQLite database to migrate in place.")
    parser.add_argument("--force", action="store_true",
                        help="Clear and re-run the migration even if the new "
                             "tables already hold data.")
    args = parser.parse_args()

    db_path = Path(args.db)
    if not db_path.exists():
        print(f"error: database not found: {db_path}", file=sys.stderr)
        return 1

    # init_db creates any missing tables (idempotent CREATE TABLE IF NOT EXISTS),
    # so an old facts.db gets the new facts/canon/domain_meta tables added on
    # first run.
    conn = init_db(db_path)
    try:
        existing = new_tables_row_count(conn)
        if existing > 0:
            if not args.force:
                print(
                    f"new tables already hold {existing} rows; pass --force to "
                    "clear and re-migrate.",
                    file=sys.stderr,
                )
                return 1
            print(f"--force: clearing {existing} existing rows from new tables")
            clear_new_tables(conn)

        stats = migrate(conn)
    finally:
        conn.close()

    print()
    print(f"  datasets:      {stats.datasets:>6} -> facts (entity_type=dataset)")
    print(f"  metrics:       {stats.metrics:>6} -> facts (entity_type=metric)")
    print(f"  architectures: {stats.architectures:>6} -> facts (entity_type=architecture)")
    print(f"  methodology:   {stats.methodology:>6} -> facts (entity_type=methodology)")
    print(f"  field_canon:   {stats.canon:>6} -> canon")
    print()
    print(f"total facts rows: {stats.total_facts}")
    print(f"wrote to {db_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
