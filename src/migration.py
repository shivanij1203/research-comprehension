"""Migrate FER-era typed tables into the EAV facts store.

Copies rows from `datasets`, `metrics`, `architectures`, and `methodology`
into `facts`, and from `field_canon` into `canon`. The old tables stay
populated alongside the new ones during the P2/P3 transition; solvers cut
over to `facts` and the old tables are dropped only after the regression
checkpoint passes.

See docs/RFC-domain-general.md sections 6 and 9.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass


# Maps a domain-agnostic INSERT against the facts table.
# Every row carries an explicit `source` label so the P3 parity comparison
# can filter migrated rows from profile-extractor rows.
_INSERT_FACT = (
    "INSERT INTO facts (paper_id, entity_type, name, attributes, "
    "evidence_text, confidence, source) VALUES (?, ?, ?, ?, ?, ?, ?)"
)

MIGRATION_SOURCE = "fer_migration"


@dataclass(frozen=True)
class MigrationStats:
    """Row counts copied from each source table."""

    datasets: int = 0
    metrics: int = 0
    architectures: int = 0
    methodology: int = 0
    canon: int = 0

    @property
    def total_facts(self) -> int:
        return self.datasets + self.metrics + self.architectures + self.methodology


def _attrs_json(d: dict[str, object]) -> str:
    """Drop None values and dump to compact JSON with sorted keys.

    Sorted keys make the output deterministic so spot-check tests can compare
    strings directly. Dropping None keeps the stored JSON tight.
    """
    clean = {k: v for k, v in d.items() if v is not None}
    return json.dumps(clean, sort_keys=True, ensure_ascii=False)


def migrate(conn: sqlite3.Connection) -> MigrationStats:
    """Copy old-schema rows into the facts and canon tables.

    Caller is responsible for ensuring the new tables are empty before calling
    (the migrate_to_facts script enforces this and offers --force to clear).
    Calling twice without a clear in between would insert duplicate rows.
    """
    # datasets -> facts
    ds_rows = conn.execute(
        "SELECT paper_id, dataset_name, role, evidence_text, confidence "
        "FROM datasets"
    ).fetchall()
    conn.executemany(
        _INSERT_FACT,
        [
            (
                paper_id,
                "dataset",
                name,
                _attrs_json({"role": role}),
                evidence,
                conf,
                MIGRATION_SOURCE,
            )
            for paper_id, name, role, evidence, conf in ds_rows
        ],
    )

    # metrics -> facts
    m_rows = conn.execute(
        "SELECT paper_id, dataset, metric_name, value, conditions, "
        "evidence_text, confidence FROM metrics"
    ).fetchall()
    conn.executemany(
        _INSERT_FACT,
        [
            (
                paper_id,
                "metric",
                metric_name,
                _attrs_json(
                    {"dataset": dataset, "value": value, "conditions": conditions}
                ),
                evidence,
                conf,
                MIGRATION_SOURCE,
            )
            for paper_id, dataset, metric_name, value, conditions, evidence, conf in m_rows
        ],
    )

    # architectures -> facts. The "name" field gets the backbone if known,
    # else the family, so single-name lookups still find the row.
    a_rows = conn.execute(
        "SELECT paper_id, family, backbone, params_millions, evidence_text, "
        "confidence FROM architectures"
    ).fetchall()
    conn.executemany(
        _INSERT_FACT,
        [
            (
                paper_id,
                "architecture",
                backbone or family or "",
                _attrs_json(
                    {
                        "family": family,
                        "backbone": backbone,
                        "params_millions": params_m,
                    }
                ),
                evidence,
                conf,
                MIGRATION_SOURCE,
            )
            for paper_id, family, backbone, params_m, evidence, conf in a_rows
        ],
    )

    # methodology -> facts. The choice_name becomes the primary name; the
    # choice_value is the single "value" attribute.
    method_rows = conn.execute(
        "SELECT paper_id, choice_name, choice_value, evidence_text, confidence "
        "FROM methodology"
    ).fetchall()
    conn.executemany(
        _INSERT_FACT,
        [
            (
                paper_id,
                "methodology",
                choice_name,
                _attrs_json({"value": choice_value}),
                evidence,
                conf,
                MIGRATION_SOURCE,
            )
            for paper_id, choice_name, choice_value, evidence, conf in method_rows
        ],
    )

    # field_canon -> canon (direct map, idempotent via PRIMARY KEY).
    canon_rows = conn.execute(
        "SELECT name, category, description FROM field_canon"
    ).fetchall()
    conn.executemany(
        "INSERT OR REPLACE INTO canon (name, category, description) "
        "VALUES (?, ?, ?)",
        canon_rows,
    )

    conn.commit()
    return MigrationStats(
        datasets=len(ds_rows),
        metrics=len(m_rows),
        architectures=len(a_rows),
        methodology=len(method_rows),
        canon=len(canon_rows),
    )


def clear_new_tables(conn: sqlite3.Connection) -> None:
    """Delete all rows from the new (EAV) tables. Used by --force in the CLI."""
    conn.execute("DELETE FROM facts")
    conn.execute("DELETE FROM canon")
    conn.execute("DELETE FROM domain_meta")
    conn.commit()


def new_tables_row_count(conn: sqlite3.Connection) -> int:
    """Total rows across the new tables. Zero means a fresh migration is safe."""
    n_facts = conn.execute("SELECT COUNT(*) FROM facts").fetchone()[0]
    n_canon = conn.execute("SELECT COUNT(*) FROM canon").fetchone()[0]
    n_meta = conn.execute("SELECT COUNT(*) FROM domain_meta").fetchone()[0]
    return n_facts + n_canon + n_meta
