"""SQLite schema for the structured fact store.

Design notes:
  - `methodology` table is intentionally free-form (choice_name, choice_value)
    so extraction isn't constrained to a fixed enum. Hidden test set queries
    we didn't anticipate (e.g., "papers using cross-database evaluation")
    can be answered by SELECT WHERE choice_name LIKE ...
  - Every extracted fact carries (evidence_text, confidence) for grounding
    and confidence-aware composition.
  - `references` is intra-corpus only (target_paper_id refers to corpus IDs).
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS papers (
    id TEXT PRIMARY KEY,
    title TEXT,
    year INTEGER,
    venue TEXT,
    authors TEXT,
    citation_count INTEGER,
    abstract TEXT,
    n_pages INTEGER,
    extracted_at REAL
);

CREATE TABLE IF NOT EXISTS datasets (
    paper_id TEXT,
    dataset_name TEXT,
    role TEXT,                -- train / eval / pretraining / fine-tune / external
    evidence_text TEXT,
    confidence REAL,          -- 0.0 - 1.0
    FOREIGN KEY (paper_id) REFERENCES papers(id)
);
CREATE INDEX IF NOT EXISTS idx_datasets_paper ON datasets(paper_id);
CREATE INDEX IF NOT EXISTS idx_datasets_name ON datasets(dataset_name);

CREATE TABLE IF NOT EXISTS metrics (
    paper_id TEXT,
    dataset TEXT,             -- which dataset this number is on
    metric_name TEXT,         -- accuracy / f1 / precision / recall / mAP / etc.
    value REAL,
    conditions TEXT,          -- e.g., "7-class", "no augmentation"
    evidence_text TEXT,
    confidence REAL,
    FOREIGN KEY (paper_id) REFERENCES papers(id)
);
CREATE INDEX IF NOT EXISTS idx_metrics_paper ON metrics(paper_id);
CREATE INDEX IF NOT EXISTS idx_metrics_dataset ON metrics(dataset);
CREATE INDEX IF NOT EXISTS idx_metrics_name ON metrics(metric_name);

CREATE TABLE IF NOT EXISTS architectures (
    paper_id TEXT,
    family TEXT,              -- CNN / ViT / RNN / hybrid / handcrafted / GAN / transformer
    backbone TEXT,            -- VGG-16 / ResNet-50 / ViT-B/16 / etc.
    params_millions REAL,     -- model size if reported
    evidence_text TEXT,
    confidence REAL,
    FOREIGN KEY (paper_id) REFERENCES papers(id)
);
CREATE INDEX IF NOT EXISTS idx_arch_paper ON architectures(paper_id);
CREATE INDEX IF NOT EXISTS idx_arch_family ON architectures(family);

CREATE TABLE IF NOT EXISTS methodology (
    paper_id TEXT,
    choice_name TEXT,         -- free-form: "data_augmentation", "in_the_wild", etc.
    choice_value TEXT,        -- "yes"/"no" or specific value
    evidence_text TEXT,
    confidence REAL,
    FOREIGN KEY (paper_id) REFERENCES papers(id)
);
CREATE INDEX IF NOT EXISTS idx_method_paper ON methodology(paper_id);
CREATE INDEX IF NOT EXISTS idx_method_name ON methodology(choice_name);

CREATE TABLE IF NOT EXISTS sections (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    paper_id TEXT,
    section_name TEXT,
    text TEXT,
    embedding_id INTEGER,     -- index into FAISS file
    FOREIGN KEY (paper_id) REFERENCES papers(id)
);
CREATE INDEX IF NOT EXISTS idx_sections_paper ON sections(paper_id);

CREATE TABLE IF NOT EXISTS refs (
    source_paper_id TEXT,
    target_paper_id TEXT,     -- in-corpus only (or NULL for external)
    target_title TEXT,
    target_year INTEGER,
    confidence REAL,
    FOREIGN KEY (source_paper_id) REFERENCES papers(id)
);
CREATE INDEX IF NOT EXISTS idx_refs_source ON refs(source_paper_id);
CREATE INDEX IF NOT EXISTS idx_refs_target ON refs(target_paper_id);

CREATE TABLE IF NOT EXISTS field_canon (
    -- Curated list of standard FER benchmarks/datasets — used for Tier 7
    -- (negation/absence). Derived from top-20 most-cited papers' shared
    -- dataset usage on Day 3.
    name TEXT PRIMARY KEY,
    category TEXT,            -- benchmark / metric / architecture-family
    description TEXT
);

-- -- EAV fact store (added in P2) ---------------------------------------
-- One row per extracted entity instance. Replaces the four typed tables
-- above (datasets, metrics, architectures, methodology) with a single
-- evidence-carrying table keyed by entity_type from the domain profile.
-- The old typed tables remain populated alongside facts during the P2/P3
-- migration window; they will be dropped once solvers fully cut over.
-- `source` is NOT NULL with no default so every INSERT must pass it
-- explicitly. This blocks the silent failure mode where a buggy code
-- path forgets to set the source and rows land under the wrong label,
-- contaminating the P3 parity comparison.
CREATE TABLE IF NOT EXISTS facts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    paper_id TEXT,
    entity_type TEXT,         -- ontology entity type, e.g. "dataset", "metric"
    name TEXT,                -- primary identifying name of this instance
    attributes TEXT,          -- JSON object: attribute name -> value
    evidence_text TEXT,
    confidence REAL,          -- 0.0 - 1.0
    source TEXT NOT NULL,     -- which extractor produced this row
    FOREIGN KEY (paper_id) REFERENCES papers(id)
);
CREATE INDEX IF NOT EXISTS idx_facts_paper ON facts(paper_id);
CREATE INDEX IF NOT EXISTS idx_facts_type ON facts(entity_type);
CREATE INDEX IF NOT EXISTS idx_facts_source ON facts(source);

CREATE TABLE IF NOT EXISTS canon (
    -- Domain-profile-driven replacement for field_canon. Populated from
    -- the profile's canon items, or migrated from the old field_canon table.
    name TEXT PRIMARY KEY,
    category TEXT,
    description TEXT
);

CREATE TABLE IF NOT EXISTS domain_meta (
    -- Per-corpus metadata about which domain this DB is associated with.
    -- Populated when a DomainProfile is loaded into the DB.
    key TEXT PRIMARY KEY,
    value TEXT
);
"""


def init_db(db_path: Path | str) -> sqlite3.Connection:
    """Create or open the facts database with the full schema."""
    conn = sqlite3.connect(str(db_path))
    conn.executescript(SCHEMA_SQL)
    conn.commit()
    return conn


def reset_db(db_path: Path | str) -> sqlite3.Connection:
    """Drop and recreate the database. Use for clean re-extraction runs."""
    p = Path(db_path)
    if p.exists():
        p.unlink()
    return init_db(db_path)
