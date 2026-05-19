"""Shared types and helpers for all tier solvers."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class SolverResult:
    """Output of any tier solver."""

    text: str
    paper_ids: list[str] = field(default_factory=list)
    evidence: list[dict[str, Any]] = field(default_factory=list)
    # confidence: 0.0-1.0; aggregate over evidence confidence + reasoning quality
    confidence: float = 1.0
    cost_usd: float = 0.0
    cached: bool = False
    tier: str = ""
    sql_used: str | None = None  # for transparency in defense interview


@dataclass
class SolverContext:
    """Shared context handed to every solver."""

    db_path: Path
    citation_graph_path: Path | None = None
    faiss_index_dir: Path | None = None
    llm_client: Any = None  # LLMClient — typed loosely to avoid circular import
    budget_tier: str = "default"  # "0", "1", "5", "20" or "default"

    def conn(self) -> sqlite3.Connection:
        """Open a fresh SQLite connection. Caller is responsible for closing."""
        return sqlite3.connect(str(self.db_path))


def fetch_paper_meta(conn: sqlite3.Connection, paper_ids: list[str]) -> list[dict[str, Any]]:
    """Look up titles + years for a list of paper IDs."""
    if not paper_ids:
        return []
    placeholders = ",".join("?" * len(paper_ids))
    rows = conn.execute(
        f"SELECT id, title, year, citation_count FROM papers WHERE id IN ({placeholders})",
        paper_ids,
    ).fetchall()
    return [
        {"id": r[0], "title": r[1], "year": r[2], "citation_count": r[3]}
        for r in rows
    ]


def format_paper_citation(paper_meta: dict[str, Any]) -> str:
    """Format a paper for inline citation: [Title (Year), N cites]"""
    title = (paper_meta.get("title") or "").strip()
    if len(title) > 80:
        title = title[:77] + "..."
    year = paper_meta.get("year") or "?"
    return f"{title} ({year})"
