"""Tier 5 — citation-graph reasoning.

Uses NetworkX over the in-corpus citation graph. Examples:
  - "Most cited paper in corpus"   → in-degree centrality
  - "Citation chain A → Z"          → shortest path
  - "Papers building on X"          → predecessors of X (papers that cite X)
"""

from __future__ import annotations

import pickle
import re
import sqlite3
from pathlib import Path
from typing import Any

import networkx as nx

from .base import SolverContext, SolverResult, fetch_paper_meta


def _load_graph(ctx: SolverContext) -> nx.DiGraph | None:
    if ctx.citation_graph_path is None or not ctx.citation_graph_path.exists():
        return None
    with ctx.citation_graph_path.open("rb") as f:
        return pickle.load(f)


def _extract_paper_id(text: str) -> str | None:
    """Pull a paper ID like P1234abcdef from the question."""
    m = re.search(r"\bP[0-9a-f]{10}\b", text)
    return m.group(0) if m else None


def _looks_like_most_cited(q: str) -> bool:
    return bool(re.search(r"most cited|highest cited|most influential|top cited", q, re.I))


def _looks_like_path(q: str) -> bool:
    return bool(re.search(r"chain|path|from.*to|connect", q, re.I))


def _looks_like_builds_on(q: str) -> bool:
    return bool(re.search(r"build on|builds on|cite|extend|follow|successor", q, re.I))


def solve(question: str, ctx: SolverContext) -> SolverResult:
    G = _load_graph(ctx)
    if G is None or G.number_of_nodes() == 0:
        return SolverResult(
            text="Citation graph not built or empty",
            confidence=0.0, tier="T5",
        )

    conn = ctx.conn()

    if _looks_like_most_cited(question):
        in_degrees = sorted(G.in_degree(), key=lambda kv: -kv[1])
        # Top 10
        top = in_degrees[:10]
        meta_rows = fetch_paper_meta(conn, [n for n, _ in top])
        meta_by_id = {m["id"]: m for m in meta_rows}
        lines = ["In-corpus citation count (papers most cited BY other papers in this corpus):"]
        paper_ids: list[str] = []
        for pid, deg in top:
            paper_ids.append(pid)
            m = meta_by_id.get(pid, {})
            title = (m.get("title") or "")[:65]
            year = m.get("year", "?")
            cc_external = m.get("citation_count", "?")
            lines.append(f"  {deg:>3} in-corpus / {cc_external} external — {title} ({year})")
        text = "\n".join(lines)
        conn.close()
        return SolverResult(
            text=text, paper_ids=paper_ids,
            evidence=[{"paper_id": pid, "in_degree": d} for pid, d in top],
            confidence=0.95, tier="T5",
        )

    if _looks_like_path(question):
        # Two paper IDs in question → shortest path
        ids = re.findall(r"\bP[0-9a-f]{10}\b", question)
        if len(ids) >= 2:
            try:
                path = nx.shortest_path(G, source=ids[0], target=ids[1])
                meta_rows = fetch_paper_meta(conn, path)
                meta_by_id = {m["id"]: m for m in meta_rows}
                lines = [f"Shortest citation path ({len(path) - 1} hops):"]
                for pid in path:
                    m = meta_by_id.get(pid, {})
                    lines.append(f"  → {pid}: {(m.get('title') or '')[:65]}")
                conn.close()
                return SolverResult(
                    text="\n".join(lines), paper_ids=path,
                    evidence=[{"path": path}],
                    confidence=0.95, tier="T5",
                )
            except (nx.NetworkXNoPath, nx.NodeNotFound) as e:
                conn.close()
                return SolverResult(
                    text=f"No citation path found between {ids[0]} and {ids[1]}: {e}",
                    confidence=0.7, tier="T5",
                )

    if _looks_like_builds_on(question):
        target = _extract_paper_id(question)
        if target and target in G:
            successors = list(G.predecessors(target))  # papers that CITE target
            meta_rows = fetch_paper_meta(conn, successors[:20])
            lines = [f"Papers in corpus that cite {target}:"]
            for m in meta_rows:
                lines.append(f"  - {m['id']}: {(m.get('title') or '')[:65]} ({m.get('year', '?')})")
            conn.close()
            return SolverResult(
                text="\n".join(lines), paper_ids=successors,
                evidence=[{"successors": successors}],
                confidence=0.95, tier="T5",
            )

    # Fallback: PageRank — most influential by random-walk
    pagerank = nx.pagerank(G, alpha=0.85) if G.number_of_edges() > 0 else {}
    top_pr = sorted(pagerank.items(), key=lambda kv: -kv[1])[:10]
    meta_rows = fetch_paper_meta(conn, [pid for pid, _ in top_pr])
    meta_by_id = {m["id"]: m for m in meta_rows}
    lines = ["Top papers by PageRank (in-corpus influence):"]
    paper_ids = []
    for pid, score in top_pr:
        paper_ids.append(pid)
        m = meta_by_id.get(pid, {})
        lines.append(f"  {score:.4f} — {(m.get('title') or '')[:65]} ({m.get('year', '?')})")
    conn.close()
    return SolverResult(
        text="\n".join(lines), paper_ids=paper_ids,
        evidence=[{"paper_id": pid, "pagerank": score} for pid, score in top_pr],
        confidence=0.8, tier="T5",
    )
