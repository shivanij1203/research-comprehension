"""3D layout of the corpus citation graph, for the map on the web page.

Each paper is a node; an edge means one paper in the corpus cites another.
The layout is seeded so the map looks the same on every load.
"""

from __future__ import annotations

import pickle
from functools import lru_cache
from pathlib import Path
from typing import Any

import networkx as nx

SEED = 7


def _spread(pos: dict[str, Any]) -> dict[str, list[float]]:
    """Keep each paper's direction from the center but even out the distances.

    A raw spring layout packs the connected papers into a tight ball and flings
    the unconnected ones far out. Re-spacing by rank fills a sphere evenly, so
    the lines between papers stay readable.
    """
    center = [sum(p[i] for p in pos.values()) / len(pos) for i in range(3)]
    offsets = {k: [p[i] - center[i] for i in range(3)] for k, p in pos.items()}
    dist = {k: sum(v * v for v in o) ** 0.5 or 1e-9 for k, o in offsets.items()}
    ranked = sorted(dist, key=lambda k: (dist[k], k))
    out = {}
    for rank, k in enumerate(ranked):
        target = 0.25 + 0.75 * ((rank + 1) / len(ranked)) ** (1 / 3)
        out[k] = [v / dist[k] * target for v in offsets[k]]
    return out


@lru_cache(maxsize=4)
def _cached(path: str, mtime: float) -> dict[str, Any]:
    with open(path, "rb") as f:
        graph: nx.DiGraph = pickle.load(f)
    order = sorted(graph.nodes)
    pos = _spread(nx.spring_layout(graph.to_undirected(), dim=3, seed=SEED, iterations=200))
    scale = max(abs(v) for p in pos.values() for v in p) or 1.0
    index = {pid: i for i, pid in enumerate(order)}
    nodes = []
    for pid in order:
        data = graph.nodes[pid]
        nodes.append({
            "id": pid,
            "title": data.get("title") or "",
            "year": data.get("year"),
            "citations": data.get("citation_count") or 0,
            "pos": [round(float(v) / scale, 4) for v in pos[pid]],
        })
    edges = sorted([index[a], index[b]] for a, b in graph.edges)
    return {"nodes": nodes, "edges": edges}


def layout(path: Path) -> dict[str, Any]:
    """Nodes with positions in [-1, 1]^3 and edges as index pairs."""
    return _cached(str(path), path.stat().st_mtime)
