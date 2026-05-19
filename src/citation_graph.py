"""Citation graph over the in-corpus papers.

Built from OpenAlex's referenced_works field (which IDs each paper cites).
Only edges where both source and target are in our corpus are kept — these
are the "in-corpus citations" useful for Tier 5 questions.

Computes:
  - Most-cited paper in corpus (in-degree centrality)
  - Citation chains (BFS shortest path)
  - PageRank for "influence within the corpus"
"""

from __future__ import annotations

import json
import pickle
import time
from pathlib import Path

import networkx as nx
import requests


def _to_api_url(openalex_id: str) -> str:
    """Convert public openalex.org URL to api.openalex.org URL."""
    if not openalex_id:
        return ""
    # Extract the W########## identifier
    import re
    m = re.search(r"(W\d+)", openalex_id)
    if m:
        return f"https://api.openalex.org/works/{m.group(1)}"
    return openalex_id


def fetch_references_for_paper(openalex_id: str, email: str) -> list[str]:
    """Get the list of OpenAlex IDs this paper cites."""
    if not openalex_id:
        return []
    api_url = _to_api_url(openalex_id)
    try:
        r = requests.get(
            api_url, params={"mailto": email}, timeout=15,
        )
        if r.status_code != 200:
            return []
        data = r.json()
    except (requests.RequestException, json.JSONDecodeError):
        return []
    return data.get("referenced_works") or []


def build_citation_graph(
    manifest_path: Path,
    out_path: Path,
    email: str = "shivanijagannatham@gmail.com",
) -> nx.DiGraph:
    """Build a directed graph of in-corpus citations.

    Nodes: paper IDs (our short IDs).
    Edges: (source, target) means source paper cites target paper.
    """
    manifest = json.loads(manifest_path.read_text())
    openalex_to_local: dict[str, str] = {}
    local_to_meta: dict[str, dict] = {}
    for rec in manifest:
        oa_id = rec.get("openalex_id")
        if oa_id:
            openalex_to_local[oa_id] = rec["id"]
            local_to_meta[rec["id"]] = {
                "title": rec.get("title"),
                "year": rec.get("year"),
                "citation_count": rec.get("citation_count"),
            }

    G = nx.DiGraph()
    for local_id, meta in local_to_meta.items():
        G.add_node(local_id, **meta)

    print(f"fetching references for {len(openalex_to_local)} papers")
    for i, (oa_id, local_id) in enumerate(openalex_to_local.items(), 1):
        refs = fetch_references_for_paper(oa_id, email)
        in_corpus_refs = [openalex_to_local[r] for r in refs if r in openalex_to_local]
        for target in in_corpus_refs:
            G.add_edge(local_id, target)
        time.sleep(0.2)
        if i % 10 == 0:
            print(f"  [{i}/{len(openalex_to_local)}] edges so far: {G.number_of_edges()}")

    print(f"\nfinal graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")

    # Compute and store PageRank
    pagerank = nx.pagerank(G, alpha=0.85) if G.number_of_edges() > 0 else {}
    for node, score in pagerank.items():
        G.nodes[node]["pagerank"] = score

    with out_path.open("wb") as f:
        pickle.dump(G, f)
    print(f"wrote graph to {out_path}")
    return G


def load_citation_graph(path: Path) -> nx.DiGraph:
    with path.open("rb") as f:
        return pickle.load(f)


def most_cited_in_corpus(G: nx.DiGraph, top_k: int = 10) -> list[tuple[str, int, dict]]:
    """Top papers by in-degree (cited the most by other corpus papers)."""
    in_degrees = sorted(G.in_degree(), key=lambda kv: -kv[1])
    return [(node, deg, dict(G.nodes[node])) for node, deg in in_degrees[:top_k]]


def citation_path(G: nx.DiGraph, source: str, target: str) -> list[str] | None:
    """Shortest citation chain from source to target (or None)."""
    try:
        return nx.shortest_path(G, source=source, target=target)
    except nx.NetworkXNoPath:
        return None
    except nx.NodeNotFound:
        return None
