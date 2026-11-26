"""Search passages, and lay the documents out as a map.

Two stages, so uploads are searchable the moment they're read:
  1. Keyword search (BM25) picks a few dozen candidate passages. No model, instant.
  2. The embedding model scores only those candidates by meaning. Vectors are
     kept, so a passage is embedded at most once per session.

Embedding every passage up front measured 3 to 8 passages a second on a laptop
CPU, which is 15 to 45 minutes for 100 documents. Embedding ~30 per question
keeps uploads under a minute and answers fast. The cost: a question sharing no
words with the documents finds nothing.
"""

from __future__ import annotations

import math
import threading
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import networkx as nx
import numpy as np

from docqa.ingest import Chunk, Document
from docqa.lexical import BM25

Embedder = Callable[[list[str]], np.ndarray]

CANDIDATES = 30        # passages keyword search hands to the embedding model per question
LINKS_PER_DOC = 2      # each document joins its two closest neighbours on the map
LAYOUT_SEED = 7


@dataclass(frozen=True)
class Hit:
    doc: Document
    chunk: Chunk
    score: float       # cosine similarity from the embedding model, higher is closer


class PassageIndex:
    def __init__(self, embed: Embedder, candidates: int = CANDIDATES):
        self._embed = embed
        self._candidates = candidates
        self.docs: dict[str, Document] = {}
        self._chunks: list[Chunk] = []
        self._bm25 = BM25()
        self._vectors: dict[int, np.ndarray] = {}
        # Reading (a background thread) and questions (request threads) share this index.
        self._lock = threading.RLock()

    def add(self, docs: list[Document], chunks: list[Chunk]) -> None:
        """Add documents and their passages. A document already here is ignored."""
        with self._lock:
            self._add(docs, chunks)

    def has(self, doc_id: str) -> Document | None:
        with self._lock:
            return self.docs.get(doc_id)

    def _add(self, docs: list[Document], chunks: list[Chunk]) -> None:
        new_docs = [d for d in docs if d.id not in self.docs]
        keep = {d.id for d in new_docs}
        new_chunks = [c for c in chunks if c.doc_id in keep]
        self.docs.update({d.id: d for d in new_docs})
        self._chunks = self._chunks + new_chunks
        self._bm25.add([f"{self.docs[c.doc_id].title} {c.text}" for c in new_chunks])

    def __len__(self) -> int:
        with self._lock:
            return len(self._chunks)

    def _vectors_for(self, ids: list[int]) -> np.ndarray:
        missing = [i for i in ids if i not in self._vectors]
        if missing:
            fresh = np.asarray(self._embed([self._chunks[i].text for i in missing]), dtype=np.float32)
            self._vectors.update(zip(missing, fresh))
        return np.vstack([self._vectors[i] for i in ids])

    def search(self, query: str, k: int = 8) -> list[Hit]:
        with self._lock:
            return self._search(query, k)

    def _search(self, query: str, k: int) -> list[Hit]:
        candidates = [i for i, _ in self._bm25.top(query, self._candidates)]
        if not candidates:
            return []
        q = np.asarray(self._embed([query]), dtype=np.float32)[0]
        scores = self._vectors_for(candidates) @ q
        order = np.argsort(-scores)[:k]
        return [Hit(self.docs[self._chunks[candidates[j]].doc_id], self._chunks[candidates[j]], float(scores[j]))
                for j in order]

    def _doc_terms(self) -> dict[str, dict[str, float]]:
        totals: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
        for i, chunk in enumerate(self._chunks):
            for term, weight in self._bm25.term_vector(i).items():
                totals[chunk.doc_id][term] += weight
        return totals

    @staticmethod
    def _cosine(a: dict[str, float], b: dict[str, float]) -> float:
        dot = sum(w * b.get(t, 0.0) for t, w in a.items())
        norm = math.sqrt(sum(w * w for w in a.values())) * math.sqrt(sum(w * w for w in b.values()))
        return dot / norm if norm else 0.0

    def graph(self) -> dict[str, Any]:
        """Nodes with 3D positions in [-1, 1]; edges join documents that share vocabulary."""
        with self._lock:
            return self._graph()

    def _graph(self) -> dict[str, Any]:
        ids = list(self.docs)
        if not ids:
            return {"nodes": [], "edges": []}
        terms = self._doc_terms()
        sims = np.array([[self._cosine(terms[a], terms[b]) for b in ids] for a in ids])
        edges: set[tuple[int, int]] = set()
        for i in range(len(ids)):
            near = [int(j) for j in np.argsort(-sims[i]) if int(j) != i and sims[i, j] > 0][:LINKS_PER_DOC]
            edges.update(tuple(sorted((i, j))) for j in near)
        g = nx.Graph()
        g.add_nodes_from(range(len(ids)))
        g.add_weighted_edges_from((i, j, float(sims[i, j])) for i, j in edges)
        pos = nx.spring_layout(g, dim=3, seed=LAYOUT_SEED)
        scale = max(abs(v) for p in pos.values() for v in p) or 1.0
        nodes = []
        for i, doc_id in enumerate(ids):
            doc = self.docs[doc_id]
            pages = len(doc.pages)
            nodes.append({
                "id": doc_id, "title": doc.title, "year": None, "citations": pages,
                "subtitle": f"{doc.name} · {pages} page{'s' if pages != 1 else ''}",
                "pos": [round(float(v) / scale, 4) for v in pos[i]],
            })
        return {"nodes": nodes, "edges": sorted([list(e) for e in edges])}
