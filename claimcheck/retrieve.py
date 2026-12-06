"""Find the sentences in a cited article most likely to back (or contradict) a claim.

Three ways, so each can be measured on its own:
    bm25    keyword overlap
    embed   meaning, with the local embedding model
    hybrid  both, merged by reciprocal rank fusion
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from claimcheck.benchmark import Article
from docqa.lexical import BM25

RRF_K = 60  # standard reciprocal-rank-fusion constant
Embed = Callable[[list[str]], np.ndarray]


class ArticleIndex:
    def __init__(self, article: Article, embed: Embed | None = None):
        self.article = article
        self._bm25 = BM25()
        self._bm25.add(list(article.sentences))
        self._vectors = embed(list(article.sentences)) if embed else None
        self._embed = embed

    def bm25(self, claim: str) -> list[int]:
        return [i for i, _ in self._bm25.top(claim, len(self.article.sentences))]

    def embed(self, claim: str) -> list[int]:
        if self._vectors is None or self._embed is None:
            raise ValueError("built without an embedding model")
        scores = self._vectors @ self._embed([claim])[0]
        return [int(i) for i in np.argsort(-scores)]

    def hybrid(self, claim: str) -> list[int]:
        fused: dict[int, float] = {}
        for ranking in (self.bm25(claim), self.embed(claim)):
            for rank, i in enumerate(ranking):
                fused[i] = fused.get(i, 0.0) + 1.0 / (RRF_K + rank + 1)
        return sorted(fused, key=lambda i: -fused[i])

    def top(self, claim: str, k: int, method: str = "hybrid") -> list[int]:
        return getattr(self, method)(claim)[:k]


def recall_at(ranked: list[int], gold: frozenset[int], k: int) -> float:
    """Share of the gold evidence sentences found in the top k."""
    return len(gold.intersection(ranked[:k])) / len(gold) if gold else 0.0


def hit_at(ranked: list[int], gold: frozenset[int], k: int) -> bool:
    """At least one gold evidence sentence is in the top k."""
    return bool(gold.intersection(ranked[:k]))
