"""Keyword search (BM25) over passages. Builds instantly, so uploads are searchable right away."""

from __future__ import annotations

import math
import re
from collections import Counter

K1 = 1.5
B = 0.75
STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "do", "does", "for", "from", "has",
    "have", "how", "i", "in", "is", "it", "its", "of", "on", "or", "that", "the", "this", "to",
    "was", "were", "what", "when", "where", "which", "who", "why", "will", "with", "you",
    "your", "about", "can", "there", "these", "those", "than", "then",
})


_WORD = re.compile(r"[^\W_]+(?:[+-][^\W_]+)*")


def tokenize(text: str) -> list[str]:
    # \w covers letters in any script, so "für" and "顔認識" stay whole words.
    return [w for w in _WORD.findall(text.lower()) if w not in STOPWORDS and w != "_"]


class BM25:
    def __init__(self) -> None:
        self._docs: list[Counter[str]] = []
        self._lengths: list[int] = []
        self._df: Counter[str] = Counter()

    def add(self, texts: list[str]) -> None:
        for text in texts:
            terms = Counter(tokenize(text))
            self._docs.append(terms)
            self._lengths.append(sum(terms.values()))
            self._df.update(terms.keys())

    def __len__(self) -> int:
        return len(self._docs)

    def top(self, query: str, k: int) -> list[tuple[int, float]]:
        """(passage index, score) for the k best passages that share at least one word with the query."""
        terms = set(tokenize(query))
        n = len(self._docs)
        if not terms or not n:
            return []
        avg = sum(self._lengths) / n or 1.0
        idf = {t: math.log(1 + (n - self._df[t] + 0.5) / (self._df[t] + 0.5)) for t in terms if self._df[t]}
        scored = []
        for i, doc in enumerate(self._docs):
            score = 0.0
            for t, w in idf.items():
                tf = doc.get(t, 0)
                if tf:
                    score += w * tf * (K1 + 1) / (tf + K1 * (1 - B + B * self._lengths[i] / avg))
            if score > 0:
                scored.append((i, score))
        scored.sort(key=lambda pair: -pair[1])
        return scored[:k]

    def term_vector(self, i: int) -> dict[str, float]:
        """TF-IDF weights for one passage, used to compare documents for the map."""
        n = len(self._docs)
        return {t: tf * math.log(1 + n / self._df[t]) for t, tf in self._docs[i].items()}
