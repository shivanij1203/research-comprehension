"""Pick the part of a passage that backs a claim, so a source preview shows the evidence."""

from __future__ import annotations

import re

# [1], [1, 2], [1; 2], [1-3], [Passage 2]: the forms models use when told to cite by number.
_CITE = re.compile(r"\[(?:passages?\s*)?(\d+(?:\s*[,;\u2013-]\s*\d+)*)\]", re.IGNORECASE)
_SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+(?!\[)|\n+")   # a citation after the full stop stays with its sentence
_TERM = re.compile(r"\d+(?:[.,]\d+)*|[^\W\d_]{3,}")
_COMMON = frozenset({
    "and", "are", "but", "for", "from", "has", "have", "its", "not", "than", "that",
    "the", "their", "them", "then", "these", "they", "this", "was", "were", "which", "with",
})
NUMBER_WEIGHT = 3   # a matching figure is stronger evidence than a matching word


def cited_numbers(text: str) -> list[int]:
    """Passage numbers in order of first mention, with ranges like 1-3 expanded."""
    out: list[int] = []
    for group in _CITE.findall(text):
        for part in re.split(r"\s*[,;]\s*", group):
            bounds = [int(x) for x in re.split(r"\s*[\u2013-]\s*", part)]
            for n in range(bounds[0], bounds[-1] + 1) if bounds[-1] - bounds[0] < 20 else bounds:
                if n not in out:
                    out.append(n)
    return out


def claims_citing(answer: str, number: int) -> str:
    """The sentences of an answer that cite this passage number."""
    return " ".join(s for s in _SENTENCE_BREAK.split(answer) if number in cited_numbers(s))


def _weights(claim: str) -> dict[str, int]:
    terms = set(_TERM.findall(_CITE.sub(" ", claim).lower())) - _COMMON
    return {t: NUMBER_WEIGHT if t[0].isdigit() else 1 for t in terms}


def preview(passage: str, claim: str, size: int) -> str:
    """The stretch of passage, at most size characters, sharing the most with the claim."""
    if len(passage) <= size:
        return passage
    weights = _weights(claim)
    found = [(m.start(), m.end(), m.group()) for m in _TERM.finditer(passage.lower()) if m.group() in weights]
    words = [(m.start(), m.end()) for m in re.finditer(r"\S+", passage)]

    def score(start: int) -> int:
        return sum(weights[t] for t in {t for a, b, t in found if a >= start and b <= start + size})

    starts = [a for a, _ in words if a + size <= len(passage)] or [0]
    scores = [score(a) for a in starts]
    best = max(scores)
    tied = [a for a, s in zip(starts, scores) if s == best]
    start = tied[len(tied) // 2] if best else 0   # the middle of the tie keeps context on both sides
    end = max((b for a, b in words if a >= start and b <= start + size), default=start + size)
    return ("…" if start else "") + passage[start:end]
