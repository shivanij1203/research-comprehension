"""Find a PDF's title from its first page: usually the largest text on it."""

from __future__ import annotations

import re
from collections import Counter
from typing import Any

MAX_TITLE_LINES = 6
LARGER_THAN_BODY = 1.1      # a title is at least this much bigger than the body text
SAME_SIZE = 0.6             # points; lines this close in size belong together
TOP_OF_PAGE = 0.7           # titles sit in the upper part of the page

# Not titles: leftovers from templates and word processors, journal banners, and repository notices.
JUNK_TITLE = re.compile(
    r"latex|paper title|untitled|microsoft word|\.docx?\b|\.pdf\b|archive ouverte|^title$|^pone\.\d"
    r"|manuscript no|draft version|available (?:online|at)|sciencedirect|https?://|proper attribution"
    r"|(?:published|accepted|author.s) version|^ieee trans|^(?:international )?journal of\b|^contents\b",
    re.IGNORECASE,
)

_HOMEPAGE = re.compile(r"journal home ?page", re.IGNORECASE)


def looks_like_title(text: str, max_words: int = 20) -> bool:
    """A few words, mostly letters: not a page number, a header code or a notice."""
    return (3 <= len(text.split()) <= max_words and sum(ch.isalpha() for ch in text) > len(text) * 0.6
            and not JUNK_TITLE.search(text))


def _lines(page: Any) -> list[tuple[float, str]]:
    """(font size, text) for each horizontal line near the top. Sideways text, like the arXiv stamp, is left out."""
    limit = page.rect.height * TOP_OF_PAGE
    return [(max(s["size"] for s in line["spans"]), text)
            for block in page.get_text("dict")["blocks"] for line in block.get("lines", [])
            if abs(line["dir"][1]) < 0.1 and line["bbox"][1] < limit
            and (text := " ".join("".join(s["text"] for s in line["spans"]).replace("\u00ad", "").split()))]


def _join(first: str, second: str) -> str:
    if not first.endswith("-"):
        return f"{first} {second}"
    word = first.split()[-1][:-1]
    split_word = second[0].islower() or (word.isupper() and second.split()[0].isupper())
    return (first[:-1] if split_word else first) + second


def _runs(lines: list[tuple[float, str]]) -> list[tuple[float, str]]:
    """Merge neighbouring lines of the same size, so a wrapped title comes back whole."""
    runs: list[tuple[float, str, int]] = []
    for size, text in lines:
        if runs and abs(runs[-1][0] - size) <= SAME_SIZE and runs[-1][2] < MAX_TITLE_LINES:
            last_size, last, count = runs[-1]
            runs = [*runs[:-1], (last_size, _join(last, text), count + 1)]
        else:
            runs = [*runs, (size, text, 1)]
    return [(size, text) for size, text, _ in runs]


def title_from_layout(page: Any) -> str:
    """The largest title-like text on the page, or "" when nothing stands out from the body."""
    lines = _lines(page)
    if not lines:
        return ""
    by_size: Counter[float] = Counter()
    for size, text in lines:
        by_size[round(size, 1)] += len(text)
    body = by_size.most_common(1)[0][0]
    runs = _runs(lines)
    following = [text for _, text in runs[1:]] + [""]
    larger = [run for run, after in zip(runs, following)
              if run[0] >= body * LARGER_THAN_BODY and not _HOMEPAGE.match(after)]   # a journal's name sits above its homepage
    return next((text for _, text in sorted(larger, key=lambda run: -run[0]) if looks_like_title(text, max_words=40)), "")
