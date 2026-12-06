"""Load the Citation-Integrity benchmark (Sarol, Ming and Kilicoglu, Bioinformatics 2024).

Each item is one citing sentence from a biomedical paper and the single reference
article it cites, given in full. People labelled whether the sentence represents the
reference accurately and marked the reference sentences they used as evidence.

Labels are grouped the way the paper evaluates them, so results compare directly:
    ACCURATE      accurate, or accurate but citing the finding secondhand (INDIRECT)
    NOT_ACCURATE  contradicts, not substantiated, oversimplifies, misquotes, etiquette
    IRRELEVANT    the reference has nothing on the claim
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from functools import cache
from pathlib import Path

DEFAULT_ROOT = Path(os.environ.get(
    "CITATION_INTEGRITY_DIR", Path.home() / "Documents/Shivani/Projects/benchmarks/Citation-Integrity"))
LABELS = ("ACCURATE", "NOT_ACCURATE", "IRRELEVANT")
GROUP = {
    "ACCURATE": "ACCURATE", "INDIRECT": "ACCURATE", "INDIRECT_NOT_REVIEW": "ACCURATE",
    "CONTRADICT": "NOT_ACCURATE", "NOT_SUBSTANTIATE": "NOT_ACCURATE", "OVERSIMPLIFY": "NOT_ACCURATE",
    "MISQUOTE": "NOT_ACCURATE", "ETIQUETTE": "NOT_ACCURATE",
    "IRRELEVANT": "IRRELEVANT",
}
_TARGET = re.compile(r"<\|(?:multi_)?cit\|>")
_OTHER = re.compile(r"<\|other_cit\|>")


@dataclass(frozen=True)
class Article:
    id: str
    title: str
    sentences: tuple[str, ...]


@dataclass(frozen=True)
class Item:
    id: int
    claim: str               # the citing sentence, target citation shown as [CITATION]
    label: str               # one of LABELS
    fine_label: str          # the annotators' original label, or NO_EVIDENCE
    multi: bool              # the sentence cites several references at that spot
    article: Article
    gold: frozenset[int]     # indices into article.sentences used as evidence


def clean_claim(text: str) -> str:
    text = _OTHER.sub("", _TARGET.sub(" [CITATION]", text))
    return " ".join(text.split())


@cache
def _corpus(root: Path) -> dict[int, dict]:
    path = root / "Data/multivers-format/corpus.jsonl"
    return {d["doc_id"]: d for d in map(json.loads, path.open())}


def _article(doc_ids: tuple[int, ...], root: Path) -> tuple[Article, dict[tuple[int, int], int]]:
    """Paragraphs flattened into one list of sentences, plus (doc, sentence) -> flat index."""
    corpus = _corpus(root)
    sentences: list[str] = []
    where: dict[tuple[int, int], int] = {}
    for doc_id in doc_ids:
        for j, sentence in enumerate(corpus[doc_id]["abstract"]):
            where[(doc_id, j)] = len(sentences)
            sentences.append(sentence)
    title = sentences[0].lstrip("# ").strip() if sentences else ""
    return Article(id=str(doc_ids[0]), title=title, sentences=tuple(sentences)), where


def load(split: str, root: Path = DEFAULT_ROOT) -> list[Item]:
    """split is train, dev or test."""
    path = root / f"Data/multivers-format/claims-{split}.jsonl"
    articles: dict[tuple[int, ...], tuple[Article, dict[tuple[int, int], int]]] = {}
    items = []
    for row in map(json.loads, path.open()):
        doc_ids = tuple(row["cited_doc_ids"])
        if doc_ids not in articles:
            articles[doc_ids] = _article(doc_ids, root)
        article, where = articles[doc_ids]
        fine = sorted({e["label"] for v in row["evidence"].values() for e in v})
        gold = frozenset(where[(int(d), s)] for d, v in row["evidence"].items() for e in v for s in e["sentences"]
                         if (int(d), s) in where)
        fine_label = fine[0] if len(fine) == 1 else ("NO_EVIDENCE" if not fine else "+".join(fine))
        label = "IRRELEVANT" if not fine else _group(fine)
        items.append(Item(id=row["id"], claim=clean_claim(row["claim"]), label=label, fine_label=fine_label,
                          multi="<|multi_cit|>" in row["claim"], article=article, gold=gold))
    return items


def _group(fine: list[str]) -> str:
    groups = {GROUP.get(f, "NOT_ACCURATE") for f in fine}
    # A claim with any inaccuracy counts as inaccurate; the benchmark rarely mixes labels.
    return "NOT_ACCURATE" if "NOT_ACCURATE" in groups else groups.pop()
