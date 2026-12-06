"""Decide whether a cited article supports a citing sentence, and prove it with a quote.

The model sees the claim and numbered sentences from the cited article. It must
answer in JSON with a verdict and, for anything but "not found", the exact sentence
it relied on. Code then checks that quote really is in the article: a verdict whose
quote can't be found is not trusted, and the claim is sent to a person instead.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Protocol

from claimcheck.benchmark import Article

VERDICTS = {"supported": "ACCURATE", "not_supported": "NOT_ACCURATE", "not_found": "IRRELEVANT"}
PROBLEMS = ("contradicted", "overstated", "not_substantiated", "misquoted", "none")
CONTEXT = 1          # neighbouring sentences shown around each retrieved one
NEEDS_REVIEW = "NEEDS_REVIEW"

SYSTEM = """You check whether a scientific article supports a sentence that cites it.

You get the citing sentence (the citation is marked [CITATION]) and numbered sentences from the cited article.
Judge only the part of the citing sentence that the citation is responsible for. If the sentence cites several
sources at that spot, the article may cover only part of it; judge whether what it does cover is represented accurately.

Answer with JSON only:
{"verdict": "supported" | "not_supported" | "not_found",
 "problem": "contradicted" | "overstated" | "not_substantiated" | "misquoted" | "none",
 "quote": "the single article sentence your verdict rests on, copied exactly",
 "reason": "one short sentence"}

- supported: the article states what the citing sentence attributes to it.
- not_supported: the article addresses the topic but the citing sentence gets it wrong: it contradicts the
  article (contradicted), claims more certainty, scope or generality than the article shows (overstated),
  has no backing in it (not_substantiated), or misstates a number, term or finding (misquoted).
- not_found: none of the given sentences address what the citing sentence says. Use "" for quote."""


class LLM(Protocol):
    def call(self, model: str, system: str, user: str, max_tokens: int = 1024, temperature: float = 0.0) -> Any: ...


@dataclass(frozen=True)
class Judgment:
    label: str            # ACCURATE | NOT_ACCURATE | IRRELEVANT | NEEDS_REVIEW
    verdict: str          # the model's own word, or "unparseable"
    problem: str
    quote: str
    quote_found: bool
    reason: str
    cost_usd: float


def evidence_block(article: Article, picked: list[int], context: int = CONTEXT) -> str:
    """The picked sentences plus their neighbours, in article order, numbered by position."""
    shown = sorted({j for i in picked for j in range(i - context, i + context + 1) if 0 <= j < len(article.sentences)})
    lines, last = [], None
    for j in shown:
        if last is not None and j != last + 1:
            lines.append("...")
        lines.append(f"[{j}] {article.sentences[j]}")
        last = j
    return "\n".join(lines)


def _normal(text: str) -> str:
    return re.sub(r"[^a-z0-9%.]+", " ", text.lower()).strip()


def quote_in(article: Article, quote: str) -> bool:
    """True when the quote (ignoring case, spacing and punctuation) appears in the article."""
    q = _normal(re.sub(r"^\[\d+\]\s*", "", quote))
    if len(q) < 12:
        return False
    return q in _normal(" ".join(article.sentences))


def parse(text: str) -> dict[str, Any] | None:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)  # local reasoning models
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    return data if data.get("verdict") in VERDICTS else None


def judge(claim: str, article: Article, picked: list[int] | None, llm: LLM, model: str,
          require_quote: bool = True) -> Judgment:
    """picked=None sends the whole article."""
    evidence = evidence_block(article, picked) if picked is not None else \
        "\n".join(f"[{j}] {s}" for j, s in enumerate(article.sentences))
    user = f"Cited article: {article.title}\n\nArticle sentences:\n{evidence}\n\nCiting sentence: {claim}"
    resp = llm.call(model, SYSTEM, user, max_tokens=400)
    data = parse(resp.text)
    if data is None:
        return Judgment(NEEDS_REVIEW, "unparseable", "none", "", False, "", resp.cost_usd)
    label = VERDICTS[data["verdict"]]
    quote = str(data.get("quote") or "")
    found = quote_in(article, quote) if quote else False
    if require_quote and label != "IRRELEVANT" and not found:
        label = NEEDS_REVIEW  # a verdict it can't point to in the article isn't shown as fact
    problem = data.get("problem") if data.get("problem") in PROBLEMS else "none"
    return Judgment(label, data["verdict"], problem, quote, found, str(data.get("reason") or ""), resp.cost_usd)
