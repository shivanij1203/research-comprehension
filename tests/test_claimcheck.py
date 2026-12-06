"""Claim checking: benchmark parsing, search, the quote rule, and scoring. Models are faked."""

from __future__ import annotations

import json

import numpy as np
import pytest
from test_docqa import _Resp

from claimcheck.benchmark import Article, clean_claim, load
from claimcheck.judge import NEEDS_REVIEW, evidence_block, judge, parse, quote_in
from claimcheck.metrics import f1_scores, summarize
from claimcheck.retrieve import ArticleIndex, hit_at, recall_at

ARTICLE = Article(id="1", title="Carnitine and atherosclerosis", sentences=(
    "# Carnitine and atherosclerosis",
    "Gut microbes convert dietary carnitine into TMAO.",
    "Mice fed carnitine developed 2.1-fold more plaque than controls.",
    "Antibiotics suppressed TMAO production in these mice.",
    "No effect was seen in germ-free animals.",
))


class FakeJudge:
    def __init__(self, reply: dict | str):
        self.reply = reply if isinstance(reply, str) else json.dumps(reply)
        self.users: list[str] = []

    def call(self, model, system, user, max_tokens=1024, temperature=0.0):
        self.users.append(user)
        return _Resp(self.reply)


def test_claim_markers_are_cleaned():
    assert clean_claim("TMAO rises <|cit|>. Others agree <|other_cit|>.") == "TMAO rises [CITATION]. Others agree ."


def test_loader_maps_labels_and_evidence(tmp_path):
    data = tmp_path / "Data/multivers-format"
    data.mkdir(parents=True)
    (data / "corpus.jsonl").write_text("\n".join(json.dumps(d) for d in [
        {"doc_id": 1, "title": "", "abstract": ["# Paper"]},
        {"doc_id": 2, "title": "", "abstract": ["First finding.", "Second finding."]},
    ]))
    rows = [
        {"id": 0, "claim": "A <|cit|>", "evidence": {"2": [{"sentences": [1], "label": "ACCURATE"}]}, "cited_doc_ids": [1, 2]},
        {"id": 1, "claim": "B <|multi_cit|>", "evidence": {"2": [{"sentences": [0], "label": "OVERSIMPLIFY"}]}, "cited_doc_ids": [1, 2]},
        {"id": 2, "claim": "C <|cit|>", "evidence": {}, "cited_doc_ids": [1, 2]},
        {"id": 3, "claim": "D <|cit|>", "evidence": {"2": [{"sentences": [0], "label": "INDIRECT"}]}, "cited_doc_ids": [1, 2]},
    ]
    (data / "claims-dev.jsonl").write_text("\n".join(map(json.dumps, rows)))
    items = load("dev", tmp_path)
    assert [i.label for i in items] == ["ACCURATE", "NOT_ACCURATE", "IRRELEVANT", "ACCURATE"]
    assert items[0].gold == {2} and items[0].article.sentences[2] == "Second finding."
    assert items[1].multi and not items[0].multi
    assert items[0].article.title == "Paper"


def test_search_finds_the_matching_sentence():
    def embed(texts):  # bag of characters, enough to rank by overlap
        out = np.zeros((len(texts), 26))
        for r, t in enumerate(texts):
            for ch in t.lower():
                if "a" <= ch <= "z":
                    out[r, ord(ch) - 97] += 1
        return out / np.linalg.norm(out, axis=1, keepdims=True)

    index = ArticleIndex(ARTICLE, embed)
    for method in ("bm25", "embed", "hybrid"):
        assert len(index.top("antibiotics suppressed TMAO", 2, method)) == 2
    assert index.top("antibiotics suppressed TMAO", 1, "bm25") == [3]
    assert hit_at([3, 1], frozenset({1}), 2) and not hit_at([3, 1], frozenset({1}), 1)
    assert recall_at([3, 1], frozenset({1, 4}), 2) == 0.5


def test_evidence_shows_neighbours_in_order_with_gaps():
    block = evidence_block(ARTICLE, [4, 1], context=0)
    assert block.splitlines() == ["[1] Gut microbes convert dietary carnitine into TMAO.", "...",
                                  "[4] No effect was seen in germ-free animals."]


def test_quote_must_really_be_in_the_article():
    assert quote_in(ARTICLE, "[2] Mice fed carnitine developed 2.1-fold more plaque than controls")
    assert not quote_in(ARTICLE, "Mice fed carnitine developed 3-fold more plaque than controls.")
    assert not quote_in(ARTICLE, "TMAO")  # too short to prove anything


def test_supported_verdict_with_a_real_quote_is_kept():
    llm = FakeJudge({"verdict": "supported", "problem": "none", "reason": "states it",
                     "quote": "Antibiotics suppressed TMAO production in these mice."})
    j = judge("Antibiotics block TMAO [CITATION].", ARTICLE, [3], llm, "m")
    assert j.label == "ACCURATE" and j.quote_found
    assert "Citing sentence: Antibiotics block TMAO [CITATION]." in llm.users[0]


def test_verdict_with_an_invented_quote_goes_to_a_person():
    llm = FakeJudge({"verdict": "supported", "problem": "none", "quote": "Carnitine cured all mice.", "reason": ""})
    assert judge("Carnitine cures mice [CITATION].", ARTICLE, [2], llm, "m").label == NEEDS_REVIEW
    # unless the quote rule is turned off, which the evaluation does to measure what it adds
    assert judge("Carnitine cures mice [CITATION].", ARTICLE, [2], llm, "m", require_quote=False).label == "ACCURATE"


def test_not_found_needs_no_quote_and_garbage_needs_review():
    assert judge("x [CITATION]", ARTICLE, [1], FakeJudge({"verdict": "not_found", "quote": ""}), "m").label == "IRRELEVANT"
    assert judge("x [CITATION]", ARTICLE, [1], FakeJudge("I think it's fine"), "m").label == NEEDS_REVIEW


def test_reasoning_blocks_are_ignored():
    assert parse('<think>{"verdict": "nope"}</think>{"verdict": "not_found"}')["verdict"] == "not_found"


def test_scores_match_hand_counts():
    gold = ["ACCURATE", "ACCURATE", "NOT_ACCURATE", "IRRELEVANT"]
    pred = ["ACCURATE", "NOT_ACCURATE", "NOT_ACCURATE", NEEDS_REVIEW]
    s = f1_scores(gold, pred)
    assert s["micro_f1"] == 0.5
    assert s["per_label"]["NOT_ACCURATE"] == {"precision": 0.5, "recall": 1.0, "f1": 0.667, "support": 1}
    summary = summarize(gold, pred)
    assert summary["answered_share"] == 0.75
    assert summary["when_answered"]["micro_f1"] == pytest.approx(0.667, abs=1e-3)
