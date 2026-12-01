"""Scoring for the document Q&A eval. No models involved."""

from __future__ import annotations

from dataclasses import dataclass

import pytest

from docqa.evaluate import judge_citations, score_retrieval, summarize


@dataclass(frozen=True)
class _Doc:
    name: str


@dataclass(frozen=True)
class _Hit:
    doc: _Doc
    score: float


def hits(*pairs):
    return [_Hit(_Doc(f"{pid}.pdf"), s) for pid, s in pairs]


ANSWERABLE = {"id": "A01", "kind": "answerable", "gold_paper": "P1"}
UNANSWERABLE = {"id": "U01", "kind": "unanswerable", "gold_paper": None}


def test_gold_paper_first_counts_for_recall_at_1_and_8():
    r = score_retrieval(ANSWERABLE, hits(("P1", 0.8), ("P2", 0.7)), floor=0.6, seconds=1.0)
    assert r["hit_at_1"] and r["hit_at_k"] and r["correct_decision"]


def test_gold_paper_lower_down_counts_for_recall_at_k_only():
    r = score_retrieval(ANSWERABLE, hits(("P2", 0.8), ("P1", 0.7)), floor=0.6, seconds=1.0)
    assert not r["hit_at_1"] and r["hit_at_k"]


def test_answerable_question_below_the_floor_is_a_wrong_decision():
    r = score_retrieval(ANSWERABLE, hits(("P1", 0.5)), floor=0.6, seconds=1.0)
    assert r["hit_at_k"] and not r["correct_decision"]


def test_unanswerable_question_is_right_when_declined():
    assert score_retrieval(UNANSWERABLE, hits(("P3", 0.5)), floor=0.6, seconds=1.0)["correct_decision"]
    assert score_retrieval(UNANSWERABLE, [], floor=0.6, seconds=1.0)["correct_decision"]
    assert not score_retrieval(UNANSWERABLE, hits(("P3", 0.7)), floor=0.6, seconds=1.0)["correct_decision"]


def test_summary_reports_rates_and_latency():
    rows = [
        score_retrieval(ANSWERABLE, hits(("P1", 0.8)), floor=0.6, seconds=1.0),
        score_retrieval(ANSWERABLE, hits(("P2", 0.8), ("P1", 0.7)), floor=0.6, seconds=3.0),
        score_retrieval(UNANSWERABLE, hits(("P3", 0.5)), floor=0.6, seconds=2.0),
    ]
    s = summarize(rows)
    assert s["answerable"] == 2 and s["unanswerable"] == 1
    assert s["recall_at_1"] == pytest.approx(0.5) and s["recall_at_k"] == pytest.approx(1.0)
    assert s["declined_unanswerable"] == pytest.approx(1.0)
    assert s["latency_p50_s"] == pytest.approx(2.0)


class JudgeLLM:
    def __init__(self, verdicts):
        self.verdicts = list(verdicts)

    def call(self, model, system, user, max_tokens=1024, temperature=0.0):
        @dataclass
        class R:
            text: str
            cost_usd: float = 0.001
        return R(self.verdicts.pop(0))


def test_citation_judge_counts_supported_sources():
    citations = [{"snippet": "Refunds take five days."}, {"snippet": "Orders ship on Mondays."}]
    out = judge_citations("When are refunds paid?", "Refunds take five days [1][2].", citations,
                          JudgeLLM(['{"supported": true}', '{"supported": false}']))
    assert out["supported"] == 1 and out["checked"] == 2


def test_unparseable_judge_reply_counts_as_unsupported():
    out = judge_citations("q", "a [1]", [{"snippet": "x"}], JudgeLLM(["I think so"]))
    assert out["supported"] == 0 and out["checked"] == 1
