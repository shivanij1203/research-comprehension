"""Web UI tests. The pipeline is faked, so nothing here calls the API."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.serialize import split_answer
from app.server import create_app

DATA = Path(__file__).resolve().parent.parent / "data"


@dataclass
class _Final:
    text: str
    citations: list = field(default_factory=list)
    confidence: float = 0.8


@dataclass
class _Router:
    primary: str = "T2"
    fallbacks: list = field(default_factory=lambda: ["T6"])
    reasoning: str = "counts across the corpus"
    confidence: float = 1.0
    sub_category: str | None = None


@dataclass
class _Solver:
    tier: str = "T2"
    evidence: list = field(default_factory=lambda: [{"paper_id": "P1", "dataset": "FER2013"}])
    sql_used: str | None = "SELECT COUNT(*) FROM datasets"


@dataclass
class _Result:
    question: str
    final: _Final
    router: _Router = field(default_factory=_Router)
    solver: _Solver = field(default_factory=_Solver)
    total_cost_usd: float = 0.0012
    is_refusal: bool = False
    is_limited_evidence: bool = False


TEXT = (
    "42 papers use FER2013.\n\n---\n_Underlying data:_\ncount=42\n\n"
    "**Citations:**\n  - P1: A paper (2019, 300 cites)\n\n_Confidence: high (0.80); tier T2_"
)


class FakePipeline:
    def __init__(self, result=None, error=None):
        self.result, self.error, self.calls = result, error, []

    def answer(self, question):
        self.calls.append(question)
        if self.error:
            raise self.error
        return self.result or _Result(
            question=question,
            final=_Final(TEXT, citations=[{"paper_id": "P1", "title": "A paper", "year": 2019, "citation_count": 300}]),
        )


def client(pipeline, cost_log=None):
    return TestClient(create_app(pipeline_factory=lambda: pipeline, data_dir=DATA,
                                 cost_log=cost_log or Path("/nonexistent/_cost_log.jsonl")))


def test_split_answer_separates_answer_data_and_citations():
    answer, underlying = split_answer(TEXT)
    assert answer == "42 papers use FER2013."
    assert underlying == "count=42"


def test_split_answer_without_underlying_block():
    assert split_answer("Just an answer.") == ("Just an answer.", "")


def test_ask_returns_structured_answer():
    fake = FakePipeline()
    r = client(fake).post("/api/ask", json={"question": "  How many papers use   FER2013? "})
    assert r.status_code == 200
    body = r.json()
    assert fake.calls == ["How many papers use FER2013?"]
    assert body["answer"] == "42 papers use FER2013."
    assert body["tier"] == "T2" and body["tier_name"] == "Counting across papers"
    assert body["kind"] == "answer"
    assert body["citations"][0]["title"] == "A paper"
    assert body["sql"].startswith("SELECT")


def test_refusal_and_limited_evidence_are_labeled():
    refusal = _Result("q", _Final("Out of scope."), router=_Router(primary="out_of_scope", sub_category="recommendation"), is_refusal=True)
    body = client(FakePipeline(refusal)).post("/api/ask", json={"question": "Which model should I buy?"}).json()
    assert body["kind"] == "refusal" and body["tier_name"] == "Outside these papers"
    limited = _Result("q", _Final("Thin evidence."), is_limited_evidence=True)
    assert client(FakePipeline(limited)).post("/api/ask", json={"question": "Anything?"}).json()["kind"] == "limited"


@pytest.mark.parametrize("question", ["", "  ", "hi", "x" * 501])
def test_ask_rejects_bad_questions(question):
    fake = FakePipeline()
    assert client(fake).post("/api/ask", json={"question": question}).status_code == 422
    assert fake.calls == []


def test_pipeline_failure_becomes_a_readable_error():
    r = client(FakePipeline(error=RuntimeError("boom"))).post("/api/ask", json={"question": "Will this fail?"})
    assert r.status_code == 502
    assert "RuntimeError" in r.json()["detail"]


def test_out_of_credit_gets_a_plain_message():
    err = RuntimeError("Error code: 400 - Your credit balance is too low to access the API.")
    r = client(FakePipeline(error=err)).post("/api/ask", json={"question": "Anything new?"})
    assert r.status_code == 402
    assert "out of credit" in r.json()["detail"] and "cached" in r.json()["detail"]


def test_meta_uses_the_real_corpus_and_eval_examples():
    body = client(FakePipeline()).get("/api/meta").json()
    assert body["corpus"]["papers"] == 100
    assert sum(body["corpus"]["by_year"].values()) == 100
    tiers = {e["tier"] for e in body["examples"]}
    assert {"T1", "T8", "out_of_scope"} <= tiers


def test_paper_lookup_and_missing_paper():
    c = client(FakePipeline())
    first = c.get("/api/meta").json()  # warm
    assert first
    import sqlite3
    pid = sqlite3.connect(str(DATA / "facts.db")).execute("SELECT id FROM papers LIMIT 1").fetchone()[0]
    paper = c.get(f"/api/paper/{pid}").json()
    assert paper["id"] == pid and paper["title"]
    assert c.get("/api/paper/not-a-paper").status_code == 404


def test_home_is_the_chat_and_the_tour_moved():
    c = client(FakePipeline())
    home = c.get("/")
    assert home.status_code == 200 and "What do you want to understand?" in home.text
    assert "Research Comprehension System" in c.get("/tour").text


def test_old_upload_link_lands_on_the_chat():
    r = client(FakePipeline()).get("/upload", follow_redirects=False)
    assert r.status_code == 308 and r.headers["location"] == "/"


def test_spent_counts_only_new_uncached_calls(tmp_path):
    log = tmp_path / "_cost_log.jsonl"
    log.write_text('{"cost_usd": 1.0}\n')

    class Spending(FakePipeline):
        def answer(self, question):
            with log.open("a") as f:
                f.write('{"cost_usd": 0.004}\n')
            return super().answer(question)

    body = client(Spending(), cost_log=log).post("/api/ask", json={"question": "Spend a little?"}).json()
    assert body["spent_usd"] == 0.004
    assert client(FakePipeline(), cost_log=log).post("/api/ask", json={"question": "Cached?"}).json()["spent_usd"] == 0


def test_clean_abstract_stops_before_the_paper_body():
    from app.server import clean_abstract
    raw = "We propose a network. It works well. 1. Introduction Current systems have yet to reach the full emo"
    assert clean_abstract(raw) == "We propose a network. It works well."
    assert clean_abstract(None) == ""


def test_graph_lays_out_every_paper_and_citation():
    body = client(FakePipeline()).get("/api/graph").json()
    assert len(body["nodes"]) == 100
    n = body["nodes"][0]
    assert {"id", "title", "year", "citations", "pos"} <= n.keys() and len(n["pos"]) == 3
    assert all(abs(v) <= 1.0001 for node in body["nodes"] for v in node["pos"])
    ids = len(body["nodes"])
    assert len(body["edges"]) == 367 and all(0 <= a < ids and 0 <= b < ids for a, b in body["edges"])


def test_graph_layout_is_stable_between_calls():
    from app.graph import layout
    assert layout(DATA / "citation_graph.gpickle") == layout(DATA / "citation_graph.gpickle")


def test_sources_follow_the_order_the_answer_mentions_them():
    from app.serialize import order_by_mention
    cites = [{"title": "AffectNet: A Database"}, {"title": "Joint Fine-Tuning in Deep Nets"},
             {"title": "Learning active facial patches"}, {"title": "Never mentioned"}]
    text = "1. **AffectNet: A Database** ...\n2. **Learning Active Facial Patches** ...\nlater: Joint Fine-Tuning in Deep Nets"
    assert [c["title"] for c in order_by_mention(cites, text)] == [
        "AffectNet: A Database", "Learning active facial patches", "Joint Fine-Tuning in Deep Nets", "Never mentioned"]


def test_generic_title_starts_do_not_match_early():
    from app.serialize import order_by_mention
    cites = [{"title": "Facial expression recognition from near-infrared videos"}, {"title": "Learning active facial patches"}]
    text = "Going Deeper in Facial Expression Recognition Using Deep Nets. Then Learning Active Facial Patches. Then Facial expression recognition from near-infrared videos."
    assert order_by_mention(cites, text)[0]["title"] == "Learning active facial patches"


def test_leaderboard_route_uses_the_real_extracted_results():
    body = client(FakePipeline()).get("/api/leaderboard").json()
    names = [d["name"] for d in body["datasets"]]
    assert "CK+" in names and "FER2013" in names
    assert body["stats"]["cells"] > 0 and body["rows"][0]["cells"]
    story = body["story"]
    assert story["settings"]["lab"]["median"] > story["settings"]["real-world"]["median"]
    assert all(b["about"] for b in story["benchmarks"])


def test_results_page_is_served():
    r = client(FakePipeline()).get("/results")
    assert r.status_code == 200 and "100 papers report" in r.text
