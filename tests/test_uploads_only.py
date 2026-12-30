"""The hosted version: uploads only, no example collection, nothing from a visitor written to disk."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app.common import friendly_error
from app.limits import BudgetExceeded
from app.server import create_app
from src.cache import CostOnlyCache
from src.llm_client import LLMClient

NOWHERE = Path("/nonexistent")


def client(uploads_only: bool) -> TestClient:
    return TestClient(create_app(pipeline_factory=lambda: None, data_dir=NOWHERE, uploads_only=uploads_only,
                                 cost_log=NOWHERE / "_cost_log.jsonl"))


@pytest.mark.parametrize("path", ["/api/meta", "/api/leaderboard", "/api/graph", "/api/paper/P1", "/tour", "/results"])
def test_example_collection_routes_are_gone(path):
    assert client(True).get(path).status_code == 404


def test_example_questions_cannot_be_asked():
    assert client(True).post("/api/ask", json={"question": "How many papers?"}).status_code == 404


def test_page_is_called_lemma_and_never_mentions_the_example():
    page = client(True).get("/").text
    assert "<title>Lemma" in page and "Add your documents" in page
    for leftover in ("try-example", "results-link", "/tour", "facial", "<!-- example"):
        assert leftover not in page


def test_full_version_still_offers_the_example():
    page = client(False).get("/").text
    assert "<title>Lemma" in page and "try-example" in page and "/tour" in page


def test_uploads_still_work_in_uploads_only_mode():
    c = client(True)
    sid = c.post("/api/docs").json()["id"]
    assert c.get(f"/api/docs/{sid}").json()["state"] == "empty"


def test_env_switch_turns_it_on(monkeypatch):
    monkeypatch.setenv("UPLOADS_ONLY", "1")
    c = TestClient(create_app(pipeline_factory=lambda: None, data_dir=NOWHERE, cost_log=NOWHERE / "c.jsonl"))
    assert c.get("/tour").status_code == 404


def fake_anthropic(calls: list) -> SimpleNamespace:
    def create(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(usage=SimpleNamespace(input_tokens=1000, output_tokens=100), stop_reason="end_turn",
                               content=[SimpleNamespace(text="SECRET-ANSWER")])
    return SimpleNamespace(messages=SimpleNamespace(create=create))


def test_document_text_never_reaches_the_disk_but_the_cost_does(tmp_path):
    calls: list = []
    llm = LLMClient(CostOnlyCache(tmp_path))
    llm._anthropic = fake_anthropic(calls)
    for _ in range(2):
        assert llm.call("claude-haiku-4-5", "system", "SECRET-PASSAGE").text == "SECRET-ANSWER"
    written = "".join(p.read_text() for p in tmp_path.rglob("*") if p.is_file())
    assert "SECRET" not in written
    assert [p.name for p in tmp_path.rglob("*") if p.is_file()] == ["_cost_log.jsonl"]
    assert len(calls) == 2 and llm.cache.total_cost() == pytest.approx(0.003)


def test_uploads_use_the_cache_that_keeps_nothing():
    from app.docs_api import default_llm
    assert isinstance(default_llm().cache, CostOnlyCache)


@pytest.mark.parametrize("error", [BudgetExceeded("done"), RuntimeError("Your credit balance is too low")])
def test_upload_errors_do_not_promise_saved_answers(error):
    _, message = friendly_error(error, saved_answers=False)
    assert "asked before" not in message


def test_large_uploads_are_received_in_memory(monkeypatch):
    import tempfile

    rolled = []
    original = tempfile.SpooledTemporaryFile.rollover
    monkeypatch.setattr(tempfile.SpooledTemporaryFile, "rollover", lambda self: (rolled.append(1), original(self))[1])
    c = client(True)
    sid = c.post("/api/docs").json()["id"]
    big = b"Refunds take five days. " * 100_000   # 2.4 MB, over the framework's 1 MB default
    assert c.post(f"/api/docs/{sid}/files", files={"files": ("policy.txt", big)}).status_code == 202
    assert rolled == []
