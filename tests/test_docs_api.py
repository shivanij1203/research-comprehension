"""Upload-your-own-documents routes. Models are faked; nothing calls the API."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient
from test_app import FakePipeline
from test_docqa import ANSWERABLE, FakeLLM, _Resp, fake_embed

from app.server import create_app
from docqa.session import SessionStore

NO_LOG = Path("/nonexistent/_cost_log.jsonl")


def client(llm=None, **store_kw):
    store = SessionStore(fake_embed, runner=lambda fn, *a: fn(*a), **store_kw)
    app = create_app(pipeline_factory=FakePipeline, cost_log=NO_LOG, docs_store=store,
                     docs_llm_factory=lambda: llm or FakeLLM(ANSWERABLE), docs_match_floor=0.3)
    return TestClient(app)


FILES = [("files", ("refunds.txt", b"Refunds are paid within five business days of approval.", "text/plain")),
         ("files", ("shipping.txt", b"Orders ship from the Tampa warehouse every weekday.", "text/plain"))]


def upload(c, files=FILES):
    sid = c.post("/api/docs").json()["id"]
    return sid, c.post(f"/api/docs/{sid}/files", files=files)


def test_upload_reads_files_and_reports_a_map():
    c = client()
    sid, r = upload(c)
    assert r.status_code == 202
    status = c.get(f"/api/docs/{sid}").json()
    assert status["state"] == "ready" and status["read"] == 2
    assert {n["title"] for n in status["map"]["nodes"]} == {"refunds", "shipping"}


def test_ask_answers_with_document_and_page():
    c = client()
    sid, _ = upload(c)
    body = c.post(f"/api/docs/{sid}/ask", json={"question": "When are refunds paid?"}).json()
    assert body["kind"] == "answer"
    assert body["citations"][0]["title"] == "refunds" and body["citations"][0]["page"] == 1
    assert body["spent_usd"] == 0


def test_unsupported_files_are_listed_as_skipped_not_errors():
    c = client()
    sid, _ = upload(c, files=[("files", ("tool.exe", b"MZ", "application/octet-stream"))] + FILES[:1])
    files = c.get(f"/api/docs/{sid}").json()["files"]
    assert [f["state"] for f in files] == ["skipped", "read"]


def test_too_many_files_is_refused_before_reading():
    c = client(max_files=1)
    _, r = upload(c)
    assert r.status_code == 413 and "up to 1" in r.json()["detail"]


def test_asking_before_anything_is_read():
    c = client()
    sid = c.post("/api/docs").json()["id"]
    r = c.post(f"/api/docs/{sid}/ask", json={"question": "Anything here?"})
    assert r.status_code == 409


def test_expired_or_unknown_session_says_so():
    r = client().get("/api/docs/not-a-real-session")
    assert r.status_code == 404 and "upload" in r.json()["detail"].lower()


def test_delete_removes_the_session():
    c = client()
    sid, _ = upload(c)
    assert c.delete(f"/api/docs/{sid}").status_code == 204
    assert c.get(f"/api/docs/{sid}").status_code == 404


def test_model_failure_becomes_a_readable_error():
    class Broken(FakeLLM):
        def call(self, *a, **k):
            raise RuntimeError("Your credit balance is too low")

    c = client(llm=Broken(ANSWERABLE))
    sid, _ = upload(c)
    r = c.post(f"/api/docs/{sid}/ask", json={"question": "When are refunds paid?"})
    assert r.status_code == 402


def test_follow_up_is_rewritten_using_earlier_turns():
    class Rewriter(FakeLLM):
        def call(self, model, system, user, max_tokens=1024, temperature=0.0):
            if "Rewrite the new question" in system:
                self.calls.append("rewrite")
                assert "Refunds are paid" in user and "how long" in user.lower()
                return _Resp("How long do refunds take to be paid?")
            return super().call(model, system, user, max_tokens, temperature)

    llm = Rewriter(ANSWERABLE)
    c = client(llm=llm)
    sid, _ = upload(c)
    history = [{"question": "When are refunds paid?", "answer": "Refunds are paid within five business days."}]
    body = c.post(f"/api/docs/{sid}/ask", json={"question": "How long does it take?", "history": history}).json()
    assert body["question"] == "How long does it take?"
    assert body["read_as"] == "How long do refunds take to be paid?"
    assert llm.calls[0] == "rewrite"


def test_first_question_skips_the_rewrite():
    llm = FakeLLM(ANSWERABLE)
    c = client(llm=llm)
    sid, _ = upload(c)
    body = c.post(f"/api/docs/{sid}/ask", json={"question": "When are refunds paid?"}).json()
    assert body["read_as"] is None and len(llm.calls) == 2  # classify, then write


def test_history_is_capped():
    c = client()
    sid, _ = upload(c)
    turns = [{"question": "q", "answer": "a"}] * 7
    assert c.post(f"/api/docs/{sid}/ask", json={"question": "When are refunds paid?", "history": turns}).status_code == 422


def test_public_mode_hides_account_details():
    class Broken(FakeLLM):
        def call(self, *a, **k):
            raise RuntimeError("Your credit balance is too low")

    store = SessionStore(fake_embed, runner=lambda fn, *a: fn(*a))
    app = create_app(pipeline_factory=FakePipeline, cost_log=NO_LOG, docs_store=store,
                     docs_llm_factory=lambda: Broken(ANSWERABLE), docs_match_floor=0.3, public=True)
    c = TestClient(app)
    sid, _ = upload(c)
    r = c.post(f"/api/docs/{sid}/ask", json={"question": "When are refunds paid?"})
    assert r.status_code == 503 and "credit" not in r.json()["detail"]


def test_oversized_request_is_refused_before_reading():
    c = client(max_session_bytes=50)
    sid = c.post("/api/docs").json()["id"]
    r = c.post(f"/api/docs/{sid}/files", files=[("files", ("big.txt", b"x" * 500, "text/plain"))])
    assert r.status_code == 413


def test_full_server_says_busy():
    c = client(max_sessions=1)
    upload(c)
    r = c.post("/api/docs")
    assert r.status_code == 503 and "try again" in r.json()["detail"].lower()


# ---------- limits, stats and feedback ----------

def limited_client(**kw):
    store = SessionStore(fake_embed, runner=lambda fn, *a: fn(*a))
    return TestClient(create_app(pipeline_factory=FakePipeline, cost_log=NO_LOG, docs_store=store,
                                 docs_llm_factory=lambda: FakeLLM(ANSWERABLE), docs_match_floor=0.3, **kw))


def test_visitors_are_limited_per_hour_across_both_question_routes():
    c = limited_client(questions_per_hour=2)
    sid, _ = upload(c)
    assert c.post(f"/api/docs/{sid}/ask", json={"question": "When are refunds paid?"}).status_code == 200
    assert c.post("/api/ask", json={"question": "How many papers?"}).status_code == 200
    r = c.post("/api/ask", json={"question": "How many papers again?"})
    assert r.status_code == 429 and "hour" in r.json()["detail"]


def test_answers_carry_stage_timings_and_feed_the_stats():
    c = limited_client()
    sid, _ = upload(c)
    body = c.post(f"/api/docs/{sid}/ask", json={"question": "When are refunds paid?"}).json()
    assert set(body["timings"]) >= {"route_s", "search_s", "write_s"}
    c.post("/api/ask", json={"question": "How many papers?"})
    stats = c.get("/api/stats").json()
    assert stats["questions"] == 2 and stats["by_route"] == {"papers": 1, "docs": 1}
    assert stats["daily_budget_usd"] == 2.0


def test_feedback_on_an_answer():
    c = limited_client()
    event = c.post("/api/ask", json={"question": "How many papers?"}).json()["event_id"]
    assert c.post("/api/feedback", json={"id": event, "helpful": True}).status_code == 204
    assert c.get("/api/stats").json()["helpful"] == 1
    assert c.post("/api/feedback", json={"id": "nope", "helpful": True}).status_code == 404


def test_spent_budget_gets_a_plain_message():
    from app.limits import BudgetExceeded

    class Spent(FakeLLM):
        def call(self, *a, **k):
            raise BudgetExceeded("daily budget for new questions is used up")

    store = SessionStore(fake_embed, runner=lambda fn, *a: fn(*a))
    c = TestClient(create_app(pipeline_factory=FakePipeline, cost_log=NO_LOG, docs_store=store,
                              docs_llm_factory=lambda: Spent(ANSWERABLE), docs_match_floor=0.3, public=True))
    sid, _ = upload(c)
    r = c.post(f"/api/docs/{sid}/ask", json={"question": "When are refunds paid?"})
    assert r.status_code == 429 and "tomorrow" in r.json()["detail"]


def test_missing_key_is_a_plain_unavailable_message_in_public_mode():
    from app.common import PUBLIC_UNAVAILABLE, friendly_error
    status, message = friendly_error(RuntimeError("ANTHROPIC_API_KEY not set in environment"), public=True)
    assert status == 503 and message == PUBLIC_UNAVAILABLE
