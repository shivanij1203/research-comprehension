"""Upload sessions: reading in the background, progress, limits, expiry."""

from __future__ import annotations

import pytest
from test_docqa import fake_embed, make_pdf

from docqa.session import SessionStore


def run_now(fn, *args):
    fn(*args)


def store(**kw):
    return SessionStore(fake_embed, runner=run_now, **kw)


def test_reading_reports_progress_per_file_and_skips_bad_ones():
    s = store()
    session = s.create()
    s.ingest(session, [("a.txt", b"Refunds take five days."), ("b.pdf", make_pdf(["Orders ship from Tampa every week."])),
                       ("c.exe", b"MZ"), ("a-copy.txt", b"Refunds take five days.")])
    status = session.status()
    assert status["state"] == "ready"
    assert [f["state"] for f in status["files"]] == ["read", "read", "skipped", "skipped"]
    assert "not a supported type" in status["files"][2]["error"]
    assert "same as" in status["files"][3]["error"]
    assert status["read"] == 2 and len(status["map"]["nodes"]) == 2


def test_nothing_readable_ends_in_an_error_state():
    s = store()
    session = s.create()
    s.ingest(session, [("c.exe", b"MZ")])
    assert session.status()["state"] == "empty"


def test_more_uploads_add_to_the_same_session():
    s = store()
    session = s.create()
    s.ingest(session, [("a.txt", b"Refunds take five days.")])
    s.ingest(session, [("b.txt", b"Orders ship on Mondays.")])
    assert session.status()["read"] == 2


def test_file_count_limit_counts_earlier_uploads():
    s = store(max_files=3)
    session = s.create()
    s.ingest(session, [("a.txt", b"one two three four"), ("b.txt", b"five six seven eight")])
    with pytest.raises(ValueError, match="up to 3"):
        s.check_limits(session, [("c.txt", 10), ("d.txt", 10)])


def test_file_size_limit():
    s = store(max_file_bytes=100)
    with pytest.raises(ValueError, match="big.pdf"):
        s.check_limits(s.create(), [("big.pdf", 101)])


def test_sessions_expire_after_the_ttl():
    clock = [1000.0]
    s = SessionStore(fake_embed, runner=run_now, ttl_seconds=60, now=lambda: clock[0])
    session = s.create()
    assert s.get(session.id) is session
    clock[0] += 61
    assert s.get(session.id) is None


def test_oldest_session_is_dropped_when_full():
    s = store(max_sessions=2)
    first, _second, third = s.create(), s.create(), s.create()
    assert s.get(first.id) is None and s.get(third.id) is third


def test_total_upload_size_per_session_is_capped():
    s = store(max_session_bytes=100)
    session = s.create()
    with pytest.raises(ValueError, match="100 bytes|in total"):
        s.check_limits(session, [("a.txt", 60), ("b.txt", 60)])


def test_a_full_store_refuses_newcomers_instead_of_dropping_active_sessions():
    from docqa.session import StoreFull
    clock = [0.0]
    s = SessionStore(fake_embed, runner=run_now, max_sessions=2, now=lambda: clock[0])
    a, b = s.create(), s.create()
    s.ingest(a, [("a.txt", b"Refunds take five business days.")])
    s.ingest(b, [("b.txt", b"Orders ship every single weekday.")])
    with pytest.raises(StoreFull):
        s.create()
    clock[0] += 60 * 60          # an hour idle: now evictable
    c = s.create()
    assert s.get(c.id) is c


def test_empty_sessions_can_be_evicted_when_full():
    s = store(max_sessions=1)
    first = s.create()
    second = s.create()
    assert s.get(first.id) is None and s.get(second.id) is second


def test_one_crashing_file_does_not_stop_the_rest(monkeypatch):
    import docqa.session as session_mod
    real = session_mod.read_document

    def flaky(name, data):
        if name == "bad.txt":
            raise MemoryError("boom")
        return real(name, data)

    monkeypatch.setattr(session_mod, "read_document", flaky)
    s = store()
    session = s.create()
    s.ingest(session, [("bad.txt", b"whatever text is here"), ("good.txt", b"Refunds take five business days.")])
    status = session.status()
    assert [f["state"] for f in status["files"]] == ["skipped", "read"]
    assert status["map"] is not None
