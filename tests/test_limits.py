"""Daily spend cap, per-visitor question limit, and the question log."""

from __future__ import annotations

import json

import pytest

from app.limits import BudgetExceeded, DailyBudget, RateLimiter, guard_cache
from app.telemetry import QuestionLog

DAY = 24 * 60 * 60


def write_log(path, *entries):
    with path.open("a") as f:
        for ts, cost in entries:
            f.write(json.dumps({"timestamp": ts, "cost_usd": cost}) + "\n")


def test_budget_counts_only_todays_spend(tmp_path):
    log = tmp_path / "costs.jsonl"
    write_log(log, (10 * DAY - 60, 5.0), (10 * DAY + 60, 0.75), (10 * DAY + 120, 0.5))
    budget = DailyBudget(log, cap_usd=2.0, now=lambda: 10 * DAY + 600)
    assert budget.spent_today() == pytest.approx(1.25)
    assert not budget.exhausted()
    write_log(log, (10 * DAY + 700, 0.8))
    assert budget.spent_today() == pytest.approx(2.05) and budget.exhausted()


def test_budget_resets_at_midnight_utc(tmp_path):
    log = tmp_path / "costs.jsonl"
    clock = [10 * DAY + 600]
    write_log(log, (10 * DAY + 60, 3.0))
    budget = DailyBudget(log, cap_usd=2.0, now=lambda: clock[0])
    assert budget.exhausted()
    clock[0] = 11 * DAY + 5
    assert budget.spent_today() == 0 and not budget.exhausted()


class FakeCache:
    def __init__(self, hits):
        self.hits, self.calls = hits, 0

    def get_or_call(self, provider, model, params, call_fn):
        if params["q"] in self.hits:
            return "saved"
        self.calls += 1
        return call_fn()


def test_guard_blocks_new_calls_but_not_saved_ones_once_the_cap_is_hit(tmp_path):
    log = tmp_path / "costs.jsonl"
    write_log(log, (10 * DAY + 60, 2.5))
    cache = FakeCache(hits={"old"})
    guard_cache(cache, DailyBudget(log, cap_usd=2.0, now=lambda: 10 * DAY + 600))
    assert cache.get_or_call("p", "m", {"q": "old"}, lambda: "fresh") == "saved"
    with pytest.raises(BudgetExceeded):
        cache.get_or_call("p", "m", {"q": "new"}, lambda: "fresh")


def test_rate_limiter_allows_a_burst_then_refills_over_the_window():
    clock = [0.0]
    limiter = RateLimiter(max_requests=2, window_seconds=60, now=lambda: clock[0])
    assert limiter.allow("1.2.3.4") and limiter.allow("1.2.3.4")
    assert not limiter.allow("1.2.3.4")
    assert limiter.allow("5.6.7.8")          # other visitors are unaffected
    clock[0] = 61
    assert limiter.allow("1.2.3.4")


def test_question_log_records_outcomes_without_question_text(tmp_path):
    qlog = QuestionLog(tmp_path / "q.jsonl", now=lambda: 10 * DAY + 100)
    a = qlog.record(route="docs", kind="answer", seconds=2.0, spent_usd=0.01, stages={"search_s": 1.5})
    qlog.record(route="papers", kind="refusal", seconds=1.0, spent_usd=0.0)
    qlog.record(route="papers", kind="answer", seconds=3.0, spent_usd=0.0)
    assert qlog.feedback(a, helpful=True)
    assert not qlog.feedback("missing", helpful=True)
    stats = qlog.stats()
    assert stats["questions"] == 3 and stats["new_questions"] == 1
    assert stats["declined_or_limited"] == pytest.approx(1 / 3, abs=0.01)
    assert stats["latency_p50_s"] == pytest.approx(2.0) and stats["helpful"] == 1
    saved = (tmp_path / "q.jsonl").read_text()
    assert "question" not in json.loads(saved.splitlines()[0])
