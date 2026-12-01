"""Spending and usage limits for a public deploy.

DailyBudget sums today's paid calls (UTC) from the cost log the cache already
writes. guard_cache wraps a cache so a cache miss, the only thing that spends
money, is refused once the day's budget is gone; saved answers keep working.
RateLimiter caps questions per visitor over a sliding window.
"""

from __future__ import annotations

import json
import threading
import time
from collections import defaultdict, deque
from collections.abc import Callable
from pathlib import Path
from typing import Any

DAY_SECONDS = 24 * 60 * 60


class BudgetExceeded(RuntimeError):
    """Today's budget for new (uncached) model calls is used up."""


class DailyBudget:
    def __init__(self, cost_log: Path, cap_usd: float, now: Callable[[], float] = time.time):
        self.cost_log, self.cap_usd, self._now = cost_log, cap_usd, now
        self._lock = threading.Lock()
        self._day = -1
        self._offset = 0
        self._spent = 0.0

    def spent_today(self) -> float:
        """Read only the lines added since the last call; start over when the UTC day changes."""
        with self._lock:
            today = int(self._now() // DAY_SECONDS)
            if today != self._day:
                self._day, self._offset, self._spent = today, 0, 0.0
            if not self.cost_log.exists():
                return 0.0
            with self.cost_log.open("rb") as f:
                f.seek(self._offset)
                for line in f:
                    try:
                        entry = json.loads(line)
                        if int(float(entry["timestamp"]) // DAY_SECONDS) == today:
                            self._spent += float(entry.get("cost_usd", 0))
                    except (ValueError, KeyError, TypeError):
                        continue
                self._offset = f.tell()
            return self._spent

    def exhausted(self) -> bool:
        return self.spent_today() >= self.cap_usd


def guard_cache(cache: Any, budget: DailyBudget) -> Any:
    """Make cache misses raise BudgetExceeded once the budget is spent. Hits are untouched."""
    original = cache.get_or_call

    def guarded(provider: str, model: str, params: dict[str, Any], call_fn: Callable[[], Any]) -> Any:
        def call() -> Any:
            if budget.exhausted():
                raise BudgetExceeded("daily budget for new questions is used up")
            return call_fn()

        return original(provider, model, params, call)

    cache.get_or_call = guarded
    return cache


class RateLimiter:
    def __init__(self, max_requests: int, window_seconds: float, now: Callable[[], float] = time.time):
        self.max_requests, self.window, self._now = max_requests, window_seconds, now
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, key: str) -> bool:
        with self._lock:
            now = self._now()
            hits = self._hits[key]
            while hits and hits[0] <= now - self.window:
                hits.popleft()
            if len(hits) >= self.max_requests:
                return False
            hits.append(now)
            if len(self._hits) > 10_000:  # forget idle visitors so the table can't grow without bound
                for k in [k for k, v in self._hits.items() if not v]:
                    del self._hits[k]
            return True


def visitor_key(headers: dict[str, str], client_host: str | None) -> str:
    """The visitor's address. Behind a proxy (as on Hugging Face) that's the first X-Forwarded-For entry."""
    forwarded = headers.get("x-forwarded-for", "")
    return forwarded.split(",")[0].strip() or client_host or "unknown"
