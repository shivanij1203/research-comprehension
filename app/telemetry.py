"""A log of every question asked: which path, outcome, time per stage, cost, feedback.

Question text is never stored, because on the upload path it can quote a
visitor's private documents. The log is a JSON-lines file plus an in-memory
window used for the /api/stats numbers.
"""

from __future__ import annotations

import json
import secrets
import statistics
import threading
import time
from collections import deque
from collections.abc import Callable
from pathlib import Path
from typing import Any

DAY_SECONDS = 24 * 60 * 60
KEEP = 2000


class QuestionLog:
    def __init__(self, path: Path, now: Callable[[], float] = time.time):
        self.path, self._now = path, now
        self._events: deque[dict[str, Any]] = deque(maxlen=KEEP)
        self._lock = threading.Lock()

    def _append(self, event: dict[str, Any]) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a") as f:
                f.write(json.dumps(event) + "\n")
        except OSError:
            pass  # the log is for the owner's numbers; it must never break answering

    def record(self, route: str, kind: str, seconds: float, spent_usd: float,
               stages: dict[str, float] | None = None) -> str:
        event = {"id": secrets.token_hex(8), "t": round(self._now(), 3), "route": route, "kind": kind,
                 "seconds": round(seconds, 3), "spent_usd": round(spent_usd, 6), "stages": stages or {}}
        with self._lock:
            self._events.append(event)
        self._append(event)
        return event["id"]

    def feedback(self, event_id: str, helpful: bool) -> bool:
        with self._lock:
            event = next((e for e in self._events if e["id"] == event_id), None)
            if event is None:
                return False
            event["helpful"] = helpful
        self._append({"id": event_id, "t": round(self._now(), 3), "feedback": helpful})
        return True

    def stats(self) -> dict[str, Any]:
        today = int(self._now() // DAY_SECONDS)
        with self._lock:
            events = [e for e in self._events if int(e["t"] // DAY_SECONDS) == today]
        times = sorted(e["seconds"] for e in events)
        n = len(events)
        return {
            "questions": n,
            "new_questions": sum(e["spent_usd"] > 0 for e in events),
            "by_route": {r: sum(e["route"] == r for e in events) for r in ("papers", "docs")},
            "declined_or_limited": round(sum(e["kind"] in {"refusal", "limited"} for e in events) / n, 3) if n else 0.0,
            "latency_p50_s": round(statistics.median(times), 2) if times else 0.0,
            "latency_p95_s": times[min(n - 1, round(0.95 * (n - 1)))] if times else 0.0,
            "helpful": sum(e.get("helpful") is True for e in events),
            "not_helpful": sum(e.get("helpful") is False for e in events),
        }
