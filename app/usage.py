"""Who may ask, what it costs, and how it went: shared by the paper demo and the upload path.

    GET  /api/stats      today's questions, spend against the daily budget, latency, refusals, feedback
    POST /api/feedback   {"id": <event_id from an answer>, "helpful": true|false}
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import BaseModel, Field

from app.limits import DailyBudget, RateLimiter, guard_cache, visitor_key
from app.telemetry import QuestionLog

TOO_MANY = "You've asked a lot of questions in the last hour. Try again in a few minutes."


class Feedback(BaseModel):
    id: str = Field(min_length=1, max_length=64)
    helpful: bool


@dataclass
class Usage:
    budget: DailyBudget
    limiter: RateLimiter
    log: QuestionLog

    def admit(self, request: Request) -> None:
        """Count this question against the visitor's hourly allowance, or refuse it."""
        key = visitor_key(dict(request.headers), request.client.host if request.client else None)
        if not self.limiter.allow(key):
            raise HTTPException(status_code=429, detail=TOO_MANY)

    def guard(self, owner: Any) -> Any:
        """Put the daily budget in front of an object's API cache, if it has one."""
        cache = getattr(owner, "cache", None)
        if cache is not None and hasattr(cache, "get_or_call"):
            guard_cache(cache, self.budget)
        return owner


def build_usage_router(usage: Usage) -> APIRouter:
    router = APIRouter(prefix="/api")

    @router.get("/stats")
    def stats() -> dict[str, Any]:
        return usage.log.stats() | {
            "spent_today_usd": round(usage.budget.spent_today(), 4),
            "daily_budget_usd": usage.budget.cap_usd,
            "questions_per_hour_per_visitor": usage.limiter.max_requests,
        }

    @router.post("/feedback", status_code=204)
    def feedback(body: Feedback) -> Response:
        if not usage.log.feedback(body.id, body.helpful):
            raise HTTPException(status_code=404, detail="That answer is too old to rate.")
        return Response(status_code=204)

    return router
