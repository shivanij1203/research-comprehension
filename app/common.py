"""Pieces shared by the paper demo and the upload-your-own-documents routes."""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel, Field, field_validator

from app.limits import BudgetExceeded


class Turn(BaseModel):
    """One earlier question and answer in the same chat."""

    question: str = Field(max_length=500)
    answer: str = Field(max_length=4000)


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    history: list[Turn] = Field(default_factory=list, max_length=6)

    def turns(self) -> list[dict[str, str]]:
        return [t.model_dump() for t in self.history]

    @field_validator("question")
    @classmethod
    def strip(cls, value: str) -> str:
        value = " ".join(value.split())
        if len(value) < 3:
            raise ValueError("question is too short")
        return value


PUBLIC_UNAVAILABLE = "Answers are unavailable right now. Please try again later."


def friendly_error(exc: Exception, public: bool = False, saved_answers: bool = True) -> tuple[int, str]:
    """Map pipeline failures to something a person can act on.

    In public mode, account problems (no credit, bad key) get a generic message:
    visitors can't fix them, and the details are logged for the owner instead.
    saved_answers is False for uploads, where nothing is kept to answer a repeat from.
    """
    if isinstance(exc, BudgetExceeded):
        if not saved_answers:
            return 429, "Today's budget for questions is used up. It opens again tomorrow."
        return 429, ("Today's budget for new questions is used up. Questions asked before still work, "
                     "and new ones open again tomorrow.")
    text = str(exc).lower()
    account_problem = any(s in text for s in ("credit balance", "authentication", "api key", "api_key", "x-api-key"))
    if public and account_problem:
        return 503, PUBLIC_UNAVAILABLE
    if "credit balance" in text and not saved_answers:
        return 402, "The API account is out of credit, so questions can't be answered right now. Add credit to the API account."
    if "credit balance" in text:
        return 402, ("The API account is out of credit, so new questions can't be answered right now. "
                     "Questions asked before are cached and still work. Add credit to the API account to ask new ones.")
    if "authentication" in text or "api key" in text or "x-api-key" in text:
        return 401, "The API key in .env was rejected. Check the key and restart the server."
    if "rate limit" in text or "overloaded" in text:
        return 503, "The API is busy right now. Wait a few seconds and ask again."
    return 502, f"The pipeline failed ({type(exc).__name__}). The details are in the server log."


def log_offset(path: Path) -> int:
    return path.stat().st_size if path.exists() else 0


def spent_since(path: Path, offset: int) -> float:
    """USD actually spent by new (uncached) API calls logged after `offset`."""
    if not path.exists():
        return 0.0
    total = 0.0
    with path.open("rb") as f:
        f.seek(offset)
        for line in f:
            try:
                total += float(json.loads(line).get("cost_usd", 0))
            except (ValueError, AttributeError):
                continue
    return total
