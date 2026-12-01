"""Turn a follow-up question into one that stands on its own.

In a chat, people ask "what about the second one?" or "does it say why?". Search
needs the full question, so the earlier turns are used to fill in what "it" or
"the second one" means. With no earlier turns, nothing is called.
"""

from __future__ import annotations

from typing import Any, Protocol

from src.router import ROUTER_MODEL  # the small, cheap model is enough for a rewrite

MAX_TURNS = 2           # earlier turns sent along; older ones rarely matter
ANSWER_CHARS = 600      # enough of each earlier answer to resolve what it mentioned
MAX_QUESTION_CHARS = 500

REWRITE_SYSTEM = """Someone is in a conversation about their documents and has asked a new question.
Rewrite the new question so it makes sense on its own, replacing words like "it", "they",
"that one" or "the second one" with what they refer to in the earlier turns.
Keep their wording otherwise. If the question already makes sense on its own, return it unchanged.
Reply with the question only."""


class LLM(Protocol):
    def call(self, model: str, system: str, user: str, max_tokens: int = 1024, temperature: float = 0.0) -> Any: ...


def _conversation(history: list[dict[str, str]]) -> str:
    turns = history[-MAX_TURNS:]
    return "\n\n".join(f"Question: {t['question']}\nAnswer: {t['answer'][:ANSWER_CHARS]}" for t in turns)


def standalone_question(question: str, history: list[dict[str, str]], llm: LLM) -> tuple[str, float]:
    """The question rewritten to stand alone, and what the rewrite cost. Unchanged without history."""
    if not history:
        return question, 0.0
    user = f"Earlier turns:\n\n{_conversation(history)}\n\nNew question: {question}"
    resp = llm.call(ROUTER_MODEL, REWRITE_SYSTEM, user, max_tokens=200)
    rewritten = " ".join(resp.text.split()).strip("\"'“” ")
    if len(rewritten) < 3 or len(rewritten) > MAX_QUESTION_CHARS:
        return question, resp.cost_usd
    return rewritten, resp.cost_usd
