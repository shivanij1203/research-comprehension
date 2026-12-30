"""Local web UI for the research comprehension pipeline.

    venv/bin/python -m app.server          # then open http://127.0.0.1:8000

Binds to 127.0.0.1 only: every question spends the owner's API key, so this is a
demo app for one machine, not a public service. Repeated questions hit the
existing sha256 cache and cost nothing.
"""

from __future__ import annotations

import json
import logging
import os
import re
import sqlite3
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from fastapi import APIRouter, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

from app.common import AskRequest, friendly_error, log_offset, spent_since
from app.docs_api import (
    build_docs_router,
    default_embed,
    default_llm,
    guard_upload_size,
)
from app.graph import layout
from app.limits import DailyBudget, RateLimiter
from app.serialize import TIER_NAMES, to_payload
from app.telemetry import QuestionLog
from app.usage import Usage, build_usage_router
from docqa.answer import MATCH_FLOOR
from docqa.followup import standalone_question
from docqa.session import SessionStore
from leaderboard.build import build_leaderboard
from leaderboard.story import build_story

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
STATIC = Path(__file__).resolve().parent / "static"
log = logging.getLogger("research-ui")

EXAMPLES_PER_TIER = 2
COST_LOG = ROOT / "cache" / "_cost_log.jsonl"
OUT_OF_SCOPE_EXAMPLE = "Which FER model should I use for my startup?"

# Plain-English starting points. Each label sends a real eval question whose answer
# is already saved, so it's free and works even without API credit. The answer
# page shows the exact question that was asked.
STARTERS = [
    ("Which paper do the others mention the most?", "Which paper is most cited by other papers within the corpus?"),
    ("Which face-photo collections do these papers use most?", "What are the 5 most commonly-used datasets across the corpus?"),
    ("How many of these papers came out each year?", "How is the corpus distributed across years?"),
    ("How many times does a typical paper here get cited?", "What is the median citation count across the corpus?"),
    ("Do any of these papers skip neural networks, the most common kind of AI?", "Are there papers in the corpus that don't use neural networks?"),
]


def default_pipeline() -> Any:
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
    from src.qa import QAPipeline

    return QAPipeline(
        db_path=DATA / "facts.db",
        cache_dir=ROOT / "cache",
        faiss_index_dir=DATA / "faiss",
        citation_graph_path=DATA / "citation_graph.gpickle",
    )


def corpus_meta(db_path: Path) -> dict[str, Any]:
    conn = sqlite3.connect(str(db_path))
    try:
        n, y0, y1, c0, c1 = conn.execute(
            "SELECT COUNT(*), MIN(year), MAX(year), MIN(citation_count), MAX(citation_count) FROM papers"
        ).fetchone()
        by_year = dict(conn.execute("SELECT year, COUNT(*) FROM papers GROUP BY year ORDER BY year").fetchall())
    finally:
        conn.close()
    return {
        "papers": n, "years": [y0, y1], "citations": [c0, c1], "by_year": by_year,
        "topic": "facial expression recognition",
    }


def pick_examples(eval_path: Path) -> list[dict[str, str]]:
    """Two real eval questions per tier, the ones the system handled best."""
    rows = json.loads(eval_path.read_text())
    by_tier: dict[str, list[dict]] = {}
    for row in rows:
        by_tier.setdefault(row["tier"], []).append(row)
    examples = []
    for tier in sorted(by_tier):
        best = sorted(by_tier[tier], key=lambda r: -float(r.get("judge_score") or 0))[:EXAMPLES_PER_TIER]
        examples += [{"tier": tier, "tier_name": TIER_NAMES.get(tier, tier), "question": r["question"]} for r in best]
    examples.append({"tier": "out_of_scope", "tier_name": TIER_NAMES["out_of_scope"], "question": OUT_OF_SCOPE_EXAMPLE})
    return examples


_INTRO = re.compile(r"\s(?:1\.?|I\.)?\s*Introduction\b", re.IGNORECASE)


def clean_abstract(text: str | None) -> str:
    """Stored abstracts sometimes run into the paper body. Cut at the introduction
    heading and end on the last complete sentence."""
    if not text:
        return ""
    text = _INTRO.split(text, maxsplit=1)[0].strip()
    end = text.rfind(". ")
    if not text.endswith(".") and end > len(text) * 0.5:
        text = text[: end + 1]
    return text


_EXAMPLE_PART = re.compile(r"\s*<!-- example -->.*?<!-- /example -->", re.DOTALL)


def chat_page(uploads_only: bool) -> str:
    """The chat screen. Parts marked as example are left out when only uploads are offered."""
    html = (STATIC / "chat.html").read_text(encoding="utf-8")
    return _EXAMPLE_PART.sub("", html) if uploads_only else html


def build_example_router(data_dir: Path, cost_log: Path, usage: Usage, lock: threading.Lock,
                         pipeline: Callable[[], Any], chat_llm: Callable[[], Any], public: bool) -> APIRouter:
    """Everything about the example collection of 100 papers: its data, its questions and its pages."""
    router = APIRouter()
    state: dict[str, Any] = {}

    @router.get("/api/meta")
    def meta() -> dict[str, Any]:
        return {
            "corpus": corpus_meta(data_dir / "facts.db"),
            "tiers": TIER_NAMES,
            "examples": pick_examples(data_dir / "eval_with_outputs.json"),
            "starters": [{"label": label, "question": q} for label, q in STARTERS],
        }

    @router.get("/api/leaderboard")
    def leaderboard() -> dict[str, Any]:
        db = data_dir / "facts.db"
        key = db.stat().st_mtime
        if state.get("board_key") != key:  # rebuilt only when the facts change
            conn = sqlite3.connect(str(db))
            try:
                board = build_leaderboard(conn)
                state["board"], state["board_key"] = board | {"story": build_story(board)}, key
            finally:
                conn.close()
        return state["board"]

    @router.get("/api/graph")
    def graph() -> dict[str, Any]:
        path = data_dir / "citation_graph.gpickle"
        if not path.exists():
            raise HTTPException(status_code=404, detail="No citation graph has been built yet.")
        return layout(path)

    @router.post("/api/ask")
    def ask(req: AskRequest, request: Request) -> dict[str, Any]:
        usage.admit(request)
        started = time.perf_counter()
        try:
            with lock:
                offset = log_offset(cost_log)
                question = standalone_question(req.question, req.turns(), chat_llm())[0] if req.history else req.question
                result = pipeline().answer(question)
                spent = spent_since(cost_log, offset)
        except Exception as exc:  # surfaced to the UI as a readable message, logged in full here
            log.exception("pipeline failed for question %r", req.question)
            status, message = friendly_error(exc, public=public)
            raise HTTPException(status_code=status, detail=message)
        seconds = time.perf_counter() - started
        payload = to_payload(result, int(seconds * 1000))
        payload["spent_usd"] = round(spent, 5)
        payload["question"], payload["read_as"] = req.question, question if question != req.question else None
        payload["event_id"] = usage.log.record(route="papers", kind=payload["kind"], seconds=seconds, spent_usd=spent)
        return payload

    @router.get("/api/paper/{paper_id}")
    def paper(paper_id: str) -> dict[str, Any]:
        conn = sqlite3.connect(str(data_dir / "facts.db"))
        conn.row_factory = sqlite3.Row
        try:
            row = conn.execute(
                "SELECT id, title, year, venue, authors, citation_count, abstract FROM papers WHERE id = ?",
                (paper_id,),
            ).fetchone()
        finally:
            conn.close()
        if row is None:
            raise HTTPException(status_code=404, detail="No paper with that id in the corpus.")
        paper = dict(row)
        paper["abstract"] = clean_abstract(paper.get("abstract"))
        return paper

    @router.get("/tour")
    def tour() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    @router.get("/results")
    def results_page() -> FileResponse:
        return FileResponse(STATIC / "results.html")

    return router


def create_app(
    pipeline_factory: Callable[[], Any] = default_pipeline, data_dir: Path = DATA, cost_log: Path = COST_LOG,
    docs_store: SessionStore | None = None, docs_llm_factory: Callable[[], Any] = default_llm,
    docs_match_floor: float = MATCH_FLOOR, public: bool | None = None,
    daily_budget_usd: float | None = None, questions_per_hour: int | None = None, uploads_only: bool | None = None,
) -> FastAPI:
    # Public mode (set PUBLIC_DEPLOY=1 when hosting) hides account details in error messages.
    public = os.environ.get("PUBLIC_DEPLOY") == "1" if public is None else public
    # UPLOADS_ONLY=1 leaves out the example collection: its pages, its data and its questions.
    uploads_only = os.environ.get("UPLOADS_ONLY") == "1" if uploads_only is None else uploads_only
    # Limits for a public deploy, overridable with DAILY_BUDGET_USD and QUESTIONS_PER_HOUR.
    cap = daily_budget_usd if daily_budget_usd is not None else float(os.environ.get("DAILY_BUDGET_USD", "2"))
    per_hour = questions_per_hour if questions_per_hour is not None else int(os.environ.get("QUESTIONS_PER_HOUR", "30"))
    usage = Usage(DailyBudget(cost_log, cap), RateLimiter(per_hour, 60 * 60),
                  QuestionLog(cost_log.parent / "_questions.jsonl"))
    app = FastAPI(title="Research comprehension", docs_url=None, redoc_url=None)
    state: dict[str, Any] = {"pipeline": None}
    lock = threading.Lock()  # the pipeline and its SQLite handles aren't built for concurrent use

    def pipeline() -> Any:
        if state["pipeline"] is None:
            state["pipeline"] = usage.guard(pipeline_factory())
        return state["pipeline"]

    def chat_llm() -> Any:
        """One model client for both collections: follow-up rewrites and answers about uploads."""
        if state.get("llm") is None:
            state["llm"] = usage.guard(docs_llm_factory())
        return state["llm"]

    page = chat_page(uploads_only)

    @app.get("/")
    def chat() -> HTMLResponse:
        return HTMLResponse(page)

    @app.get("/upload")
    def upload_page() -> RedirectResponse:
        return RedirectResponse("/", status_code=308)  # uploading now happens in the chat itself

    if not uploads_only:
        app.include_router(build_example_router(data_dir, cost_log, usage, lock, pipeline, chat_llm, public))
    store = docs_store or SessionStore(default_embed)
    app.include_router(build_docs_router(store, chat_llm, lock, cost_log, usage,
                                         docs_match_floor, public))
    app.include_router(build_usage_router(usage))
    guard_upload_size(app, store)

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app


def main() -> None:
    import uvicorn

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    port = int(os.environ.get("PORT", "8000"))
    host = os.environ.get("HOST", "127.0.0.1")  # the container sets 0.0.0.0; locally it stays private
    print(f"Research comprehension UI: http://{host}:{port}")
    uvicorn.run(create_app(), host=host, port=port, log_level="warning", proxy_headers=True)


if __name__ == "__main__":
    main()
