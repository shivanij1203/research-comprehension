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

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.common import AskRequest, friendly_error, log_offset, spent_since
from app.docs_api import (
    build_docs_router,
    default_embed,
    default_llm,
    guard_upload_size,
)
from app.graph import layout
from app.serialize import TIER_NAMES, to_payload
from docqa.answer import MATCH_FLOOR
from docqa.session import SessionStore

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


def create_app(
    pipeline_factory: Callable[[], Any] = default_pipeline, data_dir: Path = DATA, cost_log: Path = COST_LOG,
    docs_store: SessionStore | None = None, docs_llm_factory: Callable[[], Any] = default_llm,
    docs_match_floor: float = MATCH_FLOOR, public: bool | None = None,
) -> FastAPI:
    # Public mode (set PUBLIC_DEPLOY=1 when hosting) hides account details in error messages.
    public = os.environ.get("PUBLIC_DEPLOY") == "1" if public is None else public
    app = FastAPI(title="Research comprehension", docs_url=None, redoc_url=None)
    state: dict[str, Any] = {"pipeline": None}
    lock = threading.Lock()  # the pipeline and its SQLite handles aren't built for concurrent use

    def pipeline() -> Any:
        if state["pipeline"] is None:
            state["pipeline"] = pipeline_factory()
        return state["pipeline"]

    @app.get("/api/meta")
    def meta() -> dict[str, Any]:
        return {
            "corpus": corpus_meta(data_dir / "facts.db"),
            "tiers": TIER_NAMES,
            "examples": pick_examples(data_dir / "eval_with_outputs.json"),
            "starters": [{"label": label, "question": q} for label, q in STARTERS],
        }

    @app.get("/api/graph")
    def graph() -> dict[str, Any]:
        path = data_dir / "citation_graph.gpickle"
        if not path.exists():
            raise HTTPException(status_code=404, detail="No citation graph has been built yet.")
        return layout(path)

    @app.post("/api/ask")
    def ask(req: AskRequest) -> dict[str, Any]:
        started = time.perf_counter()
        try:
            with lock:
                offset = log_offset(cost_log)
                result = pipeline().answer(req.question)
                spent = spent_since(cost_log, offset)
        except Exception as exc:  # surfaced to the UI as a readable message, logged in full here
            log.exception("pipeline failed for question %r", req.question)
            status, message = friendly_error(exc, public=public)
            raise HTTPException(status_code=status, detail=message)
        payload = to_payload(result, int((time.perf_counter() - started) * 1000))
        payload["spent_usd"] = round(spent, 5)
        return payload

    @app.get("/api/paper/{paper_id}")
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

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    @app.get("/upload")
    def upload_page() -> FileResponse:
        return FileResponse(STATIC / "upload.html")

    store = docs_store or SessionStore(default_embed)
    app.include_router(build_docs_router(store, docs_llm_factory, lock, cost_log, docs_match_floor, public))
    guard_upload_size(app, store)

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app


def main() -> None:
    import uvicorn

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    port = int(os.environ.get("PORT", "8000"))
    print(f"Research comprehension UI: http://127.0.0.1:{port}")
    uvicorn.run(create_app(), host="127.0.0.1", port=port, log_level="warning")


if __name__ == "__main__":
    main()
