"""Routes for asking questions about your own uploaded documents.

    POST   /api/docs                 start a session, returns {"id"}
    POST   /api/docs/{id}/files      upload files (multipart field "files"); reading runs in the background
    GET    /api/docs/{id}            progress, per-file results, and the document map once ready
    POST   /api/docs/{id}/ask        ask a question; answers cite document and page
    DELETE /api/docs/{id}            forget the session and its documents now
"""

from __future__ import annotations

import asyncio
import logging
import os
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import APIRouter, File, HTTPException, Request, Response, UploadFile
from starlette.formparsers import MultiPartParser

from app.common import AskRequest, friendly_error, log_offset, spent_since
from app.usage import Usage
from docqa.answer import MATCH_FLOOR, answer_question
from docqa.followup import standalone_question
from docqa.session import Session, SessionStore, StoreFull

log = logging.getLogger("research-ui.docs")
ROOT = Path(__file__).resolve().parent.parent
EXPIRED = "This upload has expired or doesn't exist. Upload your files again."
BUSY = "Too many people are using this right now. Try again in a few minutes."
UPLOADS_IN_FLIGHT = 2          # uploads being received at once, server-wide
MULTIPART_OVERHEAD = 64 * 1024  # form boundaries and headers on top of the file bytes


def default_embed(texts: list[str]) -> np.ndarray:
    """The project's local embedding model, imported on first use so startup stays fast."""
    # PyTorch and FAISS each ship an OpenMP runtime; on macOS two runtimes with
    # many threads can segfault. One thread each avoids it (the paper pipeline does the same).
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(name, "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    from src.embeddings import embed_texts

    return embed_texts(texts)


def default_llm(keep_answers: bool = False) -> Any:
    """Model client for uploads. Prompts and answers quote private files, so by default only costs are saved."""
    from dotenv import load_dotenv

    from src.cache import APICache, CostOnlyCache
    from src.llm_client import LLMClient

    load_dotenv(ROOT / ".env")
    return LLMClient((APICache if keep_answers else CostOnlyCache)(ROOT / "cache"))


def build_docs_router(store: SessionStore, llm_factory: Callable[[], Any], lock: threading.Lock,
                      cost_log: Path, usage: Usage, match_floor: float = MATCH_FLOOR,
                      public: bool = False) -> APIRouter:
    router = APIRouter(prefix="/api/docs")
    state: dict[str, Any] = {"llm": None}
    uploads = asyncio.Semaphore(UPLOADS_IN_FLIGHT)

    def session_or_404(sid: str) -> Session:
        session = store.get(sid)
        if session is None:
            raise HTTPException(status_code=404, detail=EXPIRED)
        return session

    def llm() -> Any:
        if state["llm"] is None:
            state["llm"] = llm_factory()
        return state["llm"]

    @router.post("", status_code=201)
    def create() -> dict[str, str]:
        try:
            return {"id": store.create().id}
        except StoreFull:
            raise HTTPException(status_code=503, detail=BUSY)

    @router.post("/{sid}/files", status_code=202)
    async def upload(sid: str, files: list[UploadFile] = File(...)) -> dict[str, Any]:
        session = session_or_404(sid)
        if uploads.locked():
            raise HTTPException(status_code=503, detail=BUSY)
        async with uploads:
            try:
                store.check_limits(session, [(f.filename or "untitled", 0) for f in files])
                payload, budget = [], store.remaining_bytes(session)
                for f in files:
                    # Read one byte past each limit, so an oversize file is caught without reading all of it.
                    data = await f.read(min(store.max_file_bytes, budget) + 1)
                    name = Path(f.filename or "untitled").name
                    store.check_limits(session, [(name, len(data))] + [(n, len(d)) for n, d in payload])
                    payload.append((name, data))
                    budget -= len(data)
                store.ingest(session, payload)
            except ValueError as exc:
                raise HTTPException(status_code=413, detail=str(exc))
        return session.status()

    @router.get("/{sid}")
    def status(sid: str) -> dict[str, Any]:
        return session_or_404(sid).status()

    @router.post("/{sid}/ask")
    def ask(sid: str, req: AskRequest, request: Request) -> dict[str, Any]:
        session = session_or_404(sid)
        if session.status()["read"] == 0:
            raise HTTPException(status_code=409, detail="Upload at least one readable file first.")
        usage.admit(request)
        started = time.perf_counter()
        try:
            with lock:  # shared with the paper demo: one model call at a time keeps spend tracking exact
                offset = log_offset(cost_log)
                question, _ = standalone_question(req.question, req.turns(), llm())
                body = answer_question(question, session.index, llm(), floor=match_floor)
                spent = spent_since(cost_log, offset)
        except Exception as exc:  # shown to the person as a readable message, logged in full here
            log.exception("document question failed")  # never the question: it can quote a private file
            code, message = friendly_error(exc, public=public, saved_answers=False)
            raise HTTPException(status_code=code, detail=message)
        body["spent_usd"] = round(spent, 5)
        body["question"], body["read_as"] = req.question, question if question != req.question else None
        body["event_id"] = usage.log.record(route="docs", kind=body["kind"], seconds=time.perf_counter() - started,
                                            spent_usd=spent, stages=body.get("timings"))
        return body

    @router.delete("/{sid}", status_code=204)
    def forget(sid: str) -> Response:
        store.delete(sid)
        return Response(status_code=204)

    return router


def guard_upload_size(app: Any, store: SessionStore) -> None:
    """Refuse an upload by its Content-Length before any of it is received, and keep accepted ones in memory."""
    # The parser moves files over 1 MB to a temporary file on disk; the page promises uploads never go there.
    MultiPartParser.max_file_size = store.max_session_bytes + MULTIPART_OVERHEAD

    @app.middleware("http")
    async def check_length(request: Request, call_next: Callable[..., Any]) -> Any:
        if request.method == "POST" and request.url.path.endswith("/files") and request.url.path.startswith("/api/docs/"):
            length = request.headers.get("content-length")
            limit = store.max_session_bytes + MULTIPART_OVERHEAD
            if length is None or not length.isdigit():
                return _json(411, "Uploads need a Content-Length header.")
            if int(length) > limit:
                return _json(413, f"Uploads are limited to {store.max_session_bytes // (1024 * 1024) or 1} MB in total.")
        return await call_next(request)


def _json(status: int, detail: str) -> Any:
    from fastapi.responses import JSONResponse

    return JSONResponse(status_code=status, content={"detail": detail})
