"""One upload session per visitor: its files, its index, its progress.

Sessions live in memory and expire after a few hours, so uploaded documents are
never written to disk and disappear on their own. The session id is the only
way to reach a session, so it is long and random.
"""

from __future__ import annotations

import logging
import secrets
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from docqa.index import Embedder, PassageIndex
from docqa.ingest import IngestError, chunk_document, read_document

log = logging.getLogger("research-ui.docs")

MAX_FILES = 100
MAX_FILE_BYTES = 20 * 1024 * 1024
MAX_SESSION_BYTES = 200 * 1024 * 1024
TTL_SECONDS = 3 * 60 * 60
EVICTABLE_AFTER_SECONDS = 15 * 60   # when full, a session idle this long may make room for a newcomer
MAX_SESSIONS = 40

Runner = Callable[..., None]


def _thread_runner(fn: Callable[..., None], *args: Any) -> None:
    threading.Thread(target=fn, args=args, daemon=True).start()


class StoreFull(RuntimeError):
    """Every session slot is in active use."""


@dataclass
class FileStatus:
    name: str
    state: str = "waiting"            # waiting | read | skipped
    error: str = ""
    title: str = ""
    pages: int = 0


@dataclass
class Session:
    id: str
    index: PassageIndex
    last_used: float
    files: list[FileStatus] = field(default_factory=list)
    bytes: int = 0
    reading: int = 0                  # uploads still being read
    lock: threading.Lock = field(default_factory=threading.Lock)            # guards the fields above
    read_lock: threading.Lock = field(default_factory=threading.Lock)       # one reader thread at a time
    _graph: dict[str, Any] | None = None

    def status(self) -> dict[str, Any]:
        with self.lock:
            files = [vars(f).copy() for f in self.files]
            reading = self.reading
            graph = self._graph
        read = sum(f["state"] == "read" for f in files)
        state = "reading" if reading else ("ready" if read else "empty")
        return {"id": self.id, "state": state, "total": len(files), "read": read,
                "skipped": sum(f["state"] == "skipped" for f in files), "files": files,
                "map": graph if state == "ready" else None}


class SessionStore:
    def __init__(self, embed: Embedder, runner: Runner = _thread_runner, ttl_seconds: float = TTL_SECONDS,
                 max_sessions: int = MAX_SESSIONS, max_files: int = MAX_FILES,
                 max_file_bytes: int = MAX_FILE_BYTES, max_session_bytes: int = MAX_SESSION_BYTES,
                 now: Callable[[], float] = time.time):
        self._embed, self._runner, self._now = embed, runner, now
        self.ttl, self.max_sessions = ttl_seconds, max_sessions
        self.max_files, self.max_file_bytes, self.max_session_bytes = max_files, max_file_bytes, max_session_bytes
        self._sessions: OrderedDict[str, Session] = OrderedDict()
        self._lock = threading.Lock()

    def _sweep(self) -> None:
        cutoff = self._now() - self.ttl
        for sid in [sid for sid, s in self._sessions.items() if s.last_used < cutoff]:
            del self._sessions[sid]

    def _evictable(self) -> str | None:
        """Oldest session that is empty, or idle and not reading. Active visitors are never dropped."""
        idle_cutoff = self._now() - EVICTABLE_AFTER_SECONDS
        for sid, s in self._sessions.items():
            if not s.reading and (not s.files or s.last_used < idle_cutoff):
                return sid
        return None

    def create(self) -> Session:
        with self._lock:
            self._sweep()
            while len(self._sessions) >= self.max_sessions:
                victim = self._evictable()
                if victim is None:
                    raise StoreFull("every session slot is in use")
                del self._sessions[victim]
            session = Session(id=secrets.token_urlsafe(18), index=PassageIndex(self._embed), last_used=self._now())
            self._sessions[session.id] = session
            return session

    def get(self, sid: str) -> Session | None:
        with self._lock:
            self._sweep()
            session = self._sessions.get(sid)
            if session:
                session.last_used = self._now()
                self._sessions.move_to_end(sid)
            return session

    def delete(self, sid: str) -> None:
        with self._lock:
            self._sessions.pop(sid, None)

    def _check(self, session: Session, sizes: list[tuple[str, int]]) -> None:
        """Raise ValueError with a readable message. Call with session.lock held."""
        if len(session.files) + len(sizes) > self.max_files:
            raise ValueError(f"You can upload up to {self.max_files} files in total.")
        too_big = [name for name, size in sizes if size > self.max_file_bytes]
        if too_big:
            mb = self.max_file_bytes // (1024 * 1024)
            raise ValueError(f"{', '.join(too_big)} {'is' if len(too_big) == 1 else 'are'} over the {mb} MB limit.")
        if session.bytes + sum(size for _, size in sizes) > self.max_session_bytes:
            limit = self.max_session_bytes
            shown = f"{limit // (1024 * 1024)} MB" if limit >= 1024 * 1024 else f"{limit} bytes"
            raise ValueError(f"Uploads are limited to {shown} in total.")

    def check_limits(self, session: Session, sizes: list[tuple[str, int]]) -> None:
        """Early check, before the upload is read. ingest() checks again atomically."""
        with session.lock:
            self._check(session, sizes)

    def remaining_bytes(self, session: Session) -> int:
        with session.lock:
            return self.max_session_bytes - session.bytes

    def ingest(self, session: Session, files: list[tuple[str, bytes]]) -> None:
        """Queue files for reading. Raises ValueError if they break a limit. Progress shows in status()."""
        entries = [FileStatus(name=name) for name, _ in files]
        with session.lock:
            self._check(session, [(name, len(data)) for name, data in files])
            session.files = session.files + entries
            session.bytes += sum(len(data) for _, data in files)
            session.reading += 1
        self._runner(self._read_all, session, list(zip(entries, (data for _, data in files))))

    def _read_all(self, session: Session, work: list[tuple[FileStatus, bytes]]) -> None:
        try:
            with session.read_lock:
                while work:
                    entry, data = work.pop(0)   # drop each file's bytes as soon as it's read
                    self._read_one_safely(session, entry, data)
                graph = session.index.graph()
                with session.lock:
                    session._graph = graph
        finally:
            with session.lock:
                session.reading -= 1

    def _set(self, session: Session, entry: FileStatus, **changes: Any) -> None:
        with session.lock:
            for key, value in changes.items():
                setattr(entry, key, value)

    def _read_one_safely(self, session: Session, entry: FileStatus, data: bytes) -> None:
        try:
            self._read_one(session, entry, data)
        except Exception:  # a bad file must not stop the rest; the reason goes to the log, not the visitor
            log.exception("reading %s failed", entry.name)
            self._set(session, entry, state="skipped", error=f"{entry.name} could not be read")

    def _read_one(self, session: Session, entry: FileStatus, data: bytes) -> None:
        try:
            doc = read_document(entry.name, data)
        except IngestError as exc:
            self._set(session, entry, state="skipped", error=f"{entry.name} {exc}")
            return
        first = session.index.has(doc.id)
        if first:
            self._set(session, entry, state="skipped", error=f"{entry.name} is the same as {first.name}")
            return
        session.index.add([doc], chunk_document(doc))
        self._set(session, entry, state="read", title=doc.title, pages=len(doc.pages))
