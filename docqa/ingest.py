"""Read uploaded files into pages of text, then cut pages into overlapping passages.

Everything here runs locally and costs nothing. The page number travels with
every passage so an answer can point at exactly where it came from.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import PurePath

import fitz

ALLOWED_TYPES = {".pdf", ".txt", ".md"}
TEXT_PAGE_CHARS = 3000      # plain-text files have no pages; split them into page-sized pieces
CHUNK_CHARS = 900
CHUNK_OVERLAP = 150
MIN_TEXT_CHARS = 20
MAX_PAGES = 500             # a 20 MB PDF can hold tens of thousands of near-empty pages
MAX_DOC_CHARS = 3_000_000  # about 1,500 dense pages; keeps one file from filling memory
MAX_TITLE_CHARS = 200


class IngestError(ValueError):
    """A file that can't be used. The message is shown to the person who uploaded it."""


@dataclass(frozen=True)
class Document:
    id: str
    name: str
    title: str
    pages: tuple[str, ...]


@dataclass(frozen=True)
class Chunk:
    doc_id: str
    page: int        # 1-based, as people count pages
    text: str


def _clean(text: str) -> str:
    text = text.replace("­", "")              # soft hyphens from PDF line breaks
    text = re.sub(r"-\n(?=[a-z])", "", text)        # re-join words hyphenated across lines
    return re.sub(r"[ \t]+", " ", re.sub(r"\n{3,}", "\n\n", text)).strip()


def _pdf_pages(data: bytes) -> tuple[list[str], str]:
    try:
        pdf = fitz.open(stream=data, filetype="pdf")
    except Exception as exc:  # PyMuPDF raises several types for corrupt input
        raise IngestError("could not be opened as a PDF") from exc
    with pdf:
        if pdf.needs_pass:
            raise IngestError("is password-protected")
        if pdf.page_count > MAX_PAGES:
            raise IngestError(f"has {pdf.page_count} pages; the limit is {MAX_PAGES}")
        pages, total = [], 0
        for page in pdf:
            text = _clean(page.get_text())
            total += len(text)
            if total > MAX_DOC_CHARS:
                raise IngestError("has too much text for one document")
            pages.append(text)
        title = (pdf.metadata or {}).get("title", "").strip()
    return pages, title


def _text_pages(data: bytes) -> tuple[list[str], str]:
    if len(data) > MAX_DOC_CHARS * 4:  # UTF-8 is at most 4 bytes per character
        raise IngestError("has too much text for one document")
    text = _clean(data.decode("utf-8", errors="replace"))
    if len(text) > MAX_DOC_CHARS:
        raise IngestError("has too much text for one document")
    first = next((line.strip() for line in text.splitlines() if line.strip()), "")
    title = first.lstrip("#").strip() if first.startswith("#") else ""
    pages = [text[i:i + TEXT_PAGE_CHARS] for i in range(0, len(text), TEXT_PAGE_CHARS)] or [""]
    return pages, title


def read_document(name: str, data: bytes) -> Document:
    """Turn one uploaded file into a Document, or raise IngestError saying why not."""
    suffix = PurePath(name).suffix.lower()
    if suffix not in ALLOWED_TYPES:
        raise IngestError(f"is not a supported type (use {', '.join(sorted(ALLOWED_TYPES))})")
    pages, title = _pdf_pages(data) if suffix == ".pdf" else _text_pages(data)
    if sum(len(p) for p in pages) < MIN_TEXT_CHARS:
        raise IngestError("has no readable text (a scanned PDF needs OCR first)")
    stem = PurePath(name).stem
    if suffix == ".pdf" and (not title or title == stem or _JUNK_TITLE.search(title)):
        title = _first_line(pages[0])  # PDF metadata is often empty, a file code, or a template leftover
    title = " ".join((title or stem).split())[:MAX_TITLE_CHARS]
    doc_id = "D" + hashlib.sha256(data).hexdigest()[:10]
    return Document(id=doc_id, name=name, title=title, pages=tuple(pages))


# Metadata titles left behind by templates, word processors and repositories.
_JUNK_TITLE = re.compile(r"latex|paper title|untitled|microsoft word|\.docx?\b|\.pdf\b|archive ouverte|^title$", re.IGNORECASE)


def _first_line(page: str) -> str:
    """The first line that reads like a title: a few words, not a page number or a header code."""
    for line in page.splitlines()[:15]:
        line = line.strip().lstrip("#").strip()
        words = line.split()
        if 3 <= len(words) <= 20 and sum(ch.isalpha() for ch in line) > len(line) * 0.6 and not _JUNK_TITLE.search(line):
            return line
    return ""


def chunk_document(doc: Document, size: int = CHUNK_CHARS, overlap: int = CHUNK_OVERLAP) -> list[Chunk]:
    """Overlapping windows inside each page, cut at a space where possible."""
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    chunks: list[Chunk] = []
    for number, page in enumerate(doc.pages, start=1):
        start = 0
        while start < len(page):
            end = min(start + size, len(page))
            if end < len(page):
                space = page.rfind(" ", start + size // 2, end)
                end = space if space > 0 else end
            piece = page[start:end].strip()
            if piece:
                chunks.append(Chunk(doc_id=doc.id, page=number, text=piece))
            if end >= len(page):
                break
            start = max(end - overlap, start + 1)
    return chunks
