"""PDF → structured sections + tables.

Uses pymupdf (fitz) — fast, no GPU needed, handles multi-column reasonably.

Title is supplied externally (from manifest) since PDF-internal title detection
is unreliable across academic formats (multi-line titles, metadata stripped,
camera-ready vs preprint differences).

Output schema per paper:
    {
        "paper_id": str,
        "title": str (from manifest, not PDF),
        "abstract": str,
        "sections": [{"name": str, "text": str, "page_start": int}],
        "tables_text": [str],   # raw table text blocks
        "references": [str],    # bibliography entries
        "full_text": str,
    }
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import fitz  # pymupdf

SECTION_HEADERS_RE = re.compile(
    r"(?:^|\n)\s*"
    r"(?:(?:\d+\.?(?:\d+\.?)*\s+)|(?:[IVX]+\.?\s+))?"
    r"(abstract|introduction|related works?|literature review|background|"
    r"method(?:s|ology)?|approach|proposed (?:method|approach|model)|"
    r"experiments?|experimental (?:setup|results?)|datasets?|evaluation|"
    r"results?(?:\s+and\s+(?:discussion|analysis))?|"
    r"discussion|analysis|ablation(?:\s+study)?|"
    r"conclusion(?:s)?(?:\s+and\s+future\s+work)?|future work|"
    r"references|bibliography|acknowledg(?:e?ments?))"
    r"\s*[\n:]",
    re.IGNORECASE,
)

# Patterns for detecting an abstract section even without a clean header.
ABSTRACT_PATTERNS = [
    re.compile(r"abstract\s*[:\-—]\s*(.{200,5000}?)(?=\n\s*(?:keywords?|index terms|introduction|1\.\s|i\.\s))",
               re.IGNORECASE | re.DOTALL),
    re.compile(r"abstract\s*\n+\s*(.{200,5000}?)(?=\n\s*(?:keywords?|index terms|introduction|1\.\s|i\.\s))",
               re.IGNORECASE | re.DOTALL),
    re.compile(r"\n\s*abstract\s*\n+(.{200,5000}?)(?=\n\s*1\s|\n\s*introduction)",
               re.IGNORECASE | re.DOTALL),
]


@dataclass
class ParsedPaper:
    paper_id: str
    title: str = ""
    abstract: str = ""
    sections: list[dict[str, Any]] = field(default_factory=list)
    tables_text: list[str] = field(default_factory=list)
    references: list[str] = field(default_factory=list)
    full_text: str = ""
    n_pages: int = 0


def _clean_text(text: str) -> str:
    """De-hyphenate line breaks and normalize whitespace."""
    # De-hyphenate words split across lines: "neu-\nral" → "neural"
    text = re.sub(r"-\n([a-z])", r"\1", text)
    # Collapse internal newlines into spaces (paragraph breaks become double newlines first)
    text = re.sub(r"\n{2,}", "\n\n", text)
    text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def _extract_title_fallback(doc: fitz.Document, first_page: str) -> str:
    """Used only when no title is supplied from manifest."""
    if doc.metadata and doc.metadata.get("title"):
        t = doc.metadata["title"].strip()
        if 10 <= len(t) <= 300 and "list" not in t.lower()[:30]:
            return t
    lines = [l.strip() for l in first_page.split("\n") if l.strip()]
    for line in lines[:15]:
        if 20 <= len(line) <= 300 and not line.lower().startswith(("list", "department", "received", "abstract")):
            return line
    return ""


def _split_sections(full_text: str) -> list[dict[str, Any]]:
    """Split full text into sections by header regex.

    Returns at minimum a single 'body' section if no headers found.
    """
    matches = list(SECTION_HEADERS_RE.finditer(full_text))
    if len(matches) < 2:
        # Not enough section markers — fall back to chunking the full text
        # into ~3 equal pieces so the extractor sees varied parts of the paper.
        n = len(full_text)
        return [
            {"name": "early", "text": full_text[: n // 3], "page_start": 0},
            {"name": "middle", "text": full_text[n // 3 : 2 * n // 3], "page_start": 0},
            {"name": "late", "text": full_text[2 * n // 3 :], "page_start": 0},
        ]

    sections = []
    for i, m in enumerate(matches):
        name = (m.group(1) or "body").lower().split()[0]
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(full_text)
        text = full_text[start:end].strip()
        if len(text) >= 100:  # skip tiny matches
            sections.append({"name": name, "text": text, "page_start": 0})

    if not sections:
        return [{"name": "body", "text": full_text, "page_start": 0}]
    return sections


def _extract_abstract(sections: list[dict[str, Any]], full_text: str) -> str:
    """Extract abstract via multiple fallback patterns."""
    for s in sections:
        if s["name"] == "abstract":
            return s["text"][:5000]
    for pattern in ABSTRACT_PATTERNS:
        m = pattern.search(full_text)
        if m:
            text = m.group(1).strip()
            if 100 <= len(text) <= 5000:
                return text
    # Final fallback: take a 1500-char window starting near "abstract" mention
    m = re.search(r"abstract", full_text[:5000], re.IGNORECASE)
    if m:
        return full_text[m.end(): m.end() + 1500].strip()
    return ""


def _extract_references(sections: list[dict[str, Any]]) -> list[str]:
    """Extract individual reference entries from bibliography section."""
    ref_section = None
    for s in sections:
        if s["name"] in ("references", "bibliography"):
            ref_section = s["text"]
            break
    if not ref_section:
        return []
    # Split by "[N]" or "N." patterns at line start
    parts = re.split(r"\n\s*\[\d+\]\s*|\n\s*\d+\.\s+", ref_section)
    refs = [p.strip() for p in parts if len(p.strip()) > 30]
    return refs[:200]


def _extract_tables_text(doc: fitz.Document) -> list[str]:
    """Find table-shaped text blocks. Heuristic: blocks with multiple
    aligned numbers separated by whitespace."""
    tables: list[str] = []
    for page in doc:
        try:
            page_tables = page.find_tables()
            for t in page_tables:
                rows = t.extract()
                if rows and len(rows) >= 2:
                    flat = "\n".join(
                        " | ".join(str(c) if c is not None else "" for c in row)
                        for row in rows
                    )
                    tables.append(flat)
        except (AttributeError, Exception):
            # Older pymupdf versions don't have find_tables; skip silently
            pass
    return tables


def parse_pdf(pdf_path: Path | str, paper_id: str, manifest_title: str = "") -> ParsedPaper:
    """Parse a single PDF into a structured representation.

    `manifest_title` is the authoritative title from OpenAlex. If supplied,
    it overrides any PDF-internal extraction (which is unreliable).
    """
    pdf_path = Path(pdf_path)
    doc = fitz.open(pdf_path)
    try:
        page_texts = [page.get_text() for page in doc]
        full_text_raw = "\n".join(page_texts)
        full_text = _clean_text(full_text_raw)

        title = manifest_title or _extract_title_fallback(doc, page_texts[0] if page_texts else "")
        sections = _split_sections(full_text)
        abstract = _extract_abstract(sections, full_text)
        references = _extract_references(sections)
        tables = _extract_tables_text(doc)

        return ParsedPaper(
            paper_id=paper_id,
            title=title,
            abstract=abstract,
            sections=sections,
            tables_text=tables,
            references=references,
            full_text=full_text,
            n_pages=len(doc),
        )
    finally:
        doc.close()
