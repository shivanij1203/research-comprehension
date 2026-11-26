"""Document Q&A (upload your own files). Models are faked, so nothing here calls the API."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass

import fitz
import numpy as np
import pytest

from docqa.answer import answer_question
from docqa.index import PassageIndex
from docqa.ingest import IngestError, chunk_document, read_document

DIM = 64


def fake_embed(texts: list[str]) -> np.ndarray:
    """Hashed bag of words: texts sharing words point the same way."""
    out = np.zeros((len(texts), DIM), dtype=np.float32)
    for row, text in enumerate(texts):
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            out[row, int(hashlib.md5(word.encode()).hexdigest(), 16) % DIM] += 1
    norms = np.linalg.norm(out, axis=1, keepdims=True)
    return out / np.where(norms == 0, 1, norms)


def make_pdf(pages: list[str]) -> bytes:
    doc = fitz.open()
    for text in pages:
        doc.new_page().insert_text((72, 72), text)
    return doc.tobytes()


# ---------- reading files ----------

def test_reads_a_pdf_page_by_page():
    doc = read_document("report.pdf", make_pdf(["Revenue grew in March.", "Costs fell in April."]))
    assert doc.name == "report.pdf"
    assert len(doc.pages) == 2 and "Costs fell" in doc.pages[1]


def test_reads_plain_text_and_markdown():
    doc = read_document("notes.md", b"# Policy\nRefunds take 5 days.")
    assert doc.title == "Policy" and "Refunds take 5 days" in doc.pages[0]


@pytest.mark.parametrize("name,data,reason", [
    ("virus.exe", b"MZ", "type"),
    ("empty.txt", b"   ", "no readable text"),
    ("broken.pdf", b"not a pdf", "could not be opened"),
])
def test_rejects_files_it_cannot_use(name, data, reason):
    with pytest.raises(IngestError, match=reason):
        read_document(name, data)


def test_chunks_keep_their_page_number_and_overlap():
    doc = read_document("long.txt", (" ".join(f"word{i}" for i in range(300))).encode())  # about 2,400 characters: one page
    chunks = chunk_document(doc, size=400, overlap=80)
    assert len(chunks) > 2
    assert all(c.page == 1 for c in chunks)
    assert chunks[0].text[-40:] in chunks[1].text  # overlap so a sentence is never cut in half everywhere


# ---------- search ----------

def corpus_index():
    docs = [
        read_document("refunds.txt", b"Refunds are paid within five business days of approval."),
        read_document("shipping.txt", b"Orders ship from the Tampa warehouse every weekday."),
    ]
    chunks = [c for d in docs for c in chunk_document(d)]
    index = PassageIndex(fake_embed)
    index.add(docs, chunks)
    return index


def test_search_ranks_the_relevant_passage_first():
    hits = corpus_index().search("how many days until refunds are paid, and when do orders ship", k=2)
    assert hits[0].doc.name == "refunds.txt"
    assert hits[0].score > hits[1].score


def test_document_map_has_a_node_per_document():
    graph = corpus_index().graph()
    assert [n["title"] for n in graph["nodes"]] == ["refunds", "shipping"]
    assert all(len(n["pos"]) == 3 for n in graph["nodes"])


# ---------- answering ----------

@dataclass
class _Resp:
    text: str
    cost_usd: float = 0.002
    cached: bool = False


class FakeLLM:
    def __init__(self, route: dict, answer: str = "Refunds are paid within five business days [1]."):
        self.route, self.answer, self.calls = route, answer, []

    def call(self, model, system, user, max_tokens=1024, temperature=0.0):
        self.calls.append(model)
        if "Classify" in system:
            return _Resp(json.dumps(self.route))
        return _Resp(self.answer)


ANSWERABLE = {"kind": "answerable", "reason": "asks about refund timing"}
FAKE_FLOOR = 0.3  # the hashed fake embedder scores lower than the real model


def test_answer_cites_the_document_and_page_it_used():
    llm = FakeLLM(ANSWERABLE)
    out = answer_question("When are refunds paid?", corpus_index(), llm, floor=FAKE_FLOOR)
    assert out["kind"] == "answer"
    assert "five business days" in out["answer"]
    assert out["citations"][0]["title"] == "refunds" and out["citations"][0]["page"] == 1
    assert out["cost_usd"] == pytest.approx(0.004)


def test_out_of_scope_questions_are_declined_without_writing_an_answer():
    llm = FakeLLM({"kind": "out_of_scope", "sub_category": "advice", "reason": "asks for a recommendation"})
    out = answer_question("Which supplier should I pick?", corpus_index(), llm)
    assert out["kind"] == "refusal" and len(llm.calls) == 1


def test_counting_questions_say_why_they_are_not_counted_yet():
    llm = FakeLLM({"kind": "count", "reason": "counts across documents"})
    out = answer_question("How many documents mention Tampa?", corpus_index(), llm)
    assert out["kind"] == "limited" and "count" in out["answer"].lower()


def test_weak_matches_get_a_limited_evidence_answer():
    llm = FakeLLM(ANSWERABLE)
    out = answer_question("zebra migration patterns", corpus_index(), llm, floor=FAKE_FLOOR)
    assert out["kind"] == "limited" and len(llm.calls) == 1


def test_model_saying_not_found_becomes_limited_evidence():
    llm = FakeLLM(ANSWERABLE, answer="NOT_FOUND")
    out = answer_question("When are refunds paid?", corpus_index(), llm, floor=FAKE_FLOOR)
    assert out["kind"] == "limited" and out["citations"] == []


# ---------- reading is instant; the model only runs on question time ----------

class CountingEmbed:
    def __init__(self):
        self.seen = 0

    def __call__(self, texts):
        self.seen += len(texts)
        return fake_embed(texts)


def test_adding_documents_does_not_run_the_embedding_model():
    embed = CountingEmbed()
    docs = [read_document(f"d{i}.txt", f"Topic {i} talks about refunds and orders number {i}.".encode()) for i in range(5)]
    PassageIndex(embed).add(docs, [c for d in docs for c in chunk_document(d)])
    assert embed.seen == 0


def test_question_embeds_only_keyword_candidates_and_reuses_them():
    embed = CountingEmbed()
    index = PassageIndex(embed, candidates=3)
    docs = [read_document(f"d{i}.txt", f"Section {i}: refunds arrive in {i} days. Shipping notes {i}.".encode()) for i in range(10)]
    index.add(docs, [c for d in docs for c in chunk_document(d)])
    index.search("when do refunds arrive", k=2)
    first = embed.seen
    assert first <= 1 + 3                      # the question plus at most 3 passages
    index.search("when do refunds arrive", k=2)
    assert embed.seen == first + 1             # second time only the question is embedded


def test_no_shared_words_means_no_results():
    assert corpus_index().search("zebra migration", k=3) == []


def test_untitled_pdf_uses_its_first_real_line_as_title():
    doc = read_document("P0549fe7718.pdf", make_pdf(["Deep Learning for Faces\nby A. Author", "Body text here."]))
    assert doc.title == "Deep Learning for Faces"


@pytest.mark.parametrize("junk", ["JOURNAL OF LATEX CLASS FILES, 2024", "Transaction / Regular Paper Title", "Microsoft Word - draft.docx"])
def test_template_metadata_titles_are_replaced(junk):
    pdf = fitz.open()
    pdf.new_page().insert_text((72, 72), "Attention Networks for Faces\nBody.")
    pdf.set_metadata({"title": junk})
    assert read_document("x.pdf", pdf.tobytes()).title == "Attention Networks for Faces"


# ---------- limits and robustness (from code review) ----------

def test_titles_are_capped():
    doc = read_document("t.md", ("# " + "x" * 5000 + "\nbody text here for the file").encode())
    assert len(doc.title) <= 200


def test_pdfs_over_the_page_limit_are_refused(monkeypatch):
    from docqa import ingest
    monkeypatch.setattr(ingest, "MAX_PAGES", 2)
    with pytest.raises(IngestError, match="pages"):
        read_document("long.pdf", make_pdf(["one page of text", "two pages of text", "three pages of text"]))


def test_text_over_the_size_limit_is_refused(monkeypatch):
    from docqa import ingest
    monkeypatch.setattr(ingest, "MAX_DOC_CHARS", 100)
    with pytest.raises(IngestError, match="too much text"):
        read_document("big.txt", b"word " * 100)


@pytest.mark.parametrize("text,expected", [
    ("Paid in five days [1-2].", [1, 2]), ("Paid [1; 2].", [1, 2]), ("Paid [Passage 2].", [2]), ("Paid [2], fast [2].", [2]),
])
def test_citation_forms_the_model_uses(text, expected):
    from docqa.answer import _cited
    hits = corpus_index().search("refunds paid orders ship", k=2)
    cited = _cited(text, hits)
    assert sorted(n for c in cited for n in c["ns"]) == expected


def test_keyword_search_handles_non_english_words():
    from docqa.lexical import tokenize
    assert tokenize("Naïve Bayes für Gesichter 顔認識") == ["naïve", "bayes", "für", "gesichter", "顔認識"]
