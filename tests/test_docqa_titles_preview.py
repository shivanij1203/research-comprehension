"""Titles read from a PDF's layout, and source previews that show the cited evidence."""

from __future__ import annotations

import fitz
import pytest

from docqa.ingest import read_document
from docqa.preview import claims_citing, preview


def pdf_with(lines: list[tuple[str, float]], metadata_title: str = "") -> bytes:
    pdf = fitz.open()
    page, y = pdf.new_page(), 60.0
    for text, size in lines:
        page.insert_text((50, y), text, fontsize=size)
        y += size * 1.4
    pdf.set_metadata({"title": metadata_title})
    return pdf.tobytes()


BODY = [("Body text that goes on for a while about the method and its results.", 10.0)] * 6


@pytest.mark.parametrize("lines,expected", [
    ([("Permission is granted to reproduce the tables here", 12), ("Attention Is All You Need", 17)], "Attention Is All You Need"),
    ([("LORA: LOW-RANK ADAPTATION OF LARGE LAN-", 17), ("GUAGE MODELS", 17)], "LORA: LOW-RANK ADAPTATION OF LARGE LANGUAGE MODELS"),
    ([("Facial Expression Recognition with Visual", 18), ("Transformers and Attentional Fusion", 18)],
     "Facial Expression Recognition with Visual Transformers and Attentional Fusion"),
    ([("A Survey of Multi-", 18), ("Modal Emotion Recognition", 18)], "A Survey of Multi-Modal Emotion Recognition"),
])
def test_title_is_the_largest_text_on_the_first_page(lines, expected):
    assert read_document("x.pdf", pdf_with(lines + BODY)).title == expected


def test_large_journal_banner_is_not_the_title():
    lines = [("International Journal of Computer Vision manuscript No.", 20), ("Joint Action Unit Detection for Faces", 16)]
    assert read_document("x.pdf", pdf_with(lines + BODY)).title == "Joint Action Unit Detection for Faces"


def test_journal_name_above_its_homepage_line_is_not_the_title():
    lines = [("Computer Vision and Image Understanding", 20), ("journal homepage: www.example.com/cviu", 9),
             ("Local Binary Patterns for Faces", 16)]
    assert read_document("x.pdf", pdf_with(lines + BODY)).title == "Local Binary Patterns for Faces"


def test_production_file_code_in_metadata_is_ignored():
    data = pdf_with([("Moving Faces and Looking Places", 18)] + BODY, metadata_title="pone.0015058 1..5")
    assert read_document("x.pdf", data).title == "Moving Faces and Looking Places"


def test_good_metadata_title_still_wins():
    data = pdf_with([("Contents of this publication", 18)] + BODY, metadata_title="2025 Publication 501")
    assert read_document("x.pdf", data).title == "2025 Publication 501"


FILLER = "We apply dropout to the sums of the embeddings in both stacks. " * 9
PASSAGE = FILLER + "The big model reaches 28.4 BLEU, improving over the best results by over 2.0 BLEU. " + FILLER


def test_preview_shows_the_evidence_not_the_start():
    out = preview(PASSAGE, "It scored **28.4** BLEU, beating earlier results by 2.0 [3].", 360)
    assert "28.4 BLEU" in out and "2.0 BLEU" in out
    assert out.startswith("…") and len(out) <= 361


def test_preview_starts_and_ends_on_whole_words():
    words = preview(PASSAGE, "28.4 BLEU", 200).lstrip("…").split()
    assert words[0] in PASSAGE.split() and words[-1] in PASSAGE.split()


def test_preview_falls_back_to_the_start_and_keeps_short_passages_whole():
    assert PASSAGE.startswith(preview(PASSAGE, "zebra migration", 360))
    assert preview("Refunds take five days.", "five days", 360) == "Refunds take five days."


def test_claims_citing_picks_only_the_sentences_with_that_number():
    answer = "It scored 28.4 [5]. It beat others by 2.0 [3, 4]. Training took days. [5]"
    assert claims_citing(answer, 3) == "It beat others by 2.0 [3, 4]."
    assert claims_citing(answer, 5) == "It scored 28.4 [5]. Training took days. [5]"
