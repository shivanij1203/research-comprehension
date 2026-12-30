"""Evaluate the upload-your-own-documents path over every PDF in data/pdfs.

    venv/bin/python scripts/eval_docqa.py              # retrieval and refusal only, no API cost
    venv/bin/python scripts/eval_docqa.py --answers    # also write answers and judge their citations (needs API credit)

Results go to data/docqa_eval_results.json. The question set is data/docqa_eval_set.json.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

# Must be set before PyTorch or FAISS load: two OpenMP runtimes with many threads segfault on macOS.
for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from docqa.answer import MATCH_FLOOR, TOP_K, answer_question  # noqa: E402
from docqa.evaluate import judge_citations, score_retrieval, summarize  # noqa: E402
from docqa.index import PassageIndex  # noqa: E402
from docqa.ingest import IngestError, chunk_document, read_document  # noqa: E402


def build_index() -> tuple[PassageIndex, float, int]:
    from src.embeddings import embed_texts

    started = time.perf_counter()
    index, read = PassageIndex(embed_texts), 0
    for pdf in sorted((ROOT / "data" / "pdfs").glob("*.pdf")):
        try:
            doc = read_document(pdf.name, pdf.read_bytes())
        except IngestError as exc:
            print(f"  skipped {pdf.name}: {exc}")
            continue
        index.add([doc], chunk_document(doc))
        read += 1
    return index, time.perf_counter() - started, read


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--answers", action="store_true", help="write answers and judge citations (costs API credit)")
    args = parser.parse_args()

    questions = json.loads((ROOT / "data" / "docqa_eval_set.json").read_text())["questions"]
    index, read_seconds, read = build_index()
    print(f"read {read} PDFs ({len(index)} passages) in {read_seconds:.0f}s")
    index.search("warm up the embedding model", k=1)

    llm = None
    if args.answers:
        from app.docs_api import default_llm
        llm = default_llm(keep_answers=True)  # public papers, so reruns can be free

    rows = []
    for q in questions:
        started = time.perf_counter()
        hits = index.search(q["question"], k=TOP_K)
        row = score_retrieval(q, hits, floor=MATCH_FLOOR, seconds=time.perf_counter() - started)
        if llm is not None:
            out = answer_question(q["question"], index, llm)
            judged = judge_citations(q["question"], out["answer"], out["citations"], llm) if out["citations"] else None
            cited_papers = [Path(c["name"]).stem for c in out["citations"]]
            row |= {"answer_kind": out["kind"], "answer": out["answer"], "cited_gold": q.get("gold_paper") in cited_papers,
                    "citations_checked": judged["checked"] if judged else 0,
                    "citations_supported": judged["supported"] if judged else 0}
        rows.append(row)
        mark = "ok " if row["correct_decision"] else "MISS"
        print(f"  {mark} {row['id']} {row['top_score']:.3f} {q['question'][:70]}")

    summary = summarize(rows) | {"pdfs_read": read, "passages": len(index), "read_seconds": round(read_seconds, 1),
                                 "match_floor": MATCH_FLOOR, "top_k": TOP_K}
    if llm is not None:
        checked = sum(r["citations_checked"] for r in rows)
        answered = [r for r in rows if r["kind"] == "answerable"]
        summary |= {"citation_support": round(sum(r["citations_supported"] for r in rows) / checked, 3) if checked else None,
                    "answers_citing_gold_paper": round(sum(r["cited_gold"] for r in answered) / len(answered), 3)}
    out = ROOT / "data" / "docqa_eval_results.json"
    out.write_text(json.dumps({"summary": summary, "rows": rows}, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
