"""How often does search put the human-marked evidence in front of the judge?

    venv/bin/python -m scripts.eval_claim_retrieval            # dev and test
Free: no model calls. Embeddings are cached per article under cache/claimcheck/.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys

for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):  # torch + faiss OpenMP clash on macOS
    os.environ.setdefault(name, "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from pathlib import Path

import numpy as np

from claimcheck.benchmark import load
from claimcheck.retrieve import ArticleIndex, hit_at, recall_at

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "cache" / "claimcheck"
OUT = ROOT / "data" / "claimcheck_retrieval.json"
KS = (3, 5, 10, 20, 40)
METHODS = ("bm25", "embed", "hybrid")


def cached_embedder():
    from src.embeddings import embed_texts

    CACHE.mkdir(parents=True, exist_ok=True)

    def embed(texts: list[str]) -> np.ndarray:
        if len(texts) == 1:  # a claim: cheap, not worth caching
            return embed_texts(texts)
        key = hashlib.sha256("\n".join(texts).encode()).hexdigest()[:20]
        path = CACHE / f"{key}.npy"
        if path.exists():
            return np.load(path)
        vectors = embed_texts(texts)
        np.save(path, vectors)
        return vectors

    return embed


def run(split: str, embed) -> dict:
    items = [i for i in load(split) if i.gold]
    indexes: dict[str, ArticleIndex] = {}
    totals = {m: {f"hit@{k}": 0.0 for k in KS} | {f"recall@{k}": 0.0 for k in KS} for m in METHODS}
    for item in items:
        if item.article.id not in indexes:
            print(f"  embedding article {item.article.id} ({len(item.article.sentences)} sentences)", file=sys.stderr)
            indexes[item.article.id] = ArticleIndex(item.article, embed)
        index = indexes[item.article.id]
        for method in METHODS:
            ranked = getattr(index, method)(item.claim)
            for k in KS:
                totals[method][f"hit@{k}"] += hit_at(ranked, item.gold, k)
                totals[method][f"recall@{k}"] += recall_at(ranked, item.gold, k)
    n = len(items)
    sizes = [len(a.sentences) for a in {i.article.id: i.article for i in items}.values()]
    return {"claims_with_evidence": n, "median_article_sentences": int(np.median(sizes)),
            "methods": {m: {key: round(v / n, 3) for key, v in t.items()} for m, t in totals.items()}}


def main() -> None:
    embed = cached_embedder()
    results = {split: run(split, embed) for split in ("dev", "test")}
    OUT.write_text(json.dumps(results, indent=2))
    for split, r in results.items():
        print(f"\n{split}: {r['claims_with_evidence']} claims with human-marked evidence, "
              f"median article {r['median_article_sentences']} sentences")
        print(f"{'method':8}" + "".join(f"{'hit@' + str(k):>9}" for k in KS) + "".join(f"{'rec@' + str(k):>9}" for k in KS))
        for m, row in r["methods"].items():
            print(f"{m:8}" + "".join(f"{row[f'hit@{k}']:9.2f}" for k in KS) + "".join(f"{row[f'recall@{k}']:9.2f}" for k in KS))


if __name__ == "__main__":
    main()
