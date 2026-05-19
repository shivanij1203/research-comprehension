"""Local sentence embeddings via sentence-transformers.

Uses BAAI/bge-small-en-v1.5 (384-dim, 33M params, runs on CPU in seconds).
Indexes section text into FAISS for Tier 1 vector retrieval.

No API cost — model runs locally.
"""

from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path

# Disable tokenizer parallelism to avoid forking issues when called from
# subprocesses or after another process has already used multiprocessing.
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
EMBED_DIM = 384

# Lazily-loaded shared model for one-off text embedding (schema induction, etc.)
_text_model: SentenceTransformer | None = None


def embed_texts(texts: list[str]) -> np.ndarray:
    """Embed short texts into normalized vectors. Lazy-loads the model once.

    Used by schema induction to match entity-type descriptions across runs.
    No API cost — the model runs locally.
    """
    global _text_model
    if not texts:
        return np.zeros((0, EMBED_DIM), dtype=np.float32)
    if _text_model is None:
        _text_model = SentenceTransformer(EMBED_MODEL)
    embeddings = _text_model.encode(
        texts, normalize_embeddings=True, show_progress_bar=False
    )
    return np.array(embeddings, dtype=np.float32)


class SectionIndex:
    """FAISS index over section embeddings, with SQLite-backed metadata."""

    def __init__(self, index_dir: Path | str, db_path: Path | str):
        self.index_dir = Path(index_dir)
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.index_path = self.index_dir / "sections.faiss"
        self.meta_path = self.index_dir / "sections_meta.json"
        self.db_path = Path(db_path)
        self._model: SentenceTransformer | None = None
        self._index: faiss.Index | None = None
        self._meta: list[dict] = []

    def _get_model(self) -> SentenceTransformer:
        if self._model is None:
            print(f"loading embedding model: {EMBED_MODEL}")
            self._model = SentenceTransformer(EMBED_MODEL)
        return self._model

    def _embed_batch(self, texts: list[str]) -> np.ndarray:
        model = self._get_model()
        embeddings = model.encode(
            texts,
            batch_size=32,
            show_progress_bar=True,
            normalize_embeddings=True,
        )
        return np.array(embeddings, dtype=np.float32)

    def build(self) -> None:
        """Read sections from SQLite, embed them, write FAISS index."""
        conn = sqlite3.connect(str(self.db_path))
        rows = conn.execute(
            "SELECT id, paper_id, section_name, text FROM sections"
        ).fetchall()
        conn.close()

        if not rows:
            print("no sections to embed — run extraction first")
            return

        print(f"embedding {len(rows)} sections")

        # Truncate each section to 1500 chars (~400 tokens) — enough for retrieval signal
        texts = [r[3][:1500] for r in rows]
        embeddings = self._embed_batch(texts)

        index = faiss.IndexFlatIP(EMBED_DIM)  # inner product on normalized = cosine
        index.add(embeddings)

        faiss.write_index(index, str(self.index_path))

        meta = [
            {
                "section_db_id": r[0],
                "paper_id": r[1],
                "section_name": r[2],
                "text_preview": r[3][:200],
            }
            for r in rows
        ]
        self.meta_path.write_text(json.dumps(meta, indent=2))

        # Update sections.embedding_id column so SQL queries can join
        conn = sqlite3.connect(str(self.db_path))
        for embedding_id, row in enumerate(rows):
            conn.execute(
                "UPDATE sections SET embedding_id = ? WHERE id = ?",
                (embedding_id, row[0]),
            )
        conn.commit()
        conn.close()

        print(f"wrote {self.index_path}")
        print(f"wrote {self.meta_path}")

    def load(self) -> None:
        if not self.index_path.exists():
            raise FileNotFoundError(f"index not found at {self.index_path}, run build() first")
        self._index = faiss.read_index(str(self.index_path))
        self._meta = json.loads(self.meta_path.read_text())

    def search(self, query: str, top_k: int = 8) -> list[dict]:
        """Search for top-k most similar sections."""
        if self._index is None:
            self.load()
        model = self._get_model()
        q_emb = model.encode(
            [query], normalize_embeddings=True, show_progress_bar=False
        )
        q_emb = np.array(q_emb, dtype=np.float32)
        scores, indices = self._index.search(q_emb, top_k)
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self._meta):
                continue
            entry = dict(self._meta[idx])
            entry["score"] = float(score)
            results.append(entry)
        return results
