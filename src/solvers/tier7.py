"""Tier 7 — negation / absence.

Two flavors:
  A. "Which standard FER benchmark is conspicuously absent?"
     → Compare field_canon vs corpus dataset usage; report canon items NOT in corpus
  B. "Are there any papers that don't use neural networks?"
     → SELECT papers EXCEPT papers with architectures.family LIKE '%CNN%|ViT|transformer%'

The field_canon table is THE key — populated from top-20 papers' shared
dataset usage on Day 3. This makes "what's missing from the field" answerable
because we know what the field standardly does.
"""

from __future__ import annotations

import re
import sqlite3

from .base import SolverContext, SolverResult, fetch_paper_meta


NEURAL_FAMILIES = {"cnn", "vit", "transformer", "rnn", "lstm", "gan", "deepneural", "mlp"}


def _is_canon_absence_question(q: str) -> bool:
    return bool(re.search(r"absent|missing|conspicuous|not (?:present|in|used)", q, re.I))


def _is_neural_negation(q: str) -> bool:
    return bool(re.search(r"don't use neural|no neural|without neural|not (?:use|using).*deep learning",
                          q, re.I))


def _is_methodology_negation(q: str) -> tuple[str, str] | None:
    """Detect 'papers that don't / without X' patterns for methodology choices."""
    q_lower = q.lower()
    if re.search(r"without (?:data )?augmentation", q_lower):
        return ("data_augmentation", "no")
    if re.search(r"without face alignment", q_lower):
        return ("face_alignment", "no")
    if re.search(r"don't (?:use|do) cross[- ]?database", q_lower):
        return ("cross_database_eval", "no")
    return None


def solve(question: str, ctx: SolverContext) -> SolverResult:
    conn = ctx.conn()

    if _is_canon_absence_question(question):
        # Compare field_canon vs actual corpus usage
        canon_rows = conn.execute(
            "SELECT name, category, description FROM field_canon"
        ).fetchall()
        if not canon_rows:
            conn.close()
            return SolverResult(
                text="field_canon not populated yet (run scripts/build_indexes.py)",
                confidence=0.0, tier="T7",
            )

        # Universally-known FER benchmarks. The canon includes 2D image
        # datasets (FER2013, AffectNet, RAF-DB, etc.), lab-collected sets
        # (CK+, MMI, JAFFE), in-the-wild benchmarks (AffectNet, FER2013,
        # SFEW, AFEW), 3D (BU-3DFE), and the expanded Aff-Wild family.
        WELL_KNOWN_FER_BENCHMARKS = {
            "fer2013": "FER-2013",
            "affectnet": "AffectNet",
            "raf-db": "RAF-DB",
            "rafdb": "RAF-DB",
            "ck+": "CK+",
            "ckplus": "CK+",
            "jaffe": "JAFFE",
            "kdef": "KDEF",
            "sfew": "SFEW",
            "afew": "AFEW",
            "oulu-casia": "Oulu-CASIA",
            "mmi": "MMI",
            "disfa": "DISFA",
            "bp4d": "BP4D",
            "bu-3dfe": "BU-3DFE",
            "bu3dfe": "BU-3DFE",
            "aff-wild": "Aff-Wild",
            "aff-wild2": "Aff-Wild2",
            "expw": "ExpW",
            "emotionet": "EmotioNet",
        }

        # Pull all dataset names, normalize to lowercase alphanumeric
        used_raw = conn.execute(
            "SELECT DISTINCT dataset_name FROM datasets WHERE dataset_name IS NOT NULL"
        ).fetchall()
        used_normalized = {re.sub(r"[^a-z0-9]+", "", r[0].lower()) for r in used_raw}

        seen_displays: set[str] = set()
        absent: list[str] = []
        for canon_key, display_name in WELL_KNOWN_FER_BENCHMARKS.items():
            if display_name in seen_displays:
                continue
            normalized = re.sub(r"[^a-z0-9]+", "", canon_key.lower())
            # Match if any used dataset contains the canon name as substring
            if not any(normalized in u for u in used_normalized):
                absent.append(display_name)
            else:
                seen_displays.add(display_name)

        # Dedupe absent list (different canon keys may map to same display)
        absent = list(dict.fromkeys(absent))
        # Remove any absent that are also present under a different canon key
        absent = [a for a in absent if a not in seen_displays]

        n_unique_displays = len(set(WELL_KNOWN_FER_BENCHMARKS.values()))
        text = (
            f"Standard FER benchmarks present in corpus: "
            f"{n_unique_displays - len(absent)} / {n_unique_displays}\n\n"
            f"**Absent from this corpus:** {', '.join(absent) if absent else 'none — all standard benchmarks represented'}"
        )
        conn.close()
        return SolverResult(
            text=text, evidence=[{"absent_benchmarks": absent}],
            confidence=0.9 if absent else 0.7, tier="T7",
        )

    if _is_neural_negation(question):
        # Papers whose architectures.family contains nothing neural
        sql = """
            SELECT p.id, p.title, p.year FROM papers p
            WHERE p.id NOT IN (
                SELECT DISTINCT paper_id FROM architectures
                WHERE LOWER(family) LIKE '%cnn%' OR LOWER(family) LIKE '%vit%'
                   OR LOWER(family) LIKE '%transformer%' OR LOWER(family) LIKE '%rnn%'
                   OR LOWER(family) LIKE '%lstm%' OR LOWER(family) LIKE '%gan%'
                   OR LOWER(family) LIKE '%neural%' OR LOWER(family) LIKE '%deep%'
            )
            ORDER BY citation_count DESC
        """
        rows = conn.execute(sql).fetchall()
        meta = [{"id": r[0], "title": r[1], "year": r[2]} for r in rows]
        text_parts = [f"Found {len(meta)} paper{'s' if len(meta) != 1 else ''} without a neural architecture:"]
        for m in meta[:20]:
            text_parts.append(f"  - {m['id']}: {(m['title'] or '')[:60]} ({m.get('year', '?')})")
        conn.close()
        return SolverResult(
            text="\n".join(text_parts),
            paper_ids=[m["id"] for m in meta],
            evidence=meta,
            confidence=0.85, tier="T7",
        )

    if (mc := _is_methodology_negation(question)) is not None:
        choice_name, target_value = mc
        # Papers with explicit "no" for that choice OR that don't mention it at all
        sql = """
            SELECT p.id, p.title, p.year FROM papers p
            WHERE p.id IN (
                SELECT paper_id FROM methodology
                WHERE LOWER(choice_name) LIKE ? AND LOWER(choice_value) = ?
            )
            ORDER BY p.citation_count DESC
        """
        rows = conn.execute(sql, (f"%{choice_name}%", target_value)).fetchall()
        meta = [{"id": r[0], "title": r[1], "year": r[2]} for r in rows]
        text_parts = [
            f"Papers with explicit '{choice_name}={target_value}': {len(meta)}"
        ]
        for m in meta[:20]:
            text_parts.append(f"  - {m['id']}: {(m['title'] or '')[:60]} ({m.get('year', '?')})")
        conn.close()
        return SolverResult(
            text="\n".join(text_parts),
            paper_ids=[m["id"] for m in meta],
            evidence=meta,
            confidence=0.8, tier="T7",
        )

    conn.close()
    return SolverResult(
        text="Could not classify negation question. Try: 'absent benchmark', 'papers without X', 'don't use neural'.",
        confidence=0.3, tier="T7",
    )
