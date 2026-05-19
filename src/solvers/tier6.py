"""Tier 6 — multi-hop / compositional.

Compose two tiers. Examples:
  - "What datasets does the highest-cited paper use, and which others use them too?"
    → Step 1 (Tier 5): identify highest-cited paper
    → Step 2 (Tier 2): list its datasets
    → Step 3 (Tier 2): for each dataset, find other papers using it
  - "Among papers using ImageNet, which report results without data augmentation?"
    → Step 1 (Tier 2): paper IDs using ImageNet
    → Step 2 (filter): intersect with methodology where data_augmentation = no
"""

from __future__ import annotations

import re

from .base import SolverContext, SolverResult, fetch_paper_meta


def _looks_like_among_filter(q: str) -> str | None:
    """If question is 'among papers using X, which Y?', return X."""
    m = re.search(r"among (?:papers? )?(?:using|with) ([a-z0-9\-_+ ]+?)(?:,| which| that)", q, re.I)
    if m:
        return m.group(1).strip()
    return None


def _extract_methodology_filter(q: str) -> tuple[str, bool] | None:
    """Detect a methodology negation/positive filter."""
    q_lower = q.lower()
    if re.search(r"(?:without|don't use|do not use|no) data augmentation", q_lower):
        return ("data_augmentation", False)
    if re.search(r"(?:with|using) data augmentation", q_lower):
        return ("data_augmentation", True)
    if re.search(r"in[- ]the[- ]wild", q_lower):
        return ("in_the_wild", True)
    if re.search(r"lab[- ](?:controlled|setting)", q_lower):
        return ("in_the_wild", False)
    return None


def solve(question: str, ctx: SolverContext) -> SolverResult:
    """Composed answer using SQL filter + retrieval."""
    conn = ctx.conn()

    among_target = _looks_like_among_filter(question)
    method_filter = _extract_methodology_filter(question)

    if among_target:
        target = among_target.lower().strip()
        # Find papers using that dataset/term
        rows = conn.execute(
            "SELECT DISTINCT paper_id FROM datasets WHERE LOWER(dataset_name) LIKE ?",
            (f"%{target}%",),
        ).fetchall()
        candidate_ids = [r[0] for r in rows]
        if not candidate_ids:
            conn.close()
            return SolverResult(
                text=f"No papers in corpus use '{target}' as a dataset.",
                confidence=0.7, tier="T6",
            )

        # If there's a methodology filter, intersect
        if method_filter:
            choice_name, expected_value = method_filter
            placeholders = ",".join("?" * len(candidate_ids))
            value_pattern = "yes" if expected_value else "no"
            method_rows = conn.execute(
                f"SELECT DISTINCT paper_id FROM methodology "
                f"WHERE paper_id IN ({placeholders}) "
                f"AND LOWER(choice_name) LIKE ? AND LOWER(choice_value) = ?",
                candidate_ids + [f"%{choice_name}%", value_pattern],
            ).fetchall()
            filtered_ids = [r[0] for r in method_rows]

            meta_rows = fetch_paper_meta(conn, filtered_ids)
            n = len(filtered_ids)
            text_parts = [
                f"Found {n} paper{'s' if n != 1 else ''} using '{target}' "
                f"with '{choice_name}={value_pattern}':"
            ]
            for m in meta_rows:
                text_parts.append(f"  - {m['id']}: {(m.get('title') or '')[:60]} ({m.get('year', '?')})")
            conn.close()
            return SolverResult(
                text="\n".join(text_parts), paper_ids=filtered_ids,
                evidence=[{"step1_dataset": target, "step1_match_count": len(candidate_ids),
                           "step2_method_filter": f"{choice_name}={value_pattern}",
                           "step2_match_count": n}],
                confidence=0.85, tier="T6",
            )

        # No method filter — just list papers using the dataset
        meta_rows = fetch_paper_meta(conn, candidate_ids)
        n = len(candidate_ids)
        text_parts = [f"Found {n} paper{'s' if n != 1 else ''} using '{target}':"]
        for m in meta_rows[:30]:
            text_parts.append(f"  - {m['id']}: {(m.get('title') or '')[:60]} ({m.get('year', '?')})")
        conn.close()
        return SolverResult(
            text="\n".join(text_parts), paper_ids=candidate_ids,
            confidence=0.9, tier="T6",
        )

    # Default multi-hop: highest-cited paper's datasets + which others use them
    if re.search(r"highest[- ]cited|most[- ]cited|top[- ]cited", question, re.I):
        top_paper_row = conn.execute(
            "SELECT id, title FROM papers ORDER BY citation_count DESC LIMIT 1"
        ).fetchone()
        if top_paper_row:
            top_id, top_title = top_paper_row
            ds_rows = conn.execute(
                "SELECT DISTINCT dataset_name FROM datasets WHERE paper_id = ? AND dataset_name IS NOT NULL",
                (top_id,),
            ).fetchall()
            datasets = [r[0] for r in ds_rows]

            text_parts = [f"Highest-cited paper: {top_id} — {top_title[:60]}"]
            text_parts.append(f"Datasets used: {', '.join(datasets) if datasets else 'none'}")
            text_parts.append("")
            text_parts.append("Other corpus papers using each dataset:")

            evidence = []
            related: set[str] = set()
            for ds in datasets:
                other_rows = conn.execute(
                    "SELECT DISTINCT paper_id FROM datasets WHERE LOWER(dataset_name) = LOWER(?) "
                    "AND paper_id != ?",
                    (ds, top_id),
                ).fetchall()
                others = [r[0] for r in other_rows]
                related.update(others)
                text_parts.append(f"  {ds}: {len(others)} paper{'s' if len(others) != 1 else ''}")
                evidence.append({"dataset": ds, "other_paper_ids": others})

            conn.close()
            return SolverResult(
                text="\n".join(text_parts),
                paper_ids=[top_id] + sorted(related),
                evidence=evidence,
                confidence=0.9, tier="T6",
            )

    conn.close()
    return SolverResult(
        text="Could not parse multi-hop structure. Try rephrasing as 'among papers using X, which use Y?' or 'datasets of the highest-cited paper'.",
        confidence=0.3, tier="T6",
    )
