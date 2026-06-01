"""Overlay loader for stale-gold corrections discovered via the audit protocol.

When a Tier audit's post-implementation eval verification (template
Section 6c) tags a question as Bucket B.1, the corrected gold answer
lands in `data/eval_set_corrections.json` rather than by editing the
submitted-artifact `data/eval_set.json` in place. This module loads the
overlay, validates every entry against the required schema, and
applies the corrections to an in-memory eval set before scoring.

Hard-fail discipline: any correction entry whose `audit_doc` field is
missing or points to a non-existent file aborts the load. This is the
structural protection against silent gold rewrites; without it, a
correction could ship without an audit trail and the overlay would
become a quiet rewrite of the historical record.

Required schema per correction (matches template Section 6d):

    {
      "question_id":    "Q40",
      "corrected_gold": "<new gold answer text>",
      "rationale":      "<one paragraph on why the original was stale>",
      "audit_doc":      "docs/audits/tierN-audit-iterM.md",
      "added_at":       "<ISO date>"
    }

Operational rules enforced here:

  - `data/eval_set.json` is never modified by this module.
  - If the corrections file is absent, the eval set is returned unchanged.
  - If any required field is missing on any entry, raise ValueError.
  - If any `audit_doc` does not exist on disk (relative to repo root),
    raise FileNotFoundError.
  - If two corrections target the same question_id, raise ValueError.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REQUIRED_FIELDS: tuple[str, ...] = (
    "question_id",
    "corrected_gold",
    "rationale",
    "audit_doc",
    "added_at",
)


@dataclass(frozen=True)
class Correction:
    question_id: str
    corrected_gold: str
    rationale: str
    audit_doc: str
    added_at: str


def load_corrections(
    corrections_path: Path | str,
    repo_root: Path | str,
) -> dict[str, Correction]:
    """Load and validate the corrections overlay.

    Returns a mapping question_id -> Correction. Empty if the
    corrections file does not exist.

    Raises ValueError on missing required fields, duplicate question_id
    entries, or malformed file contents. Raises FileNotFoundError on
    any audit_doc that does not resolve under repo_root.
    """
    path = Path(corrections_path)
    root = Path(repo_root)

    if not path.exists():
        return {}

    try:
        raw = json.loads(path.read_text())
    except json.JSONDecodeError as e:
        raise ValueError(
            f"corrections file is not valid JSON: {path} ({e})"
        ) from e

    if not isinstance(raw, list):
        raise ValueError(
            f"corrections file must contain a JSON list at top level, "
            f"got {type(raw).__name__}"
        )

    out: dict[str, Correction] = {}
    for i, entry in enumerate(raw):
        if not isinstance(entry, dict):
            raise ValueError(
                f"corrections[{i}] is not an object"
            )
        missing = [f for f in REQUIRED_FIELDS if f not in entry]
        if missing:
            raise ValueError(
                f"corrections[{i}] missing required field(s): "
                f"{', '.join(missing)}"
            )

        audit_doc_path = root / entry["audit_doc"]
        if not audit_doc_path.exists():
            raise FileNotFoundError(
                f"corrections[{i}] audit_doc not found: "
                f"{audit_doc_path}. Every correction must cite an "
                f"existing audit doc; this is the structural "
                f"protection against silent gold rewrites."
            )

        qid = entry["question_id"]
        if qid in out:
            raise ValueError(
                f"corrections[{i}] duplicate question_id: {qid} "
                f"already corrected by an earlier entry"
            )

        out[qid] = Correction(
            question_id=qid,
            corrected_gold=entry["corrected_gold"],
            rationale=entry["rationale"],
            audit_doc=entry["audit_doc"],
            added_at=entry["added_at"],
        )

    return out


def apply_corrections(
    eval_set: list[dict[str, Any]],
    corrections: dict[str, Correction],
) -> list[dict[str, Any]]:
    """Return a new eval set with corrected gold answers in place.

    Does not mutate the input. Questions whose id appears in
    `corrections` have their `gold_answer` field replaced with the
    corrected value; everything else passes through unchanged.
    """
    out: list[dict[str, Any]] = []
    for q in eval_set:
        qid = q.get("id")
        if qid in corrections:
            updated = dict(q)
            updated["gold_answer"] = corrections[qid].corrected_gold
            out.append(updated)
        else:
            out.append(q)
    return out


def format_active_corrections(corrections: dict[str, Correction]) -> str:
    """Human-readable summary of which corrections are active.

    The eval runner prints this at startup so the user sees what is
    overriding the submitted-artifact gold answers in this run.
    """
    if not corrections:
        return "no gold corrections active for this run"
    lines = [f"gold corrections active ({len(corrections)}):"]
    for c in corrections.values():
        lines.append(f"  {c.question_id}: {c.audit_doc} ({c.added_at})")
    return "\n".join(lines)
