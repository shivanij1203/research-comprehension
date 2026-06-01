"""Limited-evidence composer for in-scope questions with thin retrieval.

The third response mode in the QA pipeline, alongside the normal
composer (in-scope answer above the confidence floor) and the
refusal composer (out-of-scope refusal). Triggered when a tier
solver produces an answer whose confidence falls below the floor
documented in src/qa.CONFIDENCE_FLOOR.

The cause is not that the question was wrong (that's an out-of-scope
refusal) but that the corpus does not contain enough data to support
a confident answer. Examples surface this on sparse attributes
(latency, GPU-hours, inference time) the FER profile does not
capture.

Structure of the user-facing text, in four parts:

  1. acknowledgment    one sentence echoing the question topic; same
                       heuristic the refusal composer uses
  2. statement         fixed sentence stating that the corpus contains
                       limited evidence, with the actual confidence
                       value and the floor printed for transparency
  3. evidence_summary  itemized list of the actual facts the solver
                       returned, each annotated with paper_id and
                       per-fact confidence. Zero-fact case is
                       rendered as an explicit "no facts found" line
                       rather than an empty section
  4. suggestion        per-tier rephrase hint (e.g., Tier 7 hints
                       differ from Tier 8); falls back to a generic
                       hint when the tier is not in the per-tier map

The composer makes no LLM calls. Every piece is templated. Same
discipline as the refusal composer; same testability properties.

Tone constraints: professional, factual, no apology language, no
exclamation points, no markdown.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .domain_profile import DomainProfile
from .refusal_composer import _extract_topic as _refusal_extract_topic

LIMITED_EVIDENCE = "limited_evidence"


# --------------------------------------------------------------------------
# Templates
# --------------------------------------------------------------------------


# Per-tier suggestion table. Structure supports future per-corpus
# overrides without rewriting the rendering logic: each tier maps to a
# dict whose "default" key is the FER-tuned suggestion. A future PR can
# add domain keys ("eeg", "clinical_trials") alongside "default" and
# the resolution code at the bottom of compose_limited_evidence will
# select by profile.topic-derived key. For now only "default" is
# populated. RFC future-work note (P6+): per-corpus suggestions land
# when a second domain is validated.
PER_TIER_SUGGESTIONS: dict[str, dict[str, str]] = {
    "T1": {
        "default": (
            "Try asking about a different paper, or about a specific "
            "attribute (architecture, dataset, reported metric) that "
            "the paper is more likely to cover explicitly."
        ),
    },
    "T2": {
        "default": (
            "If the question targets an attribute that few papers "
            "report, try a related Tier 2 aggregation on a more "
            "common attribute (datasets used, metrics reported, "
            "architecture families) to see what data the corpus does "
            "contain."
        ),
    },
    "T3": {
        "default": (
            "Contradiction questions need at least two papers "
            "reporting comparable numbers. Try narrowing to a "
            "specific benchmark or metric the corpus reports more "
            "frequently."
        ),
    },
    "T4": {
        "default": (
            "Temporal questions need the relevant attribute reported "
            "across multiple years. Try a different attribute "
            "(architecture family, dataset usage) that has more "
            "consistent year-over-year coverage."
        ),
    },
    "T5": {
        "default": (
            "Citation-graph questions depend on in-corpus citations "
            "being captured. Try asking which papers are most-cited "
            "overall, or look at a different paper's citation set."
        ),
    },
    "T6": {
        "default": (
            "Multi-hop questions need both intermediate steps to "
            "return non-empty results. Try the underlying single-hop "
            "questions first to see where the data thins out."
        ),
    },
    "T7": {
        "default": (
            "Negation questions are sensitive to the canon "
            "definition; try asking which standard items ARE in the "
            "corpus first, then derive the absence yourself."
        ),
    },
    "T8": {
        "default": (
            "If the question targets a sparse numeric attribute, try "
            "narrowing it to an attribute the corpus reports more "
            "consistently (parameter counts, dataset names, "
            "accuracy values where available)."
        ),
    },
    "_fallback": {
        "default": (
            "Try rephrasing the question to target a more frequently "
            "reported attribute, or ask a related Tier 2 aggregation "
            "to see what data the corpus does contain."
        ),
    },
}


_LIMITED_STATEMENT = (
    "The corpus contains limited evidence for this question. The "
    "system found {n_facts} relevant fact(s) at a combined confidence "
    "of {conf:.2f}, below the threshold of {floor:.2f} for a "
    "confident answer."
)


_ZERO_FACTS_LINE = (
    "No relevant facts were found in the corpus for this question."
)


# --------------------------------------------------------------------------
# Dataclass
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class LimitedEvidenceResult:
    """Structured limited-evidence response.

    Carries primary="limited_evidence" as a self-describing field so
    the result is meaningful when handled outside the QAPipeline.
    """

    primary: str       # always "limited_evidence"
    confidence: float  # the solver-reported confidence that fell below
    floor: float       # the floor that was applied at the call site
    n_facts: int       # how many facts the solver returned
    acknowledgment: str
    statement: str
    evidence_summary: str
    suggestion: str
    text: str          # the four components assembled into the user-facing string


# --------------------------------------------------------------------------
# Renderers
# --------------------------------------------------------------------------


def _render_acknowledgment(question: str) -> str:
    """Reuses the refusal composer's topic-extraction heuristic.

    Same patterns and same fallback. If the heuristic does not match,
    falls back to a generic acknowledgment that does not assume a
    sub-category (this composer is not sub-category-scoped).
    """
    extracted = _refusal_extract_topic(question)
    if extracted:
        return extracted
    return "Your question asks about a corpus query that returned limited evidence."


def _render_evidence_summary(facts: list[dict[str, Any]]) -> str:
    """Render the actual facts the solver returned, with per-fact
    confidence. Empty list renders the explicit zero-facts line."""
    if not facts:
        return _ZERO_FACTS_LINE

    lines: list[str] = ["The system found the following relevant facts:"]
    for f in facts:
        paper_id = str(f.get("paper_id") or f.get("id") or "unknown").strip()
        # Per-fact confidence: prefer an explicit "confidence" key on
        # the fact, else compute nothing and omit.
        conf_str = ""
        if "confidence" in f and isinstance(f["confidence"], (int, float)):
            conf_str = f" confidence={float(f['confidence']):.2f}"
        text = str(f.get("text") or f.get("description") or "").strip()
        if not text:
            # Fall back to a concise rendering of the whole fact dict
            # so the user sees what the solver did return.
            text = ", ".join(
                f"{k}={v}" for k, v in f.items()
                if k not in ("paper_id", "id", "confidence")
            )
        lines.append(f"  - [{paper_id}{conf_str}] {text}")
    return "\n".join(lines)


def _pick_suggestion(tier: str, corpus_key: str) -> str:
    """Resolve a per-tier suggestion with corpus override fallback.

    Resolution order: PER_TIER_SUGGESTIONS[tier][corpus_key] if both
    exist; else PER_TIER_SUGGESTIONS[tier]["default"]; else the
    fallback suggestion. The corpus_key path is unused today (only
    "default" is populated) and exists so future per-corpus
    suggestions land in a single dict update.
    """
    # Normalize the tier label so "T8 (fallback from T2)" still
    # selects the T8 entry.
    base_tier = tier.split()[0] if tier else ""
    tier_entry = PER_TIER_SUGGESTIONS.get(base_tier)
    if tier_entry is None:
        tier_entry = PER_TIER_SUGGESTIONS["_fallback"]
    return tier_entry.get(corpus_key) or tier_entry["default"]


# --------------------------------------------------------------------------
# Public composer
# --------------------------------------------------------------------------


def compose_limited_evidence(
    question: str,
    confidence: float,
    floor: float,
    facts: list[dict[str, Any]],
    tier: str,
    profile: DomainProfile,
) -> LimitedEvidenceResult:
    """Render a structured limited-evidence response.

    Arguments:
      question    the original user question
      confidence  the solver-reported confidence that fell below the floor
      floor       the floor value the pipeline applied
      facts       the facts the solver returned (may be empty)
      tier        the solver tier label (e.g. "T8" or
                  "T8 (fallback from T2)"). Used for per-tier
                  suggestion selection.
      profile     the active DomainProfile. profile.topic is used to
                  derive the corpus key for per-tier suggestion
                  overrides (currently only "default" is populated)
    """
    if confidence is None:
        raise ValueError("confidence must be a number")

    # Derive a stable corpus key from profile.topic so future per-corpus
    # overrides can target it. Lowercase, alphanumeric, single token.
    corpus_key = ""
    if profile is not None and profile.topic:
        corpus_key = "".join(
            ch for ch in profile.topic.lower() if ch.isalnum()
        )[:16]

    acknowledgment = _render_acknowledgment(question)
    statement = _LIMITED_STATEMENT.format(
        n_facts=len(facts),
        conf=float(confidence),
        floor=float(floor),
    )
    evidence_summary = _render_evidence_summary(facts)
    suggestion = _pick_suggestion(tier, corpus_key)

    text = "\n\n".join([
        acknowledgment,
        statement,
        evidence_summary,
        suggestion,
    ])

    return LimitedEvidenceResult(
        primary=LIMITED_EVIDENCE,
        confidence=float(confidence),
        floor=float(floor),
        n_facts=len(facts),
        acknowledgment=acknowledgment,
        statement=statement,
        evidence_summary=evidence_summary,
        suggestion=suggestion,
        text=text,
    )
