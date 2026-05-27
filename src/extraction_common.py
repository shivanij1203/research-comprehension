"""Schema-agnostic helpers shared between the FER extractor and the
profile-driven extractor.

Nothing in this module knows anything about specific entity types, the
domain profile, or which table to write to. Each extractor module owns:
  - its system prompts (FER-hardcoded vs profile-templated)
  - its parsed-JSON schema validation (which keys it expects)
  - its key function for the self-consistency merge
  - its row-writing logic against the database

What lives here is the pure work that doesn't depend on any of that:
JSON parsing tolerance, name and value normalization, paper-text
rendering for prompts, and the generic two-run agreement merge.
"""

from __future__ import annotations

import json
import re
from typing import Any, Callable

from .pdf_parser import ParsedPaper

MAX_INPUT_TOKENS = 8000  # truncate long papers; rendering targets ~4500 tokens


def strip_code_fences(text: str) -> str:
    """Strip a leading ```json (or ```) fence and the trailing ``` fence.

    Some models wrap JSON in fences despite instructions to the contrary.
    No-op on text that has no fences.
    """
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    return text


def safe_json_parse(text: str) -> dict[str, Any] | None:
    """Best-effort JSON parsing with fence stripping and regex fallback.

    Returns None when no valid JSON object can be recovered. Callers decide
    how to handle None (the extractors treat it as a parse failure and count
    it in the result).
    """
    text = strip_code_fences(text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.DOTALL)
        if m:
            try:
                return json.loads(m.group(0))
            except json.JSONDecodeError:
                pass
    return None


def normalize_name(s: str | None) -> str:
    """Generic alphanumeric-lowercase-squash normalization.

    This is a *generic* name normalizer. It lowercases, strips every
    non-alphanumeric character, and collapses to a single string. Examples:
      "AffectNet"      -> "affectnet"
      "Affect-Net"     -> "affectnet"
      "ResNet-50"      -> "resnet50"

    What this does NOT do, and what callers must NOT assume:
      - It does not know that "CK+" and "Extended Cohn-Kanade" are aliases.
      - It does not know that "F1" and "F1-score" are the same metric.
      - It does not handle Unicode case folding beyond Python's .lower().

    Domain-aware aliasing (CK+ <-> Extended Cohn-Kanade, etc.) requires
    field knowledge and belongs in the extractor or in a canon-driven
    alias table, not here.
    """
    if not s:
        return ""
    s = s.lower()
    s = re.sub(r"[^a-z0-9]+", "", s)
    return s


def normalize_value(s: Any) -> str:
    """Normalize a value string, with yes/no/true/false synonym collapsing.

    Useful for methodology choices where the LLM may say "yes", "true",
    or "1" interchangeably. Domain-specific value canonicalization
    (mapping "ResNet50" to "ResNet-50" canonical form) does not happen
    here for the same reason normalize_name does not handle aliases.
    """
    if s is None:
        return ""
    s = str(s).lower().strip()
    if s in ("yes", "y", "true", "1"):
        return "yes"
    if s in ("no", "n", "false", "0"):
        return "no"
    return s


def try_float(v: Any) -> float | None:
    """Coerce a value to float, tolerating units and percent signs.

    Returns None if nothing numeric can be extracted. "72%" becomes 72.0,
    "0.72 (top-1)" becomes 0.72.
    """
    if v is None:
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        if isinstance(v, str):
            cleaned = re.sub(r"[^0-9.\-]", "", v)
            try:
                return float(cleaned) if cleaned else None
            except ValueError:
                return None
        return None


def build_user_prompt(paper: ParsedPaper) -> str:
    """Render a paper's text into a budget-controlled extraction prompt.

    Profile-agnostic: every extractor consumes the same paper text. The
    extractor's system prompt is what changes between FER-hardcoded and
    profile-templated; the user-prompt body is shared.

    Priority order for sections:
      1. Title and abstract (always included)
      2. Method, experiments, results, discussion sections
      3. Any other non-references sections
      4. Raw table text (up to 5 tables, 6000 chars combined)

    The total section budget is 18000 characters (~4500 tokens).
    """
    parts: list[str] = []
    if paper.title:
        parts.append(f"TITLE: {paper.title}\n")
    if paper.abstract:
        parts.append(f"ABSTRACT:\n{paper.abstract[:2500]}\n")

    priority = {"method", "methods", "methodology", "approach", "experiments",
                "evaluation", "results", "discussion"}
    other_sections: list[dict[str, Any]] = []
    priority_sections: list[dict[str, Any]] = []
    for s in paper.sections:
        if s["name"] in priority:
            priority_sections.append(s)
        elif s["name"] not in {"references", "bibliography", "abstract",
                               "acknowledgements"}:
            other_sections.append(s)

    budget_chars = 18000
    used = 0
    for s in priority_sections + other_sections:
        text = s["text"][:4000]
        if used + len(text) > budget_chars:
            text = text[: budget_chars - used]
        parts.append(f"\n## {s['name'].upper()}\n{text}\n")
        used += len(text)
        if used >= budget_chars:
            break

    if paper.tables_text:
        tables_blob = "\n\n".join(paper.tables_text[:5])[:6000]
        parts.append(f"\n## TABLES (raw)\n{tables_blob}\n")

    return "".join(parts)


def merge_with_self_consistency(
    items_a: list[dict[str, Any]],
    items_b: list[dict[str, Any]],
    key_fn: Callable[[dict[str, Any]], str],
    evidence_key: str = "evidence",
) -> list[dict[str, Any]]:
    """Two-run self-consistency merge over a list of dict items.

    Identity is determined ENTIRELY by the string the `key_fn` callback
    returns. Items in `items_a` and `items_b` with the same key are
    considered the same fact; their merged record gets confidence=1.0
    and the longer of the two evidence strings. Items present in only
    one of the two lists get confidence=0.5.

    Callers are responsible for case sensitivity, whitespace, and any
    entity-specific normalization inside their `key_fn`. This function
    does NOT lowercase, strip, or otherwise transform keys before
    comparing them. If you want "AffectNet" and "affectnet" to merge,
    your key_fn must produce the same string for both (typically by
    calling normalize_name on the relevant field).

    Duplicate-key handling is asymmetric to match the original FER
    behavior:
      - items_a passes through unfiltered: every item is appended to
        the output (duplicates included). The `seen` set on the items_a
        side is used only to filter items_b, not items_a itself.
      - items_b is deduplicated to *last* occurrence (later items in
        items_b override earlier ones with the same key) before the
        merge.

    The asymmetry exists because items_a is the "primary" pass and
    items_b is the "consistency check" pass; if A reports the same
    fact twice (e.g., the LLM emits the same dataset under two slightly
    different attribute combinations), both are preserved and the merge
    still flags whichever has a partner in B.

    Non-dict items are silently dropped. Empty input lists are safe.
    """
    keys_b: dict[str, dict[str, Any]] = {}
    for item in items_b:
        if isinstance(item, dict):
            keys_b[key_fn(item)] = item  # last occurrence wins

    out: list[dict[str, Any]] = []
    seen_in_a: set[str] = set()

    for item in items_a:
        if not isinstance(item, dict):
            continue
        k = key_fn(item)
        seen_in_a.add(k)
        merged = dict(item)
        if k in keys_b:
            merged["confidence"] = 1.0
            ev_a = item.get(evidence_key) or ""
            ev_b = keys_b[k].get(evidence_key) or ""
            merged[evidence_key] = ev_a if len(ev_a) >= len(ev_b) else ev_b
        else:
            merged["confidence"] = 0.5
        out.append(merged)

    for k, item in keys_b.items():
        if k not in seen_in_a:
            merged = dict(item)
            merged["confidence"] = 0.5
            out.append(merged)

    return out
