"""Profile-driven per-paper fact extraction.

Reads a DomainProfile, builds two prompt framings from the profile's
entity_types, runs both against the paper, and merges the two extractions
via the schema-agnostic self-consistency machinery in extraction_common.

Output is a list of generic Fact records ready to insert into the EAV
`facts` table with source='profile_extractor'. The schema-specific bits
that this module owns:

  - how the profile is rendered into a system prompt
  - how parsed-JSON items are mapped into Fact records, including which
    attribute is the canonical name per entity type
  - how facts are written to the database with the source label

Everything else (paper-text rendering for the user prompt, JSON parsing,
the two-run merge with its asymmetric dedup, name and value
normalization) lives in extraction_common and is shared with the legacy
FER extractor.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass, field
from typing import Any

from .domain_profile import DomainProfile, EntityType
from .extraction_common import (
    build_user_prompt,
    merge_with_self_consistency,
    normalize_name,
    safe_json_parse,
)
from .llm_client import LLMClient
from .pdf_parser import ParsedPaper

EXTRACTION_MODEL = "claude-haiku-4-5"

# Output token cap per prompt. Raised from 4000 to 8000 after the P3 metric
# augmentation: adding `value`, `dataset`, and `conditions` to each
# evaluation_metric row roughly doubled the per-metric character count, and
# heavily-evaluated papers (cross-database accuracy on many datasets) began
# truncating mid-JSON at the 4000 cap. 7 of 100 papers wrote 0 facts because
# both prompts hit the cap and the JSON parse failed. 8000 absorbs the
# augmentation headroom. If the profile schema is augmented further later
# (e.g., another numeric attribute on a high-frequency entity type), check
# the truncation rate again before assuming this is sufficient.
EXTRACTION_MAX_TOKENS = 8000

# Every row this extractor writes to the facts table carries this source.
# The parity gate filters by it to isolate profile-extractor output from
# the rows produced by the P2 migration of the four legacy typed tables.
PROFILE_EXTRACTOR_SOURCE = "profile_extractor"


@dataclass(frozen=True)
class Fact:
    """One extracted entity instance, ready for the EAV facts table.

    `attributes` is a JSON-serializable dict; the insert helper
    serializes it with sorted keys and compact separators to match
    the migration script's output format.
    """

    entity_type: str
    name: str
    attributes: dict[str, Any]
    evidence: str
    confidence: float = 0.0


@dataclass
class ProfileExtractionResult:
    paper_id: str
    facts: list[Fact] = field(default_factory=list)
    cost_usd: float = 0.0
    cached: bool = False
    parse_errors: int = 0


def _name_attribute_for(entity_type: EntityType) -> str:
    """Which attribute holds the canonical name for facts of this type.

    Convention:
      - If the entity type declares an attribute called 'name', use it.
      - Otherwise fall back to the first attribute in declaration order.
      - If the entity type has no attributes at all, return 'name' so
        callers reading item['name'] do not blow up; the lookup will
        simply return missing.

    The FER induced profile mixes both styles: `dataset` has a `name`
    attribute, but `evaluation_metric` identifies items by `metric_name`
    and `action_unit` by `au_code`. This rule handles both without the
    profile needing extra metadata.
    """
    for attr in entity_type.attributes:
        if attr.name == "name":
            return "name"
    if entity_type.attributes:
        return entity_type.attributes[0].name
    return "name"


# --------------------------------------------------------------------------
# Prompt rendering
# --------------------------------------------------------------------------


def _render_entity_schema(entity_type: EntityType) -> str:
    """One block in the schema section of the system prompt."""
    attr_lines = []
    for attr in entity_type.attributes:
        attr_lines.append(
            f'      - "{attr.name}" ({attr.dtype}): {attr.description}'
        )
    attrs_block = "\n".join(attr_lines) if attr_lines else "      (none)"
    return (
        f'  "{entity_type.name}": list of objects, one per instance found '
        f'in the paper.\n'
        f'    # {entity_type.description}\n'
        f'    attributes:\n{attrs_block}'
    )


def build_system_prompts(profile: DomainProfile) -> tuple[str, str]:
    """Two prompt framings for the same extraction task.

    Two different framings are used so the self-consistency merge has a
    meaningful agreement signal. Agreement at confidence 1.0; single-run
    items at 0.5. The framings are intentionally not paraphrased copies
    of each other.
    """
    schema_block = "\n\n".join(
        _render_entity_schema(et) for et in profile.entity_types
    )

    prompt_a = (
        f"You are a research-paper analyst extracting structured facts "
        f"from a paper in the field of {profile.topic}.\n\n"
        f"{profile.description}\n\n"
        f"Extract the following as a single JSON object. Each top-level key "
        f"is an entity type, with a list of objects (one per instance found "
        f"in the paper) as its value:\n\n"
        f"{{\n"
        f"{schema_block}\n"
        f"}}\n\n"
        f"For each object, include every attribute listed for its entity "
        f"type plus a short 'evidence' field with a verbatim quote or "
        f"paraphrase from the paper. If an attribute is not stated, use "
        f"null. Be liberal: include every instance the paper mentions, but "
        f"do not invent facts the paper does not state.\n\n"
        f"Output ONLY the JSON object, no preamble, no markdown fences."
    )

    prompt_b = (
        f"You read a research paper in {profile.topic}. Extract facts.\n\n"
        f"Return a JSON object. Be exhaustive but only include facts the "
        f"paper actually states.\n\n"
        f"Required keys, one per entity type:\n\n"
        f"{schema_block}\n\n"
        f"For each instance, emit every declared attribute (or null if not "
        f"stated) and a brief 'evidence' field. Use the attribute names "
        f"exactly as listed. Return only valid JSON. No explanation, no "
        f"markdown."
    )

    return prompt_a, prompt_b


# --------------------------------------------------------------------------
# Item -> Fact conversion
# --------------------------------------------------------------------------


def _items_to_facts(entity_type: EntityType, items: list[Any]) -> list[Fact]:
    """Map a list of parsed JSON items for one entity type into Facts.

    The name field is taken from the attribute identified by
    _name_attribute_for. Only attributes declared in the profile survive;
    extra LLM-emitted keys are dropped (the profile is the contract).
    None-valued attributes are also dropped so the JSON encoding stays
    tight, matching the migration script's output.
    """
    if not isinstance(items, list):
        return []

    name_attr = _name_attribute_for(entity_type)
    declared_attrs = {a.name for a in entity_type.attributes}

    facts: list[Fact] = []
    for item in items:
        if not isinstance(item, dict):
            continue

        name_val = item.get(name_attr) or item.get("name") or ""
        evidence = item.get("evidence") or ""

        attrs: dict[str, Any] = {}
        for key, value in item.items():
            if key in ("evidence", name_attr):
                continue
            if key not in declared_attrs:
                continue
            if value is None:
                continue
            attrs[key] = value

        facts.append(
            Fact(
                entity_type=entity_type.name,
                name=str(name_val),
                attributes=attrs,
                evidence=str(evidence),
                confidence=0.0,
            )
        )
    return facts


# --------------------------------------------------------------------------
# Self-consistency merge on Facts
# --------------------------------------------------------------------------


def _canonical_name_part(name: str) -> str:
    """Strip a parenthetical expansion to collapse acronym/expansion pairs.

    LLMs commonly emit the same entity twice in one extraction under
    both an acronym-first form ("ViT (Vision Transformer)") and an
    acronym-alone form ("ViT"). Without this collapse, the merge keys
    differ ("vit" vs "vitvisiontransformer") and the duplicate survives
    into the fact store, inflating Tier 8 aggregates.

    Rule: take the part of `name` before the first '(', if non-empty,
    otherwise fall back to the full name. Handles:

        "ViT (Vision Transformer)" -> "ViT"
        "VTFF (Visual Transformers...)" -> "VTFF"
        "NCUFE (Nanchang University FE)" -> "NCUFE"
        "(only parens)" -> "(only parens)"    (fallback)
        "ResNet-50" -> "ResNet-50"            (no parens, unchanged)

    Does NOT solve the cross-paper alias case (CCC vs Concordance
    Correlation Coefficient with no parenthetical form anywhere),
    which is the P3.5 alias-resolution work. This is a narrow,
    in-paper fix.
    """
    if "(" not in name:
        return name
    prefix = name.split("(", 1)[0].strip()
    return prefix if prefix else name


def _fact_key(fact: Fact) -> str:
    """Identity for the cross-run merge: entity_type plus normalized name.

    Two facts of the same entity type with names that normalize to the
    same string (after stripping any parenthetical expansion) are
    treated as the same instance. Attribute differences do not break
    identity; the merge picks the longer evidence string and unions
    attributes from both sides on agreement.
    """
    return f"{fact.entity_type}:{normalize_name(_canonical_name_part(fact.name))}"


def _merge_facts(a: list[Fact], b: list[Fact]) -> list[Fact]:
    """Self-consistency merge across two extraction runs.

    Delegates the merge mechanics to extraction_common, passing Facts
    through as dicts (with a sentinel `_et_key` so the merge can call
    the key function without needing to know about Fact's shape) and
    reconstructing Fact objects from the merged dicts. The asymmetric
    dedup behavior pinned in extraction_common is preserved.
    """
    def to_dict(fact: Fact) -> dict[str, Any]:
        return {
            "_entity_type": fact.entity_type,
            "_name": fact.name,
            "evidence": fact.evidence,
            "_attributes": fact.attributes,
        }

    items_a = [to_dict(f) for f in a]
    items_b = [to_dict(f) for f in b]

    def key_fn(item: dict[str, Any]) -> str:
        return (
            f"{item['_entity_type']}:"
            f"{normalize_name(_canonical_name_part(item['_name']))}"
        )

    merged = merge_with_self_consistency(items_a, items_b, key_fn=key_fn)

    out: list[Fact] = []
    for item in merged:
        out.append(
            Fact(
                entity_type=item["_entity_type"],
                name=item["_name"],
                attributes=dict(item["_attributes"]),
                evidence=str(item.get("evidence") or ""),
                confidence=float(item.get("confidence", 0.0)),
            )
        )
    return out


# --------------------------------------------------------------------------
# Extraction pipeline
# --------------------------------------------------------------------------


def extract_paper_with_profile(
    client: LLMClient,
    paper: ParsedPaper,
    profile: DomainProfile,
) -> ProfileExtractionResult:
    """Run profile-driven self-consistent extraction on a single paper."""
    user_prompt = build_user_prompt(paper)
    system_a, system_b = build_system_prompts(profile)

    response_a = client.call(
        model=EXTRACTION_MODEL,
        system=system_a,
        user=user_prompt,
        max_tokens=EXTRACTION_MAX_TOKENS,
        temperature=0.0,
    )
    response_b = client.call(
        model=EXTRACTION_MODEL,
        system=system_b,
        user=user_prompt,
        max_tokens=EXTRACTION_MAX_TOKENS,
        temperature=0.0,
    )

    parsed_a = safe_json_parse(response_a.text)
    parsed_b = safe_json_parse(response_b.text)
    parse_errors = sum(1 for p in (parsed_a, parsed_b) if p is None)

    facts_a: list[Fact] = []
    facts_b: list[Fact] = []
    for et in profile.entity_types:
        if isinstance(parsed_a, dict):
            facts_a.extend(_items_to_facts(et, parsed_a.get(et.name) or []))
        if isinstance(parsed_b, dict):
            facts_b.extend(_items_to_facts(et, parsed_b.get(et.name) or []))

    merged = _merge_facts(facts_a, facts_b)

    return ProfileExtractionResult(
        paper_id=paper.paper_id,
        facts=merged,
        cost_usd=response_a.cost_usd + response_b.cost_usd,
        cached=response_a.cached and response_b.cached,
        parse_errors=parse_errors,
    )


# --------------------------------------------------------------------------
# DB writes
# --------------------------------------------------------------------------


def _attrs_json(d: dict[str, Any]) -> str:
    """Compact, sorted JSON for the attributes column.

    Matches src/migration.py:_attrs_json so attribute-level string
    comparison at the parity gate works without re-canonicalizing.
    """
    clean = {k: v for k, v in d.items() if v is not None}
    return json.dumps(
        clean, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    )


def insert_facts(
    conn: sqlite3.Connection,
    paper_id: str,
    facts: list[Fact],
) -> int:
    """Write a paper's facts to the EAV facts table.

    Every row is labelled with source=PROFILE_EXTRACTOR_SOURCE. The
    NOT NULL constraint on `source` would catch a bug here that
    omitted the column; the explicit value makes the parity-gate
    filter unambiguous.
    """
    rows = [
        (
            paper_id,
            f.entity_type,
            f.name,
            _attrs_json(f.attributes),
            f.evidence,
            f.confidence,
            PROFILE_EXTRACTOR_SOURCE,
        )
        for f in facts
    ]
    conn.executemany(
        "INSERT INTO facts (paper_id, entity_type, name, attributes, "
        "evidence_text, confidence, source) VALUES (?, ?, ?, ?, ?, ?, ?)",
        rows,
    )
    conn.commit()
    return len(rows)
