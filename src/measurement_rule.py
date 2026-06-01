"""Measurement-bearing entity rule, as a validator that runs at induction time.

Promotes the RFC section 5.2 measurement-bearing rule from a human review
checklist into a function that flags proposed entity types whose schema is
likely incomplete. The rule has fired twice on FER during P3 and early P4:

  - evaluation_metric (originally had metric_name and metric_type only)
    needed `value` (number) and `dataset` (text) added. Surfaced at the
    P3 parity audit; cost a re-extraction.

  - neural_network_architecture (originally had architecture_type,
    key_components, depth_or_variant, name, key_innovation, input_modality)
    needed `params_millions` (number) added. Surfaced at the Tier 8
    iteration 1 audit; cost another re-extraction.

Both firings were caught only after extraction had already run on an
incomplete schema. This module's check, called from validate_profile,
catches the same class of omission before the profile is approved.

Discipline:

  - The check produces FLAGS, not rejections. The reviewer overrides
    where the entity is genuinely qualitative (architecture_family,
    methodology_choice, dataset_split_protocol).
  - Each flag carries a specific gap description and a suggested fix.
  - The vocabulary is configurable. The default covers FER; future
    domains can extend it without code changes.

Tiered severity (Tier 8 iteration 3 audit promotion of the rule):

  flag-strong: the entity reads as measurement-bearing but has no
    numeric value attribute at all. This is the historical FER case
    on both firings.

  flag-advisory: the entity has a numeric value attribute but no
    explicit context attribute. A `name` attribute on the entity
    counts as implicit context and softens this to advisory; it does
    not silence it, because a `name` plus a `value` without any
    explicit context anchor is the shape that lets ambiguity creep
    back in (an evaluation_metric with `value` and `metric_name` but
    no `dataset` is still missing structurally important context).

See docs/RFC-domain-general.md section 5.2.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from .domain_profile import EntityType

# --------------------------------------------------------------------------
# ValidationIssue (shared with src/domain_profile.py via re-export)
# --------------------------------------------------------------------------

Severity = Literal["error", "flag-strong", "flag-advisory"]


@dataclass(frozen=True)
class ValidationIssue:
    """One structured finding from validate_profile.

    severity:
      "error"        structural issue, blocks load (e.g., entity with
                     no attributes, duplicate entity name)
      "flag-strong"  measurement-rule violation, no numeric value at all
      "flag-advisory" measurement-rule violation, value present but no
                     explicit context anchor
    """

    severity: Severity
    entity_type: str
    code: str
    message: str
    suggested_fix: str = ""

    def __str__(self) -> str:
        scope = self.entity_type or "profile"
        return f"[{self.severity}] {scope}: {self.message}"


# --------------------------------------------------------------------------
# Configurable vocabulary
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class MeasurementRuleConfig:
    """Vocabulary lists controlling which entity types trigger the rule
    and what counts as satisfying it.

    Override per-field rather than monolithically so callers can extend
    one list without restating the others. A future EEG audit that
    finds the rule needs `latency_ms` as a value-attribute suffix
    passes a config with `value_attribute_suffixes + ("_ms",)`.
    """

    # Nouns whose presence in an entity's name or description means
    # the entity is in scope of the measurement rule. Two flavors,
    # both go through the same satisfaction check.
    measurement_nouns: tuple[str, ...] = (
        "metric", "score", "result", "evaluation", "measurement",
        "performance", "accuracy", "error rate", "count", "total",
        "parameter count", "size",
    )
    entity_kind_nouns: tuple[str, ...] = (
        "architecture", "model", "network",
    )
    # Note: "system" and "framework" were considered but dropped from
    # the default set because they false-positive too aggressively
    # (FACS = "Facial Action Coding System" surfaces "system" via
    # action_unit descriptions; "framework" surfaces on theoretical
    # entities that are not measurement-bearing). Add them via a
    # custom MeasurementRuleConfig if a future domain needs them.

    # Attribute names that count as a numeric value attribute when
    # the attribute's dtype is "number". Catches obvious-named cases.
    value_attribute_names: tuple[str, ...] = (
        "value", "score", "count", "rate", "accuracy", "n", "total",
    )

    # Attribute name suffixes that count as numeric value attributes
    # when the attribute's dtype is "number". Catches non-obvious
    # names that follow a measurement convention.
    #   _millions  -> params_millions          (FER NN architecture)
    #   _pct       -> score_pct
    #   _value     -> measurement_value
    #   _seconds   -> latency_seconds
    value_attribute_suffixes: tuple[str, ...] = (
        "_value", "_score", "_count", "_rate", "_pct", "_percent",
        "_millions", "_bytes", "_seconds",
    )

    # Nouns appearing in a numeric attribute's description that count
    # the attribute as value-like even if the attribute name is
    # idiosyncratic.
    value_description_nouns: tuple[str, ...] = (
        "value", "score", "count", "magnitude", "rate", "percentage",
        "proportion", "size", "duration",
    )

    # Attribute names whose presence satisfies the explicit-context
    # requirement.
    context_attribute_names: tuple[str, ...] = (
        "dataset", "corpus", "benchmark", "task", "setting",
        "condition", "conditions", "context", "experiment",
        "subject", "target", "applied_to",
    )


DEFAULT_CONFIG = MeasurementRuleConfig()


# --------------------------------------------------------------------------
# Low-level matching helpers
# --------------------------------------------------------------------------


def _normalize_text(text: str) -> str:
    """Lowercase and replace separating punctuation with spaces so
    underscored/hyphenated entity names match vocabulary entries.
    "neural_network_architecture" -> "neural network architecture".
    """
    if not text:
        return ""
    out_chars = []
    for ch in text.lower():
        if ch.isalnum() or ch.isspace():
            out_chars.append(ch)
        else:
            out_chars.append(" ")
    return "".join(out_chars)


def _contains_vocab_term(text: str, vocab: tuple[str, ...]) -> str | None:
    """Return the first vocab term that appears in `text`, or None.

    Multi-word vocab entries (e.g., "error rate") match by substring
    on the normalized text. Single-word entries match as whole tokens,
    so "accuracy" matches "Accuracy of detection" but not
    "inaccuracy_metric" (the latter normalizes to "inaccuracy metric"
    which contains "inaccuracy" as a token, not "accuracy" alone).
    """
    normalized = _normalize_text(text)
    if not normalized:
        return None
    tokens = set(normalized.split())
    for term in vocab:
        term_l = term.lower().strip()
        if " " in term_l:
            if term_l in normalized:
                return term
        else:
            if term_l in tokens:
                return term
    return None


def _is_value_attribute(
    attr_name: str,
    attr_dtype: str,
    attr_description: str,
    config: MeasurementRuleConfig,
) -> bool:
    """True when the attribute counts as a numeric value attribute.

    Three ways for an attribute to qualify:
      1. dtype is "number" AND name is in value_attribute_names
      2. dtype is "number" AND name ends in one of value_attribute_suffixes
      3. dtype is "number" AND description contains a value_description_noun
    """
    if attr_dtype != "number":
        return False
    name_l = attr_name.lower()
    if name_l in {n.lower() for n in config.value_attribute_names}:
        return True
    for suffix in config.value_attribute_suffixes:
        if name_l.endswith(suffix.lower()):
            return True
    if attr_description:
        desc_l = attr_description.lower()
        for noun in config.value_description_nouns:
            if noun.lower() in desc_l:
                return True
    return False


def _has_explicit_context_attribute(
    entity_type: EntityType,
    config: MeasurementRuleConfig,
) -> bool:
    """True when at least one attribute is in the context-attribute set."""
    context_set = {n.lower() for n in config.context_attribute_names}
    for attr in entity_type.attributes:
        if attr.name.lower() in context_set:
            return True
    return False


def _has_name_attribute(entity_type: EntityType) -> bool:
    """True when the entity declares a `name` attribute. Used to
    distinguish "implicit context via name" from "no context at all"
    for the advisory-flag code field."""
    return any(attr.name.lower() == "name" for attr in entity_type.attributes)


# --------------------------------------------------------------------------
# Public check
# --------------------------------------------------------------------------


def check_measurement_rule(
    entity_type: EntityType,
    config: MeasurementRuleConfig = DEFAULT_CONFIG,
) -> list[ValidationIssue]:
    """Run the measurement-rule check on one entity type.

    Returns zero or more ValidationIssue records:
      - empty list when the entity is out of scope of the rule, or
        when the entity is in scope and satisfies the rule
      - one ValidationIssue with severity="flag-strong" when the
        entity reads as measurement-bearing but has no numeric value
        attribute
      - one ValidationIssue with severity="flag-advisory" when the
        entity has a numeric value attribute but no explicit context
        attribute
    """
    trigger_text = f"{entity_type.name} {entity_type.description}"
    matched = _contains_vocab_term(trigger_text, config.measurement_nouns)
    if matched is None:
        matched = _contains_vocab_term(trigger_text, config.entity_kind_nouns)
    if matched is None:
        return []

    has_value = any(
        _is_value_attribute(attr.name, attr.dtype, attr.description, config)
        for attr in entity_type.attributes
    )
    if not has_value:
        return [
            ValidationIssue(
                severity="flag-strong",
                entity_type=entity_type.name,
                code="missing-numeric-value",
                message=(
                    f"entity type '{entity_type.name}' reads as "
                    f"measurement-bearing (matched vocabulary term "
                    f"'{matched}') but has no numeric value attribute"
                ),
                suggested_fix=(
                    "add a number-typed attribute representing the "
                    "measured value (e.g., `value`, `score`, or a "
                    "domain-specific name like `params_millions` or "
                    "`latency_ms`). The FER `evaluation_metric` added "
                    "`value`; FER `neural_network_architecture` added "
                    "`params_millions`."
                ),
            )
        ]

    if _has_explicit_context_attribute(entity_type, config):
        return []

    if _has_name_attribute(entity_type):
        return [
            ValidationIssue(
                severity="flag-advisory",
                entity_type=entity_type.name,
                code="implicit-context-only",
                message=(
                    f"entity type '{entity_type.name}' has a numeric "
                    f"value attribute and a `name` attribute, but no "
                    f"explicit context attribute (dataset, task, "
                    f"corpus, etc.). The name carries implicit "
                    f"context, but an explicit anchor reduces "
                    f"downstream ambiguity"
                ),
                suggested_fix=(
                    "consider adding an explicit context attribute "
                    "(e.g., `dataset` or `task`) so the measurement is "
                    "anchored unambiguously. The reviewer may override "
                    "this advisory if the entity name itself is "
                    "sufficient context for the domain"
                ),
            )
        ]

    return [
        ValidationIssue(
            severity="flag-advisory",
            entity_type=entity_type.name,
            code="missing-context",
            message=(
                f"entity type '{entity_type.name}' has a numeric value "
                f"attribute but no explicit context attribute and no "
                f"`name` attribute either, leaving the measurement "
                f"unanchored"
            ),
            suggested_fix=(
                "add a context attribute (e.g., `dataset`, `task`, "
                "`corpus`) and/or a `name` attribute so measured "
                "values can be attributed to specific instances"
            ),
        )
    ]
