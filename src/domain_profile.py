"""Domain profile: the topic-specific ontology that drives the whole pipeline.

A DomainProfile decouples everything field-specific (which entities and
attributes to extract, what the field's canon is) from the field-agnostic
machinery. It is induced by schema_induction.py, reviewed by a human, then
frozen and consumed by the extractor and the solvers.

See docs/RFC-domain-general.md sections 4 and 5.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

VALID_DTYPES: tuple[str, ...] = ("text", "number", "bool")

Severity = Literal["error", "flag-strong", "flag-advisory"]


@dataclass(frozen=True)
class ValidationIssue:
    """One structured finding from validate_profile.

    severity:
      "error"         structural issue, blocks load when load_profile is
                      called with validate=True (e.g., entity with no
                      attributes, duplicate entity name, invalid dtype)
      "flag-strong"   measurement-bearing entity has no numeric value
                      attribute at all (see src/measurement_rule.py)
      "flag-advisory" measurement-bearing entity has a value but no
                      explicit context attribute. A `name` attribute
                      softens this to advisory but does not silence it.
    """

    severity: Severity
    entity_type: str
    code: str
    message: str
    suggested_fix: str = ""

    def __str__(self) -> str:
        scope = self.entity_type or "profile"
        return f"[{self.severity}] {scope}: {self.message}"


@dataclass(frozen=True)
class Attribute:
    """One attribute of an entity type. dtype drives Tier 8 numeric handling."""

    name: str
    dtype: str
    description: str = ""


@dataclass(frozen=True)
class EntityType:
    """One kind of thing extracted from every paper (dataset, metric, ...)."""

    name: str
    description: str
    is_canonical: bool = False
    attributes: tuple[Attribute, ...] = ()


@dataclass(frozen=True)
class CanonItem:
    """A standard item the field is expected to use (drives Tier 7 negation)."""

    name: str
    category: str
    description: str = ""


@dataclass(frozen=True)
class DomainProfile:
    """The induced, reviewed ontology for one research corpus."""

    topic: str
    description: str
    entity_types: tuple[EntityType, ...] = ()
    canon: tuple[CanonItem, ...] = ()

    def numeric_attributes(self) -> tuple[str, ...]:
        """All attribute names with dtype 'number', de-duplicated, in order."""
        out: list[str] = []
        for et in self.entity_types:
            for attr in et.attributes:
                if attr.dtype == "number" and attr.name not in out:
                    out.append(attr.name)
        return tuple(out)

    def entity_type(self, name: str) -> EntityType | None:
        """Look up an entity type by name, case-insensitively."""
        key = name.strip().lower()
        for et in self.entity_types:
            if et.name.strip().lower() == key:
                return et
        return None

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a plain dict for JSON storage."""
        return {
            "topic": self.topic,
            "description": self.description,
            "entity_types": [
                {
                    "name": et.name,
                    "description": et.description,
                    "is_canonical": et.is_canonical,
                    "attributes": [
                        {
                            "name": a.name,
                            "dtype": a.dtype,
                            "description": a.description,
                        }
                        for a in et.attributes
                    ],
                }
                for et in self.entity_types
            ],
            "canon": [
                {"name": c.name, "category": c.category, "description": c.description}
                for c in self.canon
            ],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DomainProfile":
        """Build a profile from a plain dict, coercing loosely-typed input.

        Tolerant by design: external/LLM-produced JSON is normalized here, and
        validate_profile() reports any remaining structural problems.
        """
        if not isinstance(data, dict):
            raise ValueError("domain profile must be a JSON object")

        entity_types = tuple(
            EntityType(
                name=str(et.get("name", "")).strip(),
                description=str(et.get("description", "")).strip(),
                is_canonical=bool(et.get("is_canonical", False)),
                attributes=tuple(
                    Attribute(
                        name=str(a.get("name", "")).strip(),
                        dtype=str(a.get("dtype", "text")).strip().lower(),
                        description=str(a.get("description", "")).strip(),
                    )
                    for a in (et.get("attributes") or [])
                    if isinstance(a, dict)
                ),
            )
            for et in (data.get("entity_types") or [])
            if isinstance(et, dict)
        )
        canon = tuple(
            CanonItem(
                name=str(c.get("name", "")).strip(),
                category=str(c.get("category", "")).strip(),
                description=str(c.get("description", "")).strip(),
            )
            for c in (data.get("canon") or [])
            if isinstance(c, dict)
        )
        return cls(
            topic=str(data.get("topic", "")).strip(),
            description=str(data.get("description", "")).strip(),
            entity_types=entity_types,
            canon=canon,
        )


def load_profile(
    path: Path | str,
    validate: bool = False,
) -> DomainProfile:
    """Read and parse a domain profile JSON file.

    If `validate=True`, run validate_profile on the parsed result and
    raise ValueError if any severity="error" issues are present. Flag-
    severity issues (flag-strong, flag-advisory) are non-fatal under this
    flag and the caller is expected to handle them by calling
    validate_profile separately if they want to surface flag content.

    The default (validate=False) preserves existing call-site behavior:
    parse and return, with no validation side effects.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"domain profile not found: {p}")
    profile = DomainProfile.from_dict(json.loads(p.read_text()))
    if validate:
        issues = validate_profile(profile)
        errors = [i for i in issues if i.severity == "error"]
        if errors:
            joined = "\n  ".join(str(e) for e in errors)
            raise ValueError(
                f"domain profile failed structural validation:\n  {joined}"
            )
    return profile


def save_profile(profile: DomainProfile, path: Path | str) -> None:
    """Write a domain profile to a JSON file, creating parent dirs."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(profile.to_dict(), indent=2) + "\n")


def validate_profile(profile: DomainProfile) -> list[ValidationIssue]:
    """Return a list of structured issues. An empty list means valid.

    Two categories of issue surface here:

      severity="error"        structural problems that block downstream use
                              (empty fields, duplicate names, invalid
                              dtypes). These are the bullets in the
                              section 5.5 review gate that have always
                              been checked.

      severity="flag-strong" / "flag-advisory"
                              measurement-bearing entity rule findings,
                              run via src/measurement_rule.py. The rule
                              has fired twice on FER (evaluation_metric
                              and neural_network_architecture) and is
                              promoted here from a human-review checklist
                              item to an enforcing flag so future domains
                              do not need a third firing.

    The function does not raise; it returns. Callers that want raise-on-
    error behavior should use load_profile(path, validate=True), which
    raises ValueError if any severity="error" issues are present and
    leaves flag handling to the caller.
    """
    # Lazy import to avoid a circular dependency: measurement_rule imports
    # EntityType from this module.
    from .measurement_rule import check_measurement_rule

    issues: list[ValidationIssue] = []
    if not profile.topic:
        issues.append(ValidationIssue(
            severity="error", entity_type="",
            code="missing-topic", message="topic is empty",
        ))
    if not profile.description:
        issues.append(ValidationIssue(
            severity="error", entity_type="",
            code="missing-description", message="description is empty",
        ))
    if not profile.entity_types:
        issues.append(ValidationIssue(
            severity="error", entity_type="",
            code="no-entity-types", message="no entity types defined",
        ))

    seen_types: set[str] = set()
    for et in profile.entity_types:
        if not et.name:
            issues.append(ValidationIssue(
                severity="error", entity_type="",
                code="empty-entity-name",
                message="an entity type has an empty name",
            ))
            continue
        key = et.name.lower()
        if key in seen_types:
            issues.append(ValidationIssue(
                severity="error", entity_type=et.name,
                code="duplicate-entity-name",
                message=f"duplicate entity type name: {et.name}",
            ))
        seen_types.add(key)
        if not et.description:
            issues.append(ValidationIssue(
                severity="error", entity_type=et.name,
                code="missing-entity-description",
                message=f"entity type '{et.name}' has no description",
            ))
        if not et.attributes:
            issues.append(ValidationIssue(
                severity="error", entity_type=et.name,
                code="no-attributes",
                message=f"entity type '{et.name}' has no attributes",
            ))

        seen_attrs: set[str] = set()
        for a in et.attributes:
            if not a.name:
                issues.append(ValidationIssue(
                    severity="error", entity_type=et.name,
                    code="empty-attribute-name",
                    message=f"entity type '{et.name}' has an attribute with no name",
                ))
                continue
            if a.name.lower() in seen_attrs:
                issues.append(ValidationIssue(
                    severity="error", entity_type=et.name,
                    code="duplicate-attribute",
                    message=(
                        f"entity type '{et.name}' has duplicate "
                        f"attribute: {a.name}"
                    ),
                ))
            seen_attrs.add(a.name.lower())
            if a.dtype not in VALID_DTYPES:
                issues.append(ValidationIssue(
                    severity="error", entity_type=et.name,
                    code="invalid-dtype",
                    message=(
                        f"entity type '{et.name}' attribute '{a.name}' "
                        f"has invalid dtype '{a.dtype}' (must be one of "
                        f"{', '.join(VALID_DTYPES)})"
                    ),
                ))

        # Measurement-bearing entity rule (flag-severity issues, not
        # errors). Only run on entities that passed the structural
        # checks above; skipping when entity is unnamed avoids spurious
        # rule-firings on partial inputs.
        if et.name and et.attributes:
            issues.extend(check_measurement_rule(et))

    return issues
