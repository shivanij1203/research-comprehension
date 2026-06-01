"""Unit tests for the measurement-bearing entity rule.

Positive cases derived from the two FER firings (evaluation_metric and
neural_network_architecture under their pre-augmentation schemas) and
the strict-context refinement (Tier 8 iteration 3 promotion of the rule).
Negative cases pin in the rule's restraint on genuinely qualitative
entity types.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.domain_profile import Attribute, EntityType  # noqa: E402
from src.measurement_rule import (  # noqa: E402
    DEFAULT_CONFIG,
    MeasurementRuleConfig,
    ValidationIssue,
    check_measurement_rule,
)


# --------------------------------------------------------------------------
# Positive cases derived from FER firings
# --------------------------------------------------------------------------


def test_flags_evaluation_metric_with_only_metric_name_and_metric_type():
    """Pre-P3 FER evaluation_metric: had metric_name (text) and
    metric_type (text) but no numeric value. The rule must fire
    flag-strong on this exact shape so a future induction surfaces
    it before extraction runs."""
    pre_aug_metric = EntityType(
        name="evaluation_metric",
        description="A scoring function used to compare models.",
        attributes=(
            Attribute("metric_name", "text", "The metric's identifier."),
            Attribute("metric_type", "text", "Category of metric."),
        ),
    )
    flags = check_measurement_rule(pre_aug_metric)
    assert len(flags) == 1
    assert flags[0].severity == "flag-strong"
    assert flags[0].code == "missing-numeric-value"
    assert flags[0].entity_type == "evaluation_metric"


def test_flags_neural_network_architecture_without_any_numeric_attribute():
    """Pre-P4 FER neural_network_architecture: had all-text attributes,
    no params_millions. Must fire flag-strong. The trigger fires via
    'architecture' in the entity name (entity-kind vocab)."""
    pre_aug_arch = EntityType(
        name="neural_network_architecture",
        description="A specific deep learning model design.",
        attributes=(
            Attribute("architecture_type", "text", ""),
            Attribute("key_components", "text", ""),
            Attribute("depth_or_variant", "text", ""),
            Attribute("name", "text", ""),
            Attribute("key_innovation", "text", ""),
            Attribute("input_modality", "text", ""),
        ),
    )
    flags = check_measurement_rule(pre_aug_arch)
    assert len(flags) == 1
    assert flags[0].severity == "flag-strong"
    assert flags[0].code == "missing-numeric-value"


# --------------------------------------------------------------------------
# Tiered severity: advisory when value present but no explicit context
# --------------------------------------------------------------------------


def test_advisory_flag_when_value_present_but_context_only_implicit_by_name():
    """Strict Option 3: a `name` attribute is implicit context, not
    explicit, so the entity gets flag-advisory rather than passing
    silently. The augmented FER neural_network_architecture is the
    canonical example: params_millions + name, no dataset."""
    arch_with_value_and_name = EntityType(
        name="neural_network_architecture",
        description="A specific deep learning model design.",
        attributes=(
            Attribute("name", "text", ""),
            Attribute("architecture_type", "text", ""),
            Attribute("params_millions", "number", "parameter count in millions"),
        ),
    )
    flags = check_measurement_rule(arch_with_value_and_name)
    assert len(flags) == 1
    assert flags[0].severity == "flag-advisory"
    assert flags[0].code == "implicit-context-only"
    assert "name" in flags[0].message.lower()


def test_advisory_flag_when_value_present_but_no_context_no_name():
    """Stronger missing-context case: not even a name attribute to
    soften the advisory. The code reflects the more severe gap."""
    bare_metric = EntityType(
        name="evaluation_metric",
        description="A scoring measurement.",
        attributes=(
            Attribute("value", "number", "the numeric value"),
            Attribute("metric_type", "text", "category"),
        ),
    )
    flags = check_measurement_rule(bare_metric)
    assert len(flags) == 1
    assert flags[0].severity == "flag-advisory"
    assert flags[0].code == "missing-context"


# --------------------------------------------------------------------------
# Satisfaction: non-obvious value attribute names
# --------------------------------------------------------------------------


def test_satisfies_rule_when_value_attribute_named_score_pct():
    """Attribute name ends with _pct, matches value_attribute_suffixes."""
    et = EntityType(
        name="performance_metric",
        description="A scoring measurement.",
        attributes=(
            Attribute("score_pct", "number", ""),
            Attribute("dataset", "text", ""),
        ),
    )
    assert check_measurement_rule(et) == []


def test_satisfies_rule_when_architecture_has_params_millions_and_dataset():
    """The post-augmentation NN architecture WITH a dataset attribute
    added (hypothetical fully-resolved schema). Must produce no flag."""
    et = EntityType(
        name="neural_network_architecture",
        description="A specific deep learning model design.",
        attributes=(
            Attribute("name", "text", ""),
            Attribute("params_millions", "number", "parameter count in millions"),
            Attribute("dataset", "text", "the dataset the model was trained on"),
        ),
    )
    assert check_measurement_rule(et) == []


def test_satisfies_rule_when_numeric_attribute_description_mentions_value():
    """Attribute name is idiosyncratic but description carries the
    value semantics. The third path to satisfying the value check."""
    et = EntityType(
        name="evaluation_metric",
        description="A scoring measurement.",
        attributes=(
            Attribute("quantity", "number", "the measured value of the metric"),
            Attribute("dataset", "text", "the dataset"),
        ),
    )
    assert check_measurement_rule(et) == []


# --------------------------------------------------------------------------
# Negative cases: entity types that must NOT trigger
# --------------------------------------------------------------------------


def test_does_not_flag_methodology_choice():
    """methodology_choice entity name has no measurement vocab in name
    or description. Trigger must not fire. Categorical metadata is
    correctly exempt."""
    et = EntityType(
        name="methodology_choice",
        description="A design choice such as data augmentation or face alignment.",
        attributes=(
            Attribute("choice_name", "text", ""),
            Attribute("choice_value", "text", ""),
        ),
    )
    assert check_measurement_rule(et) == []


def test_does_not_flag_dataset_split_protocol():
    """Descriptive entity about how data is split. No measurement vocab
    in name or description (the description avoids 'evaluation' which
    would be a measurement_noun match)."""
    et = EntityType(
        name="dataset_split_protocol",
        description="How a corpus is partitioned for training and held-out testing.",
        attributes=(
            Attribute("train_ratio", "text", ""),
            Attribute("test_ratio", "text", ""),
        ),
    )
    assert check_measurement_rule(et) == []


def test_does_not_flag_qualitative_action_unit():
    """FER action_unit: name does not match measurement vocab or
    entity-kind vocab. Important regression test: the live FER profile
    must not flag this."""
    et = EntityType(
        name="action_unit",
        description="A facial action coding system unit.",
        attributes=(
            Attribute("au_code", "text", ""),
            Attribute("au_number", "number", "AU integer identifier"),
            Attribute("description", "text", ""),
        ),
    )
    assert check_measurement_rule(et) == []


# --------------------------------------------------------------------------
# Config override
# --------------------------------------------------------------------------


def test_custom_config_can_add_domain_specific_vocabulary():
    """A future EEG audit that finds the rule needs an additional
    measurement noun (e.g., 'latency') passes a custom config rather
    than editing the module-level default."""
    et = EntityType(
        name="latency_observation",
        description="The latency of a response.",
        attributes=(
            Attribute("latency_ms", "number", "milliseconds elapsed"),
        ),
    )
    # With default config: 'latency' is not in measurement_nouns,
    # 'observation' is not in either vocab set, so no trigger fires.
    assert check_measurement_rule(et, DEFAULT_CONFIG) == []

    # With custom config including 'latency', the trigger fires.
    # The latency_ms attribute is NOT recognized as a value attribute
    # under default suffixes (_ms is not in the list), so the entity
    # registers as having no value attribute and flag-strong fires.
    # A second custom-config layer (adding _ms as a value suffix) would
    # change the outcome to flag-advisory; that is the next-domain
    # extension pattern documented in the rule's docstring.
    custom = MeasurementRuleConfig(
        measurement_nouns=DEFAULT_CONFIG.measurement_nouns + ("latency",),
    )
    flags = check_measurement_rule(et, custom)
    assert len(flags) == 1
    assert flags[0].severity == "flag-strong"
    assert flags[0].code == "missing-numeric-value"

    # And once a future audit adds _ms as a value-attribute suffix,
    # the entity satisfies the value check; the remaining gap
    # (missing context, missing name attribute) drops to flag-advisory.
    custom_with_ms = MeasurementRuleConfig(
        measurement_nouns=DEFAULT_CONFIG.measurement_nouns + ("latency",),
        value_attribute_suffixes=DEFAULT_CONFIG.value_attribute_suffixes + ("_ms",),
    )
    flags = check_measurement_rule(et, custom_with_ms)
    assert len(flags) == 1
    assert flags[0].severity == "flag-advisory"
    assert flags[0].code == "missing-context"


# --------------------------------------------------------------------------
# ValidationIssue surface
# --------------------------------------------------------------------------


def test_validation_issue_str_form_includes_severity_and_scope():
    issue = ValidationIssue(
        severity="flag-strong",
        entity_type="evaluation_metric",
        code="missing-numeric-value",
        message="needs a value attribute",
    )
    s = str(issue)
    assert "flag-strong" in s
    assert "evaluation_metric" in s
    assert "needs a value attribute" in s


def test_validation_issue_str_form_uses_profile_when_entity_type_empty():
    """Whole-profile issues (no entity_type) render as 'profile: ...'
    rather than ': ...'."""
    issue = ValidationIssue(
        severity="error",
        entity_type="",
        code="empty-profile",
        message="no entity types defined",
    )
    s = str(issue)
    assert "profile" in s


if __name__ == "__main__":
    import pytest
    raise SystemExit(pytest.main([__file__, "-v"]))
