"""Unit tests for the domain profile data model. No API, no model loading."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.domain_profile import (
    Attribute,
    CanonItem,
    DomainProfile,
    EntityType,
    ValidationIssue,
    load_profile,
    save_profile,
    validate_profile,
)


def _sample_profile() -> DomainProfile:
    """A profile that is structurally valid AND satisfies the
    measurement-bearing entity rule. Used for both the clean-profile
    tests and as the baseline for synthetic mutation in other tests."""
    return DomainProfile(
        topic="Facial Expression Recognition",
        description="Recognizing emotion from facial images.",
        entity_types=(
            EntityType(
                name="dataset",
                description="A benchmark used to train or evaluate.",
                is_canonical=True,
                attributes=(
                    Attribute("name", "text", "the dataset name"),
                    Attribute("role", "text", "train or eval"),
                ),
            ),
            EntityType(
                name="metric",
                description="A reported performance number.",
                attributes=(
                    Attribute("metric_name", "text", "accuracy, f1, ..."),
                    Attribute("value", "number", "the reported value"),
                    Attribute("dataset", "text", "the dataset measured on"),
                ),
            ),
        ),
        canon=(CanonItem("FER2013", "benchmark", "a standard FER dataset"),),
    )


def test_to_dict_from_dict_round_trip():
    profile = _sample_profile()
    restored = DomainProfile.from_dict(profile.to_dict())
    assert restored == profile


def test_numeric_attributes():
    profile = _sample_profile()
    assert profile.numeric_attributes() == ("value",)


def test_numeric_attributes_dedupes():
    profile = DomainProfile(
        topic="t",
        description="d",
        entity_types=(
            EntityType("a", "d", attributes=(Attribute("score", "number", ""),)),
            EntityType("b", "d", attributes=(Attribute("score", "number", ""),)),
        ),
    )
    assert profile.numeric_attributes() == ("score",)


def test_entity_type_lookup_is_case_insensitive():
    profile = _sample_profile()
    assert profile.entity_type("DATASET") is not None
    assert profile.entity_type("Metric").name == "metric"
    assert profile.entity_type("missing") is None


def test_from_dict_tolerates_loose_input():
    # Missing attributes list, missing is_canonical, extra keys all tolerated.
    data = {
        "topic": "  X  ",
        "description": "d",
        "entity_types": [
            {"name": " thing ", "description": "d", "justification": "ignored"},
        ],
    }
    profile = DomainProfile.from_dict(data)
    assert profile.topic == "X"
    assert profile.entity_types[0].name == "thing"
    assert profile.entity_types[0].attributes == ()


def test_validate_clean_profile_has_no_issues():
    """The sample profile is structurally valid AND satisfies the
    measurement-bearing rule (the metric entity has `value` + `dataset`)."""
    assert validate_profile(_sample_profile()) == []


def test_validate_flags_empty_topic_and_no_types():
    bad = DomainProfile(topic="", description="", entity_types=())
    issues = validate_profile(bad)
    messages = [i.message for i in issues]
    codes = [i.code for i in issues]
    assert "missing-topic" in codes
    assert "missing-description" in codes
    assert "no-entity-types" in codes
    # Every structural issue has severity="error"
    assert all(i.severity == "error" for i in issues)


def test_validate_flags_duplicate_entity_type():
    bad = DomainProfile(
        topic="t",
        description="d",
        entity_types=(
            EntityType("dup", "d", attributes=(Attribute("x", "text", ""),)),
            EntityType("Dup", "d", attributes=(Attribute("x", "text", ""),)),
        ),
    )
    issues = validate_profile(bad)
    assert any(i.code == "duplicate-entity-name" for i in issues)


def test_validate_flags_bad_dtype_and_missing_attributes():
    bad = DomainProfile(
        topic="t",
        description="d",
        entity_types=(
            EntityType("a", "d", attributes=(Attribute("x", "int", ""),)),
            EntityType("b", "d", attributes=()),
        ),
    )
    issues = validate_profile(bad)
    assert any(i.code == "invalid-dtype" for i in issues)
    assert any(i.code == "no-attributes" for i in issues)


def test_save_and_load_round_trip():
    profile = _sample_profile()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "nested" / "domain_profile.json"
        save_profile(profile, path)
        assert path.exists()
        # File is valid, indented JSON.
        json.loads(path.read_text())
        assert load_profile(path) == profile


def test_load_profile_validate_true_passes_for_clean_profile():
    """validate=True succeeds when no error-severity issues are present.
    Flag-severity issues (the rule), if any, do not raise."""
    profile = _sample_profile()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "profile.json"
        save_profile(profile, path)
        loaded = load_profile(path, validate=True)
        assert loaded == profile


def test_load_profile_validate_true_raises_on_structural_error():
    """A profile with a structural error must raise ValueError when
    loaded with validate=True. Existing behavior under validate=False
    (silent return) is preserved."""
    bad = DomainProfile(topic="", description="", entity_types=())
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "profile.json"
        save_profile(bad, path)
        # validate=False: silent
        assert load_profile(path, validate=False) == bad
        # validate=True: raises
        try:
            load_profile(path, validate=True)
        except ValueError as e:
            assert "validation" in str(e).lower() or "topic" in str(e).lower()
        else:
            raise AssertionError("load_profile(validate=True) did not raise")


# --------------------------------------------------------------------------
# Measurement-rule integration tests (Piece 2, empirical verification)
# --------------------------------------------------------------------------


def _pre_augmentation_fer_profile() -> DomainProfile:
    """A synthetic reconstruction of the FER profile as it was BEFORE the
    P3 and early-P4 augmentations. evaluation_metric had only
    metric_name and metric_type; neural_network_architecture had only
    text attributes. The measurement-bearing rule should fire flag-strong
    on both. This is the canonical 'the rule catches its own historical
    firings' empirical-verification test."""
    return DomainProfile(
        topic="Facial Expression Recognition",
        description="FER from images and video.",
        entity_types=(
            EntityType(
                name="dataset",
                description="A standardized collection of facial images.",
                attributes=(
                    Attribute("name", "text", ""),
                    Attribute("scale", "text", ""),
                    Attribute("condition", "text", ""),
                ),
            ),
            EntityType(
                name="evaluation_metric",
                description="A scoring function used to compare models.",
                attributes=(
                    Attribute("metric_name", "text", "name of the metric"),
                    Attribute("metric_type", "text", "category of metric"),
                ),
            ),
            EntityType(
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
            ),
        ),
    )


def test_validate_profile_on_synthetic_pre_augmentation_fer_profile_flags_both_entities():
    """The pre-augmentation FER profile is the canonical test of the
    rule's diagnostic power: both evaluation_metric (no value) and
    neural_network_architecture (no numeric attribute) must produce
    flag-strong issues. If this ever passes silently, the rule has
    regressed."""
    profile = _pre_augmentation_fer_profile()
    issues = validate_profile(profile)

    # No error-severity issues; this is a structurally valid profile.
    errors = [i for i in issues if i.severity == "error"]
    assert errors == [], f"unexpected structural errors: {errors}"

    strong = [i for i in issues if i.severity == "flag-strong"]
    flagged_entities = {i.entity_type for i in strong}
    assert "evaluation_metric" in flagged_entities, (
        "rule failed to flag pre-augmentation evaluation_metric"
    )
    assert "neural_network_architecture" in flagged_entities, (
        "rule failed to flag pre-augmentation neural_network_architecture"
    )
    # Both should carry the missing-numeric-value code.
    assert all(
        i.code == "missing-numeric-value" for i in strong
        if i.entity_type in ("evaluation_metric",
                             "neural_network_architecture")
    )


def test_validate_profile_on_current_fer_profile_produces_no_flag_strong_issues():
    """Empirical verification on the live FER profile (post-augmentation).
    No flag-strong issues should fire. A flag-advisory on
    neural_network_architecture is expected and correct: the entity has
    params_millions and a name attribute but no explicit context
    attribute, which the strict Option 3 design tiers as advisory rather
    than silencing. The human reviewer may override the advisory if the
    architecture's name is sufficient context for the FER domain."""
    profile_path = (
        Path(__file__).resolve().parent.parent / "data" / "profiles" / "fer.json"
    )
    if not profile_path.exists():
        # Skip cleanly if running outside the repo layout.
        return
    profile = load_profile(profile_path)
    issues = validate_profile(profile)

    errors = [i for i in issues if i.severity == "error"]
    strong = [i for i in issues if i.severity == "flag-strong"]
    assert errors == [], f"unexpected errors in live FER profile: {errors}"
    assert strong == [], (
        f"unexpected flag-strong issues in live FER profile: {strong}"
    )

    # One advisory expected: NN architecture has value (params_millions)
    # and name but no explicit context attribute (no dataset/task).
    advisories = [i for i in issues if i.severity == "flag-advisory"]
    advisory_entities = {i.entity_type for i in advisories}
    assert "neural_network_architecture" in advisory_entities, (
        "expected advisory on neural_network_architecture, got: "
        f"{advisory_entities}"
    )


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"  {name} ✓")
    print("all domain_profile tests passed ✓")
