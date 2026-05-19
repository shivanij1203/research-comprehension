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
    load_profile,
    save_profile,
    validate_profile,
)


def _sample_profile() -> DomainProfile:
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
    assert validate_profile(_sample_profile()) == []


def test_validate_flags_empty_topic_and_no_types():
    bad = DomainProfile(topic="", description="", entity_types=())
    issues = validate_profile(bad)
    assert any("topic" in i for i in issues)
    assert any("description" in i for i in issues)
    assert any("entity types" in i for i in issues)


def test_validate_flags_duplicate_entity_type():
    bad = DomainProfile(
        topic="t",
        description="d",
        entity_types=(
            EntityType("dup", "d", attributes=(Attribute("x", "text", ""),)),
            EntityType("Dup", "d", attributes=(Attribute("x", "text", ""),)),
        ),
    )
    assert any("duplicate entity type" in i for i in validate_profile(bad))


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
    assert any("invalid" in i and "dtype" in i for i in issues)
    assert any("no attributes" in i for i in issues)


def test_save_and_load_round_trip():
    profile = _sample_profile()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "nested" / "domain_profile.json"
        save_profile(profile, path)
        assert path.exists()
        # File is valid, indented JSON.
        json.loads(path.read_text())
        assert load_profile(path) == profile


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"  {name} ✓")
    print("all domain_profile tests passed ✓")
