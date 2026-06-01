"""Tests for the profile-driven extractor.

These pin the extractor's contract before it touches the live pipeline:
  - prompt rendering from a DomainProfile
  - which attribute serves as the canonical name per entity type
  - mapping parsed JSON items into Fact records
  - self-consistency merge keyed on (entity_type, normalized_name)
  - DB inserts always write the `source` column
"""

from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.domain_profile import (  # noqa: E402
    Attribute,
    DomainProfile,
    EntityType,
)
from src.profile_extractor import (  # noqa: E402
    Fact,
    PROFILE_EXTRACTOR_SOURCE,
    _canonical_name_part,
    _fact_key,
    _items_to_facts,
    _merge_facts,
    _name_attribute_for,
    build_system_prompts,
    insert_facts,
)
from src.schema import init_db  # noqa: E402


# --------------------------------------------------------------------------
# Fixtures
# --------------------------------------------------------------------------


def _dataset_type() -> EntityType:
    return EntityType(
        name="dataset",
        description="A standardized collection of facial images.",
        is_canonical=True,
        attributes=(
            Attribute("name", "text", "The standard name."),
            Attribute("role", "text", "train/eval/pretraining."),
            Attribute("scale", "text", "small/medium/large."),
        ),
    )


def _metric_type() -> EntityType:
    """No 'name' attribute. Uses metric_name as the canonical identifier."""
    return EntityType(
        name="evaluation_metric",
        description="A scoring function used to compare models.",
        is_canonical=False,
        attributes=(
            Attribute("metric_name", "text", "The metric's identifier."),
            Attribute("metric_type", "text", "Classification or regression."),
        ),
    )


def _action_unit_type() -> EntityType:
    """No 'name' attribute. Uses au_code as the identifier."""
    return EntityType(
        name="action_unit",
        description="A facial action coding system unit.",
        attributes=(
            Attribute("au_code", "text", "AU code like AU01."),
            Attribute("au_number", "number", "AU integer."),
        ),
    )


def _fer_profile() -> DomainProfile:
    return DomainProfile(
        topic="Facial Expression Recognition",
        description="Recognize facial expressions from images and video.",
        entity_types=(_dataset_type(), _metric_type(), _action_unit_type()),
    )


# --------------------------------------------------------------------------
# _name_attribute_for
# --------------------------------------------------------------------------


def test_name_attribute_prefers_explicit_name_when_declared():
    assert _name_attribute_for(_dataset_type()) == "name"


def test_name_attribute_falls_back_to_first_attribute():
    """When no `name` attribute is declared, the first attribute is used
    as the canonical identifier (metric_name for evaluation_metric)."""
    assert _name_attribute_for(_metric_type()) == "metric_name"
    assert _name_attribute_for(_action_unit_type()) == "au_code"


def test_name_attribute_empty_entity_type_falls_back_to_name():
    et = EntityType(name="empty", description="x", attributes=())
    assert _name_attribute_for(et) == "name"


# --------------------------------------------------------------------------
# build_system_prompts
# --------------------------------------------------------------------------


def test_system_prompts_include_topic_and_description():
    p = _fer_profile()
    a, b = build_system_prompts(p)
    assert "Facial Expression Recognition" in a
    assert "Facial Expression Recognition" in b
    assert "Recognize facial expressions" in a


def test_system_prompts_list_every_entity_type():
    p = _fer_profile()
    a, b = build_system_prompts(p)
    for et in p.entity_types:
        assert et.name in a, f"entity type {et.name} missing from prompt A"
        assert et.name in b, f"entity type {et.name} missing from prompt B"


def test_system_prompts_list_every_attribute_name():
    p = _fer_profile()
    a, b = build_system_prompts(p)
    for et in p.entity_types:
        for attr in et.attributes:
            assert attr.name in a, (
                f"attribute {et.name}.{attr.name} missing from prompt A"
            )
            assert attr.name in b


def test_system_prompts_differ_between_a_and_b():
    """Two distinct framings, not the same string twice."""
    a, b = build_system_prompts(_fer_profile())
    assert a != b


# --------------------------------------------------------------------------
# _items_to_facts
# --------------------------------------------------------------------------


def test_items_to_facts_extracts_name_and_attributes():
    items = [
        {"name": "FER2013", "role": "eval", "scale": "medium",
         "evidence": "We evaluate on FER2013."},
    ]
    facts = _items_to_facts(_dataset_type(), items)
    assert len(facts) == 1
    assert facts[0].entity_type == "dataset"
    assert facts[0].name == "FER2013"
    assert facts[0].attributes == {"role": "eval", "scale": "medium"}
    assert facts[0].evidence == "We evaluate on FER2013."


def test_items_to_facts_maps_first_attribute_as_name_when_no_name_field():
    items = [
        {"metric_name": "accuracy", "metric_type": "classification",
         "evidence": "Accuracy is reported."},
    ]
    facts = _items_to_facts(_metric_type(), items)
    assert facts[0].name == "accuracy"
    assert facts[0].attributes == {"metric_type": "classification"}


def test_items_to_facts_drops_undeclared_attributes():
    """If the LLM emits an attribute the profile doesn't declare, drop it.
    The profile is the contract."""
    items = [
        {"name": "AffectNet", "role": "train", "unknown_field": "garbage",
         "evidence": "ev"},
    ]
    facts = _items_to_facts(_dataset_type(), items)
    assert "unknown_field" not in facts[0].attributes
    assert facts[0].attributes == {"role": "train"}


def test_items_to_facts_drops_none_attribute_values():
    items = [
        {"name": "FER2013", "role": "eval", "scale": None, "evidence": "ev"},
    ]
    facts = _items_to_facts(_dataset_type(), items)
    assert facts[0].attributes == {"role": "eval"}
    assert "scale" not in facts[0].attributes


def test_items_to_facts_skips_non_dict_items():
    items = [{"name": "FER2013", "evidence": "ev"}, "garbage", 42, None]
    facts = _items_to_facts(_dataset_type(), items)
    assert len(facts) == 1


def test_items_to_facts_returns_empty_for_empty_input():
    assert _items_to_facts(_dataset_type(), []) == []


# --------------------------------------------------------------------------
# _merge_facts (self-consistency)
# --------------------------------------------------------------------------


def test_merge_facts_agreement_assigns_confidence_one():
    a = [Fact("dataset", "FER2013", {"role": "eval"}, "ev-a", 0.0)]
    b = [Fact("dataset", "fer2013", {"role": "eval"}, "ev-b longer", 0.0)]
    out = _merge_facts(a, b)
    assert len(out) == 1
    assert out[0].confidence == 1.0
    # Longer evidence wins
    assert out[0].evidence == "ev-b longer"


def test_merge_facts_disagreement_gives_confidence_half():
    a = [Fact("dataset", "FER2013", {"role": "eval"}, "ev", 0.0)]
    b = [Fact("dataset", "AffectNet", {"role": "train"}, "ev", 0.0)]
    out = _merge_facts(a, b)
    confidences = sorted(f.confidence for f in out)
    assert confidences == [0.5, 0.5]


def test_merge_facts_keys_on_entity_type_and_name():
    """A 'dataset' named 'FER2013' is not the same as a 'metric' named
    'FER2013'. The merge key must include the entity_type."""
    a = [Fact("dataset", "FER2013", {}, "ev", 0.0)]
    b = [Fact("evaluation_metric", "FER2013", {}, "ev", 0.0)]
    out = _merge_facts(a, b)
    assert len(out) == 2
    assert all(f.confidence == 0.5 for f in out)


def test_merge_facts_handles_empty_lists():
    assert _merge_facts([], []) == []


# --------------------------------------------------------------------------
# Acronym/expansion dedup in the merge key (T8 eval regression fix)
# --------------------------------------------------------------------------


def test_canonical_name_strips_parenthetical_expansion():
    """Pin the rule: 'X (Y)' canonicalizes to 'X'."""
    assert _canonical_name_part("ViT (Vision Transformer)") == "ViT"
    assert _canonical_name_part("VTFF (Visual Transformers with Feature Fusion)") == "VTFF"
    assert _canonical_name_part("NCUFE (Nanchang University)") == "NCUFE"


def test_canonical_name_preserves_names_with_no_parens():
    """Names that have no parens pass through unchanged."""
    assert _canonical_name_part("ResNet-50") == "ResNet-50"
    assert _canonical_name_part("ViT") == "ViT"


def test_canonical_name_falls_back_when_prefix_is_empty():
    """Edge case: a name that starts with '(' (no useful prefix) falls
    back to the full name so the key is never empty."""
    assert _canonical_name_part("(only parens)") == "(only parens)"
    assert _canonical_name_part("()") == "()"


def test_fact_key_collapses_acronym_and_expansion():
    """The motivating case: 'ViT' and 'ViT (Vision Transformer)' must
    produce the same merge key so the duplicate doesn't survive into
    the fact store. The T8 eval regression that surfaced this lived in
    a paper that emitted both forms; one fix in _fact_key closes it."""
    f_short = Fact("neural_network_architecture", "ViT",
                   {"params_millions": 85.8}, "ev", 0.0)
    f_long = Fact("neural_network_architecture", "ViT (Vision Transformer)",
                  {"params_millions": 85.8}, "ev", 0.0)
    assert _fact_key(f_short) == _fact_key(f_long)


def test_merge_collapses_within_paper_acronym_and_expansion():
    """End-to-end: a paper emitting ViT under both names in run A and
    only under the short form in run B merges to ONE fact, not two."""
    a = [
        Fact("neural_network_architecture", "ViT (Vision Transformer)",
             {"params_millions": 85.8}, "ev-long", 0.0),
    ]
    b = [
        Fact("neural_network_architecture", "ViT",
             {"params_millions": 85.8}, "ev-short", 0.0),
    ]
    out = _merge_facts(a, b)
    assert len(out) == 1
    assert out[0].confidence == 1.0  # acronym+expansion merged on agreement


def test_merge_keeps_distinct_entities_apart():
    """Sanity: the canonicalization must not collapse genuinely
    distinct entities. 'ViT' and 'ResNet' must still produce different
    keys even though neither has a parenthetical expansion."""
    f_vit = Fact("neural_network_architecture", "ViT", {}, "", 0.0)
    f_resnet = Fact("neural_network_architecture", "ResNet-50", {}, "", 0.0)
    assert _fact_key(f_vit) != _fact_key(f_resnet)


# --------------------------------------------------------------------------
# insert_facts: source must be written, never silent
# --------------------------------------------------------------------------


def test_insert_facts_writes_source_column_to_db():
    conn = init_db(":memory:")
    conn.execute(
        "INSERT INTO papers (id, title, year) VALUES ('p1', 'P1', 2020)"
    )

    facts = [
        Fact("dataset", "FER2013", {"role": "eval"}, "ev", 1.0),
        Fact("evaluation_metric", "accuracy", {"metric_type": "classification"},
             "ev", 0.5),
    ]
    n = insert_facts(conn, paper_id="p1", facts=facts)
    assert n == 2

    rows = conn.execute(
        "SELECT entity_type, name, source, attributes FROM facts "
        "ORDER BY entity_type"
    ).fetchall()
    assert len(rows) == 2
    for row in rows:
        assert row[2] == PROFILE_EXTRACTOR_SOURCE
        # attributes survives JSON round-trip
        assert isinstance(json.loads(row[3]), dict)


def test_insert_facts_serializes_attributes_as_compact_sorted_json():
    """The migration script writes compact sorted JSON. The profile
    extractor must too, so attribute-level diffs at the parity gate
    can compare strings cheaply when needed."""
    conn = init_db(":memory:")
    conn.execute("INSERT INTO papers (id) VALUES ('p1')")

    facts = [
        Fact("dataset", "FER2013", {"scale": "medium", "role": "eval"}, "ev", 1.0),
    ]
    insert_facts(conn, paper_id="p1", facts=facts)
    row = conn.execute("SELECT attributes FROM facts").fetchone()
    # Keys must be sorted, no extra whitespace
    assert row[0] == '{"role":"eval","scale":"medium"}'


def test_insert_facts_empty_list_is_safe():
    conn = init_db(":memory:")
    n = insert_facts(conn, paper_id="p1", facts=[])
    assert n == 0


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"  {name} ok")
    print("all profile_extractor tests passed")
