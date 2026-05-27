"""Tests for the schema-agnostic extraction helpers.

The merge tests pin down the asymmetric dedup behavior carried over from
the original FER extractor: items_a passes through unfiltered, items_b is
deduplicated to last-occurrence. Both extractor modules rely on this.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.extraction_common import (  # noqa: E402
    merge_with_self_consistency,
    normalize_name,
    normalize_value,
    safe_json_parse,
    strip_code_fences,
    try_float,
)


def _name_key(item):
    return normalize_name(item.get("name", ""))


# -- normalize_name -----------------------------------------------------------


def test_normalize_name_lowercases_and_strips_punctuation():
    assert normalize_name("AffectNet") == "affectnet"
    assert normalize_name("Affect-Net") == "affectnet"
    assert normalize_name("ResNet-50") == "resnet50"
    assert normalize_name("CK+") == "ck"


def test_normalize_name_empty_and_none():
    assert normalize_name("") == ""
    assert normalize_name(None) == ""


# -- normalize_value ----------------------------------------------------------


def test_normalize_value_collapses_yes_no_synonyms():
    assert normalize_value("yes") == "yes"
    assert normalize_value("Y") == "yes"
    assert normalize_value("TRUE") == "yes"
    assert normalize_value(1) == "yes"
    assert normalize_value("no") == "no"
    assert normalize_value("False") == "no"
    assert normalize_value(0) == "no"
    assert normalize_value("cross_entropy") == "cross_entropy"
    assert normalize_value(None) == ""


# -- try_float ----------------------------------------------------------------


def test_try_float_handles_numbers_strings_and_percent():
    assert try_float(0.72) == 0.72
    assert try_float("0.72") == 0.72
    assert try_float("72%") == 72.0
    assert try_float(None) is None
    assert try_float("not a number") is None
    # Existing behavior: parenthetical or hyphenated suffixes break the
    # naive strip (the remaining "-" makes the float parse fail). Pinned
    # here so future helpers don't regress without noticing.
    assert try_float("0.72 (top-1)") is None


# -- safe_json_parse ----------------------------------------------------------


def test_safe_json_parse_strips_code_fences():
    text = "```json\n{\"a\": 1}\n```"
    assert safe_json_parse(text) == {"a": 1}


def test_safe_json_parse_falls_back_to_regex_when_text_has_preamble():
    text = "Here is the JSON:\n{\"a\": 1, \"b\": [2, 3]}\nthanks!"
    parsed = safe_json_parse(text)
    assert parsed == {"a": 1, "b": [2, 3]}


def test_safe_json_parse_returns_none_on_unrecoverable_garbage():
    assert safe_json_parse("not json at all") is None


def test_strip_code_fences_no_op_when_absent():
    assert strip_code_fences('{"a": 1}') == '{"a": 1}'


# -- merge_with_self_consistency: confidence assignment ----------------------


def test_merge_agreed_items_get_confidence_one():
    a = [{"name": "AffectNet", "evidence": "ev-a"}]
    b = [{"name": "affectnet", "evidence": "ev-b"}]
    out = merge_with_self_consistency(a, b, key_fn=_name_key)
    assert len(out) == 1
    assert out[0]["confidence"] == 1.0


def test_merge_unmatched_items_get_confidence_half():
    a = [{"name": "FER2013"}]
    b = [{"name": "AffectNet"}]
    out = merge_with_self_consistency(a, b, key_fn=_name_key)
    confidences = sorted(item["confidence"] for item in out)
    assert confidences == [0.5, 0.5]


def test_merge_picks_longer_evidence_on_agreement():
    a = [{"name": "FER2013", "evidence": "short"}]
    b = [{"name": "fer2013", "evidence": "much longer evidence string"}]
    out = merge_with_self_consistency(a, b, key_fn=_name_key)
    assert out[0]["evidence"] == "much longer evidence string"


# -- merge_with_self_consistency: dedup asymmetry ----------------------------
# The original FER extractor passes items_a through unfiltered and dedupes
# items_b to last-occurrence. These tests pin that behavior in.


def test_merge_keeps_duplicate_items_from_run_a():
    """All items in items_a appear in the output, including duplicate-key
    pairs. The "seen" set is used only to filter items_b."""
    a = [
        {"name": "FER2013", "role": "train"},
        {"name": "fer2013", "role": "eval"},
    ]
    b: list[dict] = []
    out = merge_with_self_consistency(a, b, key_fn=_name_key)
    assert len(out) == 2
    assert {item["role"] for item in out} == {"train", "eval"}


def test_merge_dedupes_run_b_to_last_occurrence():
    """When run B has two items with the same key, the LAST one wins
    when merging. This matches the original FER dict-comprehension
    behavior."""
    a: list[dict] = []
    b = [
        {"name": "FER2013", "evidence": "first"},
        {"name": "fer2013", "evidence": "second"},
    ]
    out = merge_with_self_consistency(a, b, key_fn=_name_key)
    # Both came from b alone, so confidence is 0.5. After last-wins dedup,
    # only one row survives (the second).
    assert len(out) == 1
    assert out[0]["confidence"] == 0.5
    assert out[0]["evidence"] == "second"


def test_merge_b_only_keys_appear_with_confidence_half():
    a = [{"name": "FER2013"}]
    b = [{"name": "FER2013"}, {"name": "AffectNet", "evidence": "ev"}]
    out = merge_with_self_consistency(a, b, key_fn=_name_key)
    # FER2013: in both, confidence 1.0. AffectNet: only in b, confidence 0.5.
    by_name = {normalize_name(item["name"]): item for item in out}
    assert by_name["fer2013"]["confidence"] == 1.0
    assert by_name["affectnet"]["confidence"] == 0.5


def test_merge_drops_non_dict_items():
    a = [{"name": "FER2013"}, "not a dict", 42, None]
    b = [{"name": "fer2013"}, ["also bad"]]
    out = merge_with_self_consistency(a, b, key_fn=_name_key)
    assert len(out) == 1
    assert out[0]["confidence"] == 1.0


def test_merge_empty_inputs_produce_empty_output():
    assert merge_with_self_consistency([], [], key_fn=_name_key) == []


def test_merge_custom_evidence_key():
    """Callers can name the evidence field whatever they want."""
    a = [{"name": "FER2013", "quote": "tiny"}]
    b = [{"name": "FER2013", "quote": "much longer quote here"}]
    out = merge_with_self_consistency(
        a, b, key_fn=_name_key, evidence_key="quote"
    )
    assert out[0]["quote"] == "much longer quote here"


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"  {name} ok")
    print("all extraction_common tests passed")
