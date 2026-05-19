"""Unit tests for schema induction.

All tests here are offline: the merge algorithm is exercised with an injected
fake embedder, and induction orchestration uses a fake LLM client. The live
"induce on the FER corpus and compare to the known schema" check is run via
`python scripts/induce_schema.py --compare-fer`, not from this suite, so the
test run stays fast, free, and deterministic.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.domain_profile import Attribute, EntityType
from src.schema_induction import (
    InductionPaper,
    InductionRun,
    _cosine,
    _normalize,
    _parse_entity_types,
    _safe_json_parse,
    draw_samples,
    induce_once,
    induce_schema,
    merge_inductions,
)

# --------------------------------------------------------------------------
# Fakes
# --------------------------------------------------------------------------

_CONCEPTS = ["dataset", "metric", "architecture", "loss", "augment"]


def fake_embed(texts):
    """Map text to a concept indicator vector. Texts sharing a concept word
    embed identically (cosine 1.0); texts with no concept embed to zero."""
    return [[1.0 if c in t.lower() else 0.0 for c in _CONCEPTS] for t in texts]


class FakeClient:
    """Stand-in for LLMClient that replays canned responses in call order."""

    def __init__(self, responses: list[str]):
        self._responses = list(responses)
        self.calls = 0

    def call(self, model, system, user, max_tokens=1024, temperature=0.0):
        text = self._responses[self.calls % len(self._responses)]
        self.calls += 1
        return SimpleNamespace(text=text, cost_usd=0.001, cached=False, model=model)


def _et(name, desc="", attrs=(), canonical=False):
    return EntityType(
        name=name, description=desc, is_canonical=canonical, attributes=tuple(attrs)
    )


def _run(types, topic="FER", description="a field", parse_ok=True, cost=0.001):
    return InductionRun(
        sample_ids=("p1",),
        topic=topic,
        description=description,
        entity_types=tuple(types),
        raw={},
        cost_usd=cost,
        cached=False,
        parse_ok=parse_ok,
    )


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------


def test_normalize():
    assert _normalize("Aff-Net") == "affnet"
    assert _normalize("  Data_Set 2 ") == "dataset2"
    assert _normalize("") == ""


def test_cosine():
    assert _cosine([1, 0], [1, 0]) == 1.0
    assert _cosine([1, 0], [0, 1]) == 0.0
    assert _cosine([0, 0], [1, 1]) == 0.0  # zero vector never matches


def test_safe_json_parse():
    assert _safe_json_parse('{"a": 1}') == {"a": 1}
    assert _safe_json_parse('```json\n{"a": 1}\n```') == {"a": 1}
    assert _safe_json_parse('prose {"a": 1} more') == {"a": 1}
    assert _safe_json_parse("not json at all") is None
    assert _safe_json_parse("[1, 2, 3]") is None  # top-level list rejected


def test_parse_entity_types():
    raw = [{"name": "dataset", "description": "d",
            "attributes": [{"name": "x", "dtype": "text"}]}]
    types = _parse_entity_types(raw)
    assert len(types) == 1
    assert types[0].name == "dataset"
    assert _parse_entity_types("not a list") == ()


# --------------------------------------------------------------------------
# draw_samples
# --------------------------------------------------------------------------


def test_draw_samples_disjoint_when_corpus_large():
    ids = [f"p{i}" for i in range(36)]
    samples = draw_samples(ids, k=3, sample_size=12, seed=1)
    assert [len(s) for s in samples] == [12, 12, 12]
    flat = [pid for s in samples for pid in s]
    assert len(flat) == len(set(flat)) == 36  # fully disjoint


def test_draw_samples_overlap_when_corpus_small():
    ids = [f"p{i}" for i in range(20)]
    samples = draw_samples(ids, k=3, sample_size=12, seed=1)
    assert [len(s) for s in samples] == [12, 12, 12]
    for s in samples:
        assert set(s).issubset(set(ids))


def test_draw_samples_deterministic_with_seed():
    ids = [f"p{i}" for i in range(36)]
    assert draw_samples(ids, 3, 12, seed=7) == draw_samples(ids, 3, 12, seed=7)


def test_draw_samples_raises_when_corpus_too_small():
    try:
        draw_samples(["p0", "p1"], k=3, sample_size=12)
    except ValueError:
        return
    raise AssertionError("expected ValueError for an undersized corpus")


# --------------------------------------------------------------------------
# merge_inductions
# --------------------------------------------------------------------------


def test_merge_confirms_majority_types_and_lists_singletons():
    ds = _et("dataset", "a dataset")
    mt = _et("metric", "a metric")
    ar = _et("architecture", "an architecture")
    lo = _et("loss_function", "a loss")
    result = merge_inductions(
        [_run([ds, mt, ar]), _run([ds, mt, lo]), _run([ds, mt, ar])],
        fake_embed,
    )
    confirmed = {et.name for et in result.profile.entity_types}
    assert confirmed == {"dataset", "metric", "architecture"}
    assert {et.name for et in result.candidates} == {"loss_function"}
    assert result.flagged_large is False


def test_merge_matches_by_embedding_when_names_differ():
    # Three differently-named types that all describe a metric.
    r1 = _run([_et("metric", "a reported metric value")])
    r2 = _run([_et("evaluation_score", "a reported metric number")])
    r3 = _run([_et("perf_indicator", "a metric of performance")])
    result = merge_inductions([r1, r2, r3], fake_embed)
    assert len(result.profile.entity_types) == 1
    assert result.candidates == ()


def test_merge_counts_each_run_once():
    # Run 0 proposes two near-duplicates; they must not double-count run 0.
    r1 = _run([_et("metric_a", "a metric"), _et("metric_b", "a metric")])
    r2 = _run([_et("metric_c", "a metric")])
    r3 = _run([_et("metric_d", "a metric")])
    result = merge_inductions([r1, r2, r3], fake_embed)
    assert len(result.profile.entity_types) == 1  # confirmed across runs 0,1,2
    assert len(result.candidates) == 1  # run 0's leftover near-duplicate


def test_merge_detects_dtype_conflict():
    r1 = _run([_et("metric", "a metric", [Attribute("value", "number", "")])])
    r2 = _run([_et("metric", "a metric", [Attribute("value", "text", "")])])
    r3 = _run([_et("metric", "a metric", [Attribute("value", "number", "")])])
    result = merge_inductions([r1, r2, r3], fake_embed)
    assert any("value" in c for c in result.dtype_conflicts)
    merged = result.profile.entity_types[0]
    # Majority dtype (number, 2 of 3) wins.
    assert merged.attributes[0].dtype == "number"


def test_merge_excludes_parse_failed_runs():
    ds = _et("dataset", "a dataset")
    result = merge_inductions(
        [_run([ds]), _run([], parse_ok=False), _run([ds])],
        fake_embed,
    )
    assert {et.name for et in result.profile.entity_types} == {"dataset"}
    assert len(result.runs) == 3  # all runs retained for reporting


def test_merge_flags_large_ontology():
    types = [_et(f"type_{i:02d}", f"type {i}") for i in range(11)]
    result = merge_inductions(
        [_run(types), _run(types), _run(types)], fake_embed
    )
    assert len(result.profile.entity_types) == 11
    assert result.flagged_large is True


# --------------------------------------------------------------------------
# induce_once / induce_schema with a fake client
# --------------------------------------------------------------------------


def _canned(entity_names: list[str]) -> str:
    return json.dumps({
        "topic": "Facial Expression Recognition",
        "description": "Recognizing emotion from faces.",
        "entity_types": [
            {"name": n, "description": f"a {n}", "justification": "meets 1-4",
             "is_canonical": False,
             "attributes": [{"name": "name", "dtype": "text", "description": "d"}]}
            for n in entity_names
        ],
    })


def test_induce_once_parses_a_response():
    papers = [InductionPaper("p1", "T", "abstract", (), "")]
    client = FakeClient([_canned(["dataset", "metric"])])
    run = induce_once(client, papers, ["p1"])
    assert run.parse_ok is True
    assert {et.name for et in run.entity_types} == {"dataset", "metric"}
    assert run.topic == "Facial Expression Recognition"


def test_induce_once_handles_unparseable_response():
    papers = [InductionPaper("p1", "T", "abstract", (), "")]
    run = induce_once(FakeClient(["sorry, no JSON here"]), papers, ["p1"])
    assert run.parse_ok is False
    assert run.entity_types == ()


def test_induce_schema_end_to_end():
    papers = [
        InductionPaper(f"p{i:02d}", f"Title {i}", "abstract", (), "")
        for i in range(36)
    ]
    client = FakeClient([
        _canned(["dataset", "metric", "architecture"]),
        _canned(["dataset", "metric", "loss_function"]),
        _canned(["dataset", "metric", "architecture"]),
    ])
    result = induce_schema(client, papers, fake_embed, k=3, sample_size=12, seed=3)
    assert client.calls == 3
    assert {et.name for et in result.profile.entity_types} == {
        "dataset", "metric", "architecture"
    }
    assert {et.name for et in result.candidates} == {"loss_function"}
    assert result.total_cost_usd > 0


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"  {name} ✓")
    print("all schema_induction tests passed ✓")
