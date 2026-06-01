"""Tests for the gold-correction overlay loader.

The hard-fail behavior on missing or unreachable audit_doc fields is
the structural protection against silent gold rewrites; the first two
tests pin that behavior in. Everything else exercises the schema
validation and the apply-corrections transform.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.eval_corrections import (  # noqa: E402
    Correction,
    apply_corrections,
    format_active_corrections,
    load_corrections,
)


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------


def _write_corrections(tmpdir: Path, entries: list[dict]) -> Path:
    path = tmpdir / "eval_set_corrections.json"
    path.write_text(json.dumps(entries))
    return path


def _make_repo(tmpdir: Path, audit_docs: list[str]) -> Path:
    """Create a fake repo root with empty audit doc files at given paths."""
    for rel in audit_docs:
        full = tmpdir / rel
        full.parent.mkdir(parents=True, exist_ok=True)
        full.write_text("audit doc")
    return tmpdir


def _valid_entry(qid: str, audit_doc: str) -> dict:
    return {
        "question_id": qid,
        "corrected_gold": f"corrected gold for {qid}",
        "rationale": "the original was stale because ...",
        "audit_doc": audit_doc,
        "added_at": "2026-06-01",
    }


# --------------------------------------------------------------------------
# Missing-file behavior (eval runs unchanged)
# --------------------------------------------------------------------------


def test_load_corrections_missing_file_returns_empty_dict():
    with tempfile.TemporaryDirectory() as tmp:
        tmpdir = Path(tmp)
        result = load_corrections(tmpdir / "nope.json", repo_root=tmpdir)
        assert result == {}


def test_apply_corrections_no_overlay_passes_eval_set_through():
    eval_set = [
        {"id": "Q01", "gold_answer": "original A", "tier": "T1"},
        {"id": "Q02", "gold_answer": "original B", "tier": "T2"},
    ]
    out = apply_corrections(eval_set, {})
    assert out == eval_set
    # Ensure the input was not mutated even if the output happens to match.
    assert eval_set[0]["gold_answer"] == "original A"


# --------------------------------------------------------------------------
# Hard-fail on missing audit_doc (structural protection)
# --------------------------------------------------------------------------


def test_load_corrections_fails_when_audit_doc_field_missing():
    with tempfile.TemporaryDirectory() as tmp:
        tmpdir = Path(tmp)
        entry = _valid_entry("Q40", "docs/audits/tier8-audit-iter3.md")
        del entry["audit_doc"]
        path = _write_corrections(tmpdir, [entry])
        with pytest.raises(ValueError) as exc:
            load_corrections(path, repo_root=tmpdir)
        assert "audit_doc" in str(exc.value)


def test_load_corrections_fails_when_audit_doc_file_does_not_exist():
    with tempfile.TemporaryDirectory() as tmp:
        tmpdir = Path(tmp)
        # No audit doc on disk
        entry = _valid_entry("Q40", "docs/audits/nonexistent.md")
        path = _write_corrections(tmpdir, [entry])
        with pytest.raises(FileNotFoundError) as exc:
            load_corrections(path, repo_root=tmpdir)
        assert "nonexistent.md" in str(exc.value)


# --------------------------------------------------------------------------
# Required-field validation
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "missing_field",
    ["question_id", "corrected_gold", "rationale", "added_at"],
)
def test_load_corrections_fails_on_missing_required_field(missing_field):
    with tempfile.TemporaryDirectory() as tmp:
        tmpdir = Path(tmp)
        _make_repo(tmpdir, ["docs/audits/tier8-audit-iter3.md"])
        entry = _valid_entry("Q40", "docs/audits/tier8-audit-iter3.md")
        del entry[missing_field]
        path = _write_corrections(tmpdir, [entry])
        with pytest.raises(ValueError) as exc:
            load_corrections(path, repo_root=tmpdir)
        assert missing_field in str(exc.value)


def test_load_corrections_fails_on_malformed_json():
    with tempfile.TemporaryDirectory() as tmp:
        tmpdir = Path(tmp)
        path = tmpdir / "eval_set_corrections.json"
        path.write_text("not valid json at all")
        with pytest.raises(ValueError) as exc:
            load_corrections(path, repo_root=tmpdir)
        assert "not valid JSON" in str(exc.value)


def test_load_corrections_fails_on_top_level_object_instead_of_list():
    with tempfile.TemporaryDirectory() as tmp:
        tmpdir = Path(tmp)
        path = tmpdir / "eval_set_corrections.json"
        path.write_text('{"oops": "must be a list"}')
        with pytest.raises(ValueError) as exc:
            load_corrections(path, repo_root=tmpdir)
        assert "list" in str(exc.value)


def test_load_corrections_fails_on_duplicate_question_id():
    with tempfile.TemporaryDirectory() as tmp:
        tmpdir = Path(tmp)
        _make_repo(tmpdir, ["docs/audits/tier8-audit-iter3.md"])
        entries = [
            _valid_entry("Q40", "docs/audits/tier8-audit-iter3.md"),
            _valid_entry("Q40", "docs/audits/tier8-audit-iter3.md"),
        ]
        path = _write_corrections(tmpdir, entries)
        with pytest.raises(ValueError) as exc:
            load_corrections(path, repo_root=tmpdir)
        assert "duplicate" in str(exc.value).lower()


# --------------------------------------------------------------------------
# Happy path
# --------------------------------------------------------------------------


def test_load_corrections_returns_validated_dict_on_happy_path():
    with tempfile.TemporaryDirectory() as tmp:
        tmpdir = Path(tmp)
        _make_repo(tmpdir, ["docs/audits/tier8-audit-iter3.md"])
        entries = [
            _valid_entry("Q37", "docs/audits/tier8-audit-iter3.md"),
            _valid_entry("Q40", "docs/audits/tier8-audit-iter3.md"),
        ]
        path = _write_corrections(tmpdir, entries)
        result = load_corrections(path, repo_root=tmpdir)
        assert set(result.keys()) == {"Q37", "Q40"}
        assert isinstance(result["Q37"], Correction)
        assert result["Q37"].corrected_gold == "corrected gold for Q37"
        assert result["Q40"].audit_doc == "docs/audits/tier8-audit-iter3.md"


def test_apply_corrections_replaces_gold_for_matching_ids_only():
    eval_set = [
        {"id": "Q01", "gold_answer": "original A", "tier": "T1"},
        {"id": "Q37", "gold_answer": "stale gold for Q37", "tier": "T8"},
        {"id": "Q40", "gold_answer": "stale gold for Q40", "tier": "T8"},
    ]
    corrections = {
        "Q37": Correction(
            question_id="Q37",
            corrected_gold="new gold for Q37",
            rationale="reason",
            audit_doc="docs/audits/tier8-audit-iter3.md",
            added_at="2026-06-01",
        ),
        "Q40": Correction(
            question_id="Q40",
            corrected_gold="new gold for Q40",
            rationale="reason",
            audit_doc="docs/audits/tier8-audit-iter3.md",
            added_at="2026-06-01",
        ),
    }
    out = apply_corrections(eval_set, corrections)
    assert out[0]["gold_answer"] == "original A"  # untouched
    assert out[1]["gold_answer"] == "new gold for Q37"
    assert out[2]["gold_answer"] == "new gold for Q40"
    # Other fields preserved
    assert out[1]["tier"] == "T8"
    # Input not mutated
    assert eval_set[1]["gold_answer"] == "stale gold for Q37"


def test_apply_corrections_passes_through_unknown_question_ids():
    """A correction for a question id that isn't in the eval set is a no-op,
    not an error. (The eval set is the source of truth for which questions
    exist; the corrections only affect questions that are actually evaluated.)"""
    eval_set = [
        {"id": "Q01", "gold_answer": "original", "tier": "T1"},
    ]
    corrections = {
        "QZZ": Correction(
            question_id="QZZ",
            corrected_gold="new",
            rationale="r",
            audit_doc="x",
            added_at="2026-06-01",
        ),
    }
    out = apply_corrections(eval_set, corrections)
    assert out[0]["gold_answer"] == "original"


# --------------------------------------------------------------------------
# Summary formatter
# --------------------------------------------------------------------------


def test_format_active_corrections_empty():
    assert "no gold corrections active" in format_active_corrections({})


def test_format_active_corrections_lists_question_ids_and_audit_docs():
    c = {
        "Q37": Correction("Q37", "g", "r",
                          "docs/audits/tier8-audit-iter3.md", "2026-06-01"),
        "Q40": Correction("Q40", "g", "r",
                          "docs/audits/tier8-audit-iter3.md", "2026-06-01"),
    }
    s = format_active_corrections(c)
    assert "Q37" in s
    assert "Q40" in s
    assert "tier8-audit-iter3.md" in s
    assert "2" in s  # the count


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
