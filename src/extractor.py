"""Per-paper structured fact extraction (FER-specific).

Self-consistency strategy:
  - Run two extraction prompts per paper with different framings
  - Keep facts that BOTH runs agree on at confidence 1.0
  - Flag disagreements at confidence 0.5

Output: list of typed records ready to insert into the four FER-era tables
(datasets, metrics, architectures, methodology).

The schema-agnostic helpers (JSON parsing, name normalization, paper-text
rendering, the generic self-consistency merge) live in extraction_common.
This module keeps only the FER-specific parts: the two hardcoded system
prompts and the per-field identity keys used by the merge.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .extraction_common import (
    build_user_prompt,
    merge_with_self_consistency,
    normalize_name,
    normalize_value,
    safe_json_parse,
    try_float,
)
from .llm_client import LLMClient
from .pdf_parser import ParsedPaper

EXTRACTION_MODEL = "claude-haiku-4-5"


# Two different prompt framings — agreement between them = high confidence.
SYSTEM_PROMPT_A = """You are a research paper analyst extracting structured facts from a Facial Expression Recognition (FER) paper.

Extract the following as a single JSON object. If a field is not stated in the paper, use null or an empty list.

Schema:
{
  "datasets": [{"name": "string", "role": "train|eval|pretraining|fine-tune|external", "evidence": "verbatim quote or paraphrase"}],
  "metrics": [{"dataset": "string", "metric_name": "accuracy|f1|precision|recall|mAP|...", "value": number, "conditions": "string or null", "evidence": "string"}],
  "architectures": [{"family": "CNN|ViT|RNN|Transformer|GAN|hybrid|handcrafted", "backbone": "string or null", "params_millions": number_or_null, "evidence": "string"}],
  "methodology": [{"choice_name": "snake_case_label", "choice_value": "string", "evidence": "string"}]
}

For methodology, capture ANY notable methodological choice you observe — be liberal. Examples: "data_augmentation": "yes/no", "in_the_wild": "yes/no", "face_alignment": "yes/no", "cross_database_eval": "yes/no", "occlusion_handling": "yes/no", "loss_function": "cross_entropy/triplet/...", "evaluation_protocol": "10-fold CV/leave-one-subject-out/...", etc.

Output ONLY the JSON object, no preamble, no markdown fences."""


SYSTEM_PROMPT_B = """You read a Facial Expression Recognition paper. Extract facts.

Return a JSON object. Be exhaustive but only include facts the paper actually states.

Required keys:
- datasets: list of objects with name, role (train/eval/pretraining/finetune/external), evidence (short quote)
- metrics: list of objects with dataset, metric_name, value (number), conditions (string), evidence
- architectures: list of objects with family, backbone, params_millions (number), evidence
- methodology: list of (choice_name, choice_value, evidence) tuples — capture every notable design decision

Use lowercase snake_case for choice_name keys. Be liberal — include preprocessing decisions, evaluation protocols, regularization choices, anything distinctive.

Return only valid JSON. No explanation. No markdown."""


_FIELD_NAMES = ("datasets", "metrics", "architectures", "methodology")


def _make_key(field_type: str, item: dict[str, Any]) -> str:
    """Canonical FER identity key for matching items between two runs.

    Uses loose normalization so 'AffectNet' matches 'affectnet' or 'Affect-Net',
    and accuracy=0.72 matches 0.7203 (rounded to 1 decimal). FER-specific
    knowledge: which fields name an entity in each of the 4 hardcoded types.
    """
    if field_type == "datasets":
        return f"ds:{normalize_name(item.get('name') or '')}"
    if field_type == "metrics":
        ds = normalize_name(item.get("dataset") or "")
        mn = normalize_name(item.get("metric_name") or "")
        v = try_float(item.get("value"))
        v_str = f"{round(v, 1)}" if v is not None else "na"
        return f"m:{ds}:{mn}:{v_str}"
    if field_type == "architectures":
        return (
            f"a:{normalize_name(item.get('family') or '')}:"
            f"{normalize_name(item.get('backbone') or '')}"
        )
    if field_type == "methodology":
        return (
            f"x:{normalize_name(item.get('choice_name') or '')}:"
            f"{normalize_value(item.get('choice_value') or '')}"
        )
    return ""


@dataclass
class ExtractionResult:
    paper_id: str
    datasets: list[dict[str, Any]]
    metrics: list[dict[str, Any]]
    architectures: list[dict[str, Any]]
    methodology: list[dict[str, Any]]
    cost_usd: float
    cached: bool
    parse_errors: int


def _merge_fer_runs(
    a: dict[str, Any] | None, b: dict[str, Any] | None
) -> dict[str, list[dict[str, Any]]]:
    """For each of the 4 FER fields, run the generic self-consistency merge
    with a field-specific key function.
    """
    a_dict = a if isinstance(a, dict) else {}
    b_dict = b if isinstance(b, dict) else {}

    result: dict[str, list[dict[str, Any]]] = {}
    for field_name in _FIELD_NAMES:
        items_a_raw = a_dict.get(field_name) or []
        items_b_raw = b_dict.get(field_name) or []
        items_a = items_a_raw if isinstance(items_a_raw, list) else []
        items_b = items_b_raw if isinstance(items_b_raw, list) else []

        result[field_name] = merge_with_self_consistency(
            items_a,
            items_b,
            key_fn=lambda item, _ft=field_name: _make_key(_ft, item),
        )
    return result


def extract_paper(client: LLMClient, paper: ParsedPaper) -> ExtractionResult:
    """Run self-consistent FER extraction on a single paper."""
    user_prompt = build_user_prompt(paper)

    response_a = client.call(
        model=EXTRACTION_MODEL,
        system=SYSTEM_PROMPT_A,
        user=user_prompt,
        max_tokens=4000,
        temperature=0.0,
    )
    response_b = client.call(
        model=EXTRACTION_MODEL,
        system=SYSTEM_PROMPT_B,
        user=user_prompt,
        max_tokens=4000,
        temperature=0.0,
    )

    parsed_a = safe_json_parse(response_a.text)
    parsed_b = safe_json_parse(response_b.text)
    parse_errors = sum(1 for p in (parsed_a, parsed_b) if p is None)

    merged = _merge_fer_runs(parsed_a, parsed_b)

    total_cost = response_a.cost_usd + response_b.cost_usd
    both_cached = response_a.cached and response_b.cached

    return ExtractionResult(
        paper_id=paper.paper_id,
        datasets=merged["datasets"],
        metrics=merged["metrics"],
        architectures=merged["architectures"],
        methodology=merged["methodology"],
        cost_usd=total_cost,
        cached=both_cached,
        parse_errors=parse_errors,
    )
