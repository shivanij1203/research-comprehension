"""Per-paper structured fact extraction.

Self-consistency strategy:
  - Run two extraction prompts per paper with different framings
  - Keep facts that BOTH runs agree on at confidence 1.0
  - Flag disagreements at confidence 0.5

Output: list of typed records ready to insert into facts.db.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from .llm_client import LLMClient, LLMResponse
from .pdf_parser import ParsedPaper

EXTRACTION_MODEL = "claude-haiku-4-5"
MAX_INPUT_TOKENS = 8000  # truncate long papers — focus on abstract + early sections + tables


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


def _build_user_prompt(paper: ParsedPaper) -> str:
    """Construct the per-paper extraction prompt within token budget.

    Includes: title, abstract, methodology/results sections, table text. Skips
    related work and references to save tokens.
    """
    parts: list[str] = []
    if paper.title:
        parts.append(f"TITLE: {paper.title}\n")
    if paper.abstract:
        parts.append(f"ABSTRACT:\n{paper.abstract[:2500]}\n")

    # Prefer methodology / experiments / results sections
    priority = {"method", "methods", "methodology", "approach", "experiments",
                "evaluation", "results", "discussion"}
    other_sections: list[dict[str, Any]] = []
    priority_sections: list[dict[str, Any]] = []
    for s in paper.sections:
        if s["name"] in priority:
            priority_sections.append(s)
        elif s["name"] not in {"references", "bibliography", "abstract", "acknowledgements"}:
            other_sections.append(s)

    budget_chars = 18000  # ~4500 tokens for sections
    used = 0
    for s in priority_sections + other_sections:
        text = s["text"][:4000]
        if used + len(text) > budget_chars:
            text = text[: budget_chars - used]
        parts.append(f"\n## {s['name'].upper()}\n{text}\n")
        used += len(text)
        if used >= budget_chars:
            break

    if paper.tables_text:
        tables_blob = "\n\n".join(paper.tables_text[:5])[:6000]
        parts.append(f"\n## TABLES (raw)\n{tables_blob}\n")

    return "".join(parts)


def _strip_code_fences(text: str) -> str:
    """Some models wrap JSON in ```json fences despite instructions."""
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    return text


def _safe_json_parse(text: str) -> dict[str, Any] | None:
    """Best-effort JSON parsing with cleanup."""
    text = _strip_code_fences(text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # Try to find the JSON blob in the response
        m = re.search(r"\{.*\}", text, re.DOTALL)
        if m:
            try:
                return json.loads(m.group(0))
            except json.JSONDecodeError:
                pass
    return None


def _normalize_name(s: str) -> str:
    """Loose canonical form: lowercase, strip non-alphanumeric, collapse spaces."""
    if not s:
        return ""
    s = s.lower()
    s = re.sub(r"[^a-z0-9]+", "", s)
    return s


def _normalize_value(s: str) -> str:
    """Normalize choice values: lowercase, strip, common true/false synonyms."""
    if not s:
        return ""
    s = str(s).lower().strip()
    if s in ("yes", "y", "true", "1"):
        return "yes"
    if s in ("no", "n", "false", "0"):
        return "no"
    return s


def _try_float(v: Any) -> float | None:
    if v is None:
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        # Strip percent sign or units
        if isinstance(v, str):
            cleaned = re.sub(r"[^0-9.\-]", "", v)
            try:
                return float(cleaned) if cleaned else None
            except ValueError:
                return None
        return None


def _make_key(field_type: str, item: dict[str, Any]) -> str:
    """Canonical key for matching items between two extraction runs.

    Uses loose normalization so 'AffectNet' matches 'affectnet' or 'Affect-Net',
    and accuracy=0.72 matches 0.7203 (rounded to 1 decimal).
    """
    if field_type == "datasets":
        return f"ds:{_normalize_name(item.get('name') or '')}"
    if field_type == "metrics":
        ds = _normalize_name(item.get("dataset") or "")
        mn = _normalize_name(item.get("metric_name") or "")
        v = _try_float(item.get("value"))
        # Round to 1 decimal — 0.72 vs 0.7223 should match
        v_str = f"{round(v, 1)}" if v is not None else "na"
        return f"m:{ds}:{mn}:{v_str}"
    if field_type == "architectures":
        return f"a:{_normalize_name(item.get('family') or '')}:{_normalize_name(item.get('backbone') or '')}"
    if field_type == "methodology":
        return f"x:{_normalize_name(item.get('choice_name') or '')}:{_normalize_value(item.get('choice_value') or '')}"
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


def _merge_with_self_consistency(
    a: dict[str, Any] | None, b: dict[str, Any] | None
) -> dict[str, list[dict[str, Any]]]:
    """For each list field, mark items with confidence=1.0 if BOTH runs agree,
    else 0.5. Items present in only one run still get included (we don't want
    to lose information) but flagged as low confidence.
    """
    result: dict[str, list[dict[str, Any]]] = {
        "datasets": [], "metrics": [], "architectures": [], "methodology": []
    }

    # Coerce non-dict outputs to empty dict — some model responses return a
    # bare list at the top level instead of an object with named fields.
    a_dict = a if isinstance(a, dict) else {}
    b_dict = b if isinstance(b, dict) else {}

    for field_name in result:
        items_a_raw = a_dict.get(field_name) or []
        items_b_raw = b_dict.get(field_name) or []
        # Defensively skip non-list values
        items_a = items_a_raw if isinstance(items_a_raw, list) else []
        items_b = items_b_raw if isinstance(items_b_raw, list) else []

        keys_b = {_make_key(field_name, item): item for item in items_b if isinstance(item, dict)}
        seen: set[str] = set()

        for item in items_a:
            if not isinstance(item, dict):
                continue
            key = _make_key(field_name, item)
            seen.add(key)
            if key in keys_b:
                merged = dict(item)
                merged["confidence"] = 1.0
                # Prefer the longer evidence text
                ev_a = item.get("evidence") or ""
                ev_b = keys_b[key].get("evidence") or ""
                merged["evidence"] = ev_a if len(ev_a) >= len(ev_b) else ev_b
                result[field_name].append(merged)
            else:
                merged = dict(item)
                merged["confidence"] = 0.5
                result[field_name].append(merged)

        for key, item in keys_b.items():
            if key not in seen:
                merged = dict(item)
                merged["confidence"] = 0.5
                result[field_name].append(merged)

    return result


def extract_paper(client: LLMClient, paper: ParsedPaper) -> ExtractionResult:
    """Run self-consistent extraction on a single paper."""
    user_prompt = _build_user_prompt(paper)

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

    parsed_a = _safe_json_parse(response_a.text)
    parsed_b = _safe_json_parse(response_b.text)
    parse_errors = sum(1 for p in (parsed_a, parsed_b) if p is None)

    merged = _merge_with_self_consistency(parsed_a, parsed_b)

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
