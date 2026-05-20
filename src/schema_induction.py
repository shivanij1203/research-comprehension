"""Schema induction: induce a DomainProfile from a sample of the corpus.

See docs/RFC-domain-general.md section 5. The pipeline:

  1. draw K samples of papers (disjoint when the corpus is large enough)
  2. run an LLM induction pass on each sample (induce_once)
  3. merge the K proposals by name-or-embedding consensus (merge_inductions)
  4. entity types confirmed in >= 2 of K runs become the profile; one-run
     types become candidates surfaced to the human reviewer

Determinism: the LLM runs at temperature 0; the only randomness is sample
selection, controlled by `seed`. The merge step takes an injected embedding
function so it is unit-testable without loading a model.
"""

from __future__ import annotations

import json
import math
import random
import re
import sqlite3
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .domain_profile import Attribute, DomainProfile, EntityType
from .llm_client import LLMClient

INDUCTION_MODEL = "claude-haiku-4-5"
DEFAULT_K = 3
DEFAULT_SAMPLE_SIZE = 12
DEFAULT_MATCH_THRESHOLD = 0.82  # tuned empirically on the FER reference domain
DEFAULT_ATTR_JACCARD_MIN = 0.20  # secondary signal for embedding-only matches
MIN_RUNS_TO_CONFIRM = 2
LARGE_ONTOLOGY_FLAG = 10  # > this many confirmed types flags for reviewer attention
EXCERPT_CHARS = 1500

# Embedding function: maps a list of texts to a sequence of vectors.
EmbedFn = Callable[[list[str]], Sequence[Sequence[float]]]

PRIORITY_SECTIONS = {
    "method",
    "methods",
    "methodology",
    "approach",
    "experiments",
    "evaluation",
    "results",
    "discussion",
}


# --------------------------------------------------------------------------
# Data types
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class InductionPaper:
    """A paper as seen by the induction step: metadata plus a bounded excerpt."""

    paper_id: str
    title: str
    abstract: str
    section_headers: tuple[str, ...]
    method_results_excerpt: str


@dataclass(frozen=True)
class InductionRun:
    """The result of one LLM induction pass over one sample."""

    sample_ids: tuple[str, ...]
    topic: str
    description: str
    entity_types: tuple[EntityType, ...]
    raw: dict[str, Any]
    cost_usd: float
    cached: bool
    parse_ok: bool


@dataclass(frozen=True)
class InductionResult:
    """The merged outcome of K induction runs."""

    profile: DomainProfile  # entity types confirmed in >= MIN_RUNS_TO_CONFIRM runs
    candidates: tuple[EntityType, ...]  # proposed by only one run
    runs: tuple[InductionRun, ...]
    dtype_conflicts: tuple[str, ...]
    total_cost_usd: float
    flagged_large: bool  # True if the confirmed ontology is suspiciously large
    # Confirmed clusters whose merged names collided. Surfaced to the reviewer
    # rather than silently demoted: the duplicate is itself informative.
    duplicate_name_groups: tuple[tuple[EntityType, ...], ...] = ()


# --------------------------------------------------------------------------
# The induction prompt
# --------------------------------------------------------------------------

INDUCTION_SYSTEM = """You are analyzing a sample of research papers from a single field in order to design a data schema for a research comprehension system. Your job is to propose the set of ENTITY TYPES that should be extracted from every paper in this field.

You are shown, for each sampled paper: its title, abstract, section headers, and an excerpt from its method/results sections.

An entity type qualifies ONLY if it meets ALL FOUR criteria:
  1. Recurrence     - instances of it appear in a majority of the sampled papers
  2. Queryability   - answering factual, aggregation, quantitative, or comparison
                      questions about this field requires it
  3. Extractability - it is stated concretely in papers, not something a reader
                      must infer
  4. Atomicity      - it is a single concept, not a bundle of several

For each proposed entity type return an object with:
  - name           a short snake_case label
  - description    one sentence describing it
  - justification  one sentence explaining how it meets criteria 1-4
  - is_canonical   true if instances form a standard set the field is expected
                   to use (e.g. standard benchmarks or datasets), else false
  - attributes     a list of objects, each with:
                     name        a short snake_case label
                     dtype       one of: text, number, bool
                     description one sentence

Also return:
  - topic        a short name for the field
  - description  one paragraph describing the field

Do not pad the list. Propose only entity types that genuinely meet all four
criteria. A typical empirical field has between 4 and 8 entity types, but
propose as many or as few as the sample actually supports.

Return ONLY a strict JSON object with this shape, no prose, no markdown fences:
{
  "topic": "string",
  "description": "string",
  "entity_types": [
    {"name": "string", "description": "string", "justification": "string",
     "is_canonical": false,
     "attributes": [{"name": "string", "dtype": "text", "description": "string"}]}
  ]
}"""


# --------------------------------------------------------------------------
# Loading papers
# --------------------------------------------------------------------------


def load_induction_papers(db_path: Path | str) -> list[InductionPaper]:
    """Read papers and their sections from a facts.db-style SQLite database."""
    conn = sqlite3.connect(str(db_path))
    try:
        paper_rows = conn.execute("SELECT id, title, abstract FROM papers").fetchall()
        section_rows = conn.execute(
            "SELECT paper_id, section_name, text FROM sections"
        ).fetchall()
    finally:
        conn.close()

    sections_by_paper: dict[str, list[tuple[str, str]]] = {}
    for paper_id, name, text in section_rows:
        sections_by_paper.setdefault(paper_id, []).append((name or "", text or ""))

    papers: list[InductionPaper] = []
    for paper_id, title, abstract in paper_rows:
        secs = sections_by_paper.get(paper_id, [])
        headers = tuple(name for name, _ in secs if name)
        papers.append(
            InductionPaper(
                paper_id=paper_id,
                title=title or "",
                abstract=abstract or "",
                section_headers=headers,
                method_results_excerpt=_build_excerpt(secs),
            )
        )
    return papers


def _build_excerpt(sections: list[tuple[str, str]]) -> str:
    """Concatenate method/results section text up to the excerpt budget."""
    parts: list[str] = []
    used = 0
    for name, text in sections:
        if name.strip().lower() not in PRIORITY_SECTIONS:
            continue
        chunk = text[: EXCERPT_CHARS - used]
        if not chunk:
            break
        parts.append(f"[{name}] {chunk}")
        used += len(chunk)
        if used >= EXCERPT_CHARS:
            break
    return "\n".join(parts)


# --------------------------------------------------------------------------
# Sampling
# --------------------------------------------------------------------------


def draw_samples(
    paper_ids: list[str], k: int, sample_size: int, seed: int | None = None
) -> list[list[str]]:
    """Draw k samples of `sample_size` ids.

    Samples are disjoint when the corpus is large enough (k * sample_size <= n);
    otherwise they are independent random draws and may overlap.
    """
    if k < 1:
        raise ValueError("k must be at least 1")
    rng = random.Random(seed)
    ids = list(paper_ids)
    if len(ids) < sample_size:
        raise ValueError(
            f"corpus has {len(ids)} papers, need at least {sample_size} to induce"
        )
    if k * sample_size <= len(ids):
        shuffled = ids[:]
        rng.shuffle(shuffled)
        return [
            shuffled[i * sample_size : (i + 1) * sample_size] for i in range(k)
        ]
    # Corpus too small for disjoint samples: independent random draws.
    return [rng.sample(ids, sample_size) for _ in range(k)]


# --------------------------------------------------------------------------
# One induction run
# --------------------------------------------------------------------------


def build_induction_prompt(papers: list[InductionPaper]) -> str:
    """Format a sample of papers into the induction user prompt."""
    blocks: list[str] = []
    for i, p in enumerate(papers, 1):
        block = [f"--- PAPER {i} ---", f"TITLE: {p.title}"]
        if p.abstract:
            block.append(f"ABSTRACT: {p.abstract[:1200]}")
        if p.section_headers:
            block.append(f"SECTION HEADERS: {', '.join(p.section_headers)}")
        if p.method_results_excerpt:
            block.append(f"METHOD/RESULTS EXCERPT:\n{p.method_results_excerpt}")
        blocks.append("\n".join(block))
    return "\n\n".join(blocks)


def _strip_fences(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    return text


def _safe_json_parse(text: str) -> dict[str, Any] | None:
    """Best-effort JSON parsing with cleanup, matching the extractor's behavior."""
    text = _strip_fences(text)
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.DOTALL)
        if not m:
            return None
        try:
            parsed = json.loads(m.group(0))
        except json.JSONDecodeError:
            return None
    return parsed if isinstance(parsed, dict) else None


def _parse_entity_types(raw: Any) -> tuple[EntityType, ...]:
    """Reuse DomainProfile's tolerant entity-type parsing on a raw list."""
    if not isinstance(raw, list):
        return ()
    return DomainProfile.from_dict(
        {"topic": "", "description": "", "entity_types": raw}
    ).entity_types


def induce_once(
    client: LLMClient,
    papers: list[InductionPaper],
    sample_ids: list[str],
    model: str = INDUCTION_MODEL,
) -> InductionRun:
    """Run a single LLM induction pass over one sample."""
    by_id = {p.paper_id: p for p in papers}
    sample = [by_id[pid] for pid in sample_ids if pid in by_id]
    prompt = build_induction_prompt(sample)

    resp = client.call(
        model=model,
        system=INDUCTION_SYSTEM,
        user=prompt,
        max_tokens=2000,
        temperature=0.0,
    )
    parsed = _safe_json_parse(resp.text)
    if parsed is None:
        return InductionRun(
            sample_ids=tuple(sample_ids),
            topic="",
            description="",
            entity_types=(),
            raw={},
            cost_usd=resp.cost_usd,
            cached=resp.cached,
            parse_ok=False,
        )
    return InductionRun(
        sample_ids=tuple(sample_ids),
        topic=str(parsed.get("topic", "")).strip(),
        description=str(parsed.get("description", "")).strip(),
        entity_types=_parse_entity_types(parsed.get("entity_types")),
        raw=parsed,
        cost_usd=resp.cost_usd,
        cached=resp.cached,
        parse_ok=True,
    )


# --------------------------------------------------------------------------
# Merge / consensus
# --------------------------------------------------------------------------


def _normalize(s: str) -> str:
    """Loose canonical form: lowercase, strip non-alphanumeric."""
    return re.sub(r"[^a-z0-9]+", "", (s or "").lower())


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    """Cosine similarity. Robust to non-normalized vectors."""
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


@dataclass
class _Cluster:
    """A group of entity types from different runs judged to be the same type."""

    members: list[tuple[int, EntityType]] = field(default_factory=list)

    def run_indices(self) -> set[int]:
        return {ri for ri, _ in self.members}


def _pick_most_common(values: list[str]) -> str:
    """Most frequent value; ties broken by first appearance. '' if empty."""
    counts: dict[str, int] = {}
    forms: dict[str, str] = {}
    for v in values:
        key = _normalize(v)
        counts[key] = counts.get(key, 0) + 1
        forms.setdefault(key, v)
    if not counts:
        return ""
    best_key = max(counts, key=lambda k: counts[k])
    return forms[best_key]


def _attr_name_set(et: EntityType) -> set[str]:
    """Normalized attribute-name set for one entity type."""
    return {_normalize(a.name) for a in et.attributes if a.name}


def _cluster_attr_names(cluster: _Cluster) -> set[str]:
    """Union of attribute names across all current members of a cluster."""
    out: set[str] = set()
    for _, et in cluster.members:
        out |= _attr_name_set(et)
    return out


def _jaccard(a: set[str], b: set[str]) -> float:
    """Jaccard similarity over two sets. Either set empty returns 0.0."""
    if not a or not b:
        return 0.0
    union = len(a | b)
    return len(a & b) / union if union else 0.0


def _update_centroid(
    prev: list[float], prev_n: int, new_vec: list[float]
) -> list[float]:
    """Running mean: incorporate new_vec into a centroid that previously
    averaged prev_n vectors. The centroid is the stable representative we
    score new candidate types against, so cluster identity doesn't depend on
    which member happened to be added first.
    """
    if not new_vec:
        return prev
    if not prev:
        return list(new_vec)
    new_n = prev_n + 1
    return [(p * prev_n + n) / new_n for p, n in zip(prev, new_vec)]


def _merge_cluster(cluster: _Cluster) -> tuple[EntityType, list[str]]:
    """Collapse a cluster's members into one EntityType; report dtype conflicts."""
    members = [et for _, et in cluster.members]
    name = _pick_most_common([et.name for et in members])
    description = max((et.description for et in members), key=len, default="")
    canonical_votes = sum(1 for et in members if et.is_canonical)
    is_canonical = canonical_votes * 2 >= len(members)

    # Union attributes across members, keyed by normalized attribute name.
    groups: dict[str, list[Attribute]] = {}
    order: list[str] = []
    for et in members:
        for a in et.attributes:
            key = _normalize(a.name)
            if not key:
                continue
            if key not in groups:
                groups[key] = []
                order.append(key)
            groups[key].append(a)

    attributes: list[Attribute] = []
    conflicts: list[str] = []
    for key in order:
        group = groups[key]
        distinct_dtypes = sorted({a.dtype for a in group})
        chosen_dtype = _pick_most_common([a.dtype for a in group])
        if len(distinct_dtypes) > 1:
            conflicts.append(
                f"{name}.{group[0].name}: dtype disagreement "
                f"{distinct_dtypes}, using '{chosen_dtype}'"
            )
        attributes.append(
            Attribute(
                name=group[0].name,
                dtype=chosen_dtype,
                description=max(
                    (a.description for a in group), key=len, default=""
                ),
            )
        )
    return (
        EntityType(
            name=name,
            description=description,
            is_canonical=is_canonical,
            attributes=tuple(attributes),
        ),
        conflicts,
    )


def merge_inductions(
    runs: list[InductionRun],
    embed_fn: EmbedFn,
    threshold: float = DEFAULT_MATCH_THRESHOLD,
    min_runs: int = MIN_RUNS_TO_CONFIRM,
    attr_jaccard_min: float = DEFAULT_ATTR_JACCARD_MIN,
) -> InductionResult:
    """Merge K induction runs into a profile by name-or-embedding consensus.

    Matching rule for placing a proposed entity type into an existing cluster:
      - normalized name equals any cluster member's name (high-confidence), OR
      - cosine(candidate vector, cluster centroid) >= threshold AND the
        candidate's attribute-name set overlaps the cluster's attribute-name
        set with Jaccard >= attr_jaccard_min.

    The attribute-overlap secondary signal catches the failure mode where two
    semantically distinct types share enough description vocabulary to embed
    close (e.g. "neural_architecture" and "dataset" both mentioning "modality").

    Each candidate is placed into the BEST-scoring eligible cluster, not the
    first one it qualifies for, so cluster membership doesn't depend on
    iteration order. One vote per run: at most one type per run joins a cluster.

    A cluster confirmed in >= min_runs runs joins the profile, except when two
    confirmed clusters end up with the same final name. Those collisions are
    excluded from the profile and surfaced in `duplicate_name_groups` for the
    reviewer to disambiguate (per RFC 5.5).
    """
    ok_runs = [r for r in runs if r.parse_ok]

    items: list[tuple[int, EntityType]] = []
    for run_idx, run in enumerate(ok_runs):
        for et in run.entity_types:
            items.append((run_idx, et))

    texts = [f"{et.name}: {et.description}" for _, et in items]
    raw_vecs: list[list[float]] = (
        [list(v) for v in embed_fn(texts)] if texts else []
    )

    clusters: list[_Cluster] = []
    centroids: list[list[float]] = []

    for idx, (run_idx, et) in enumerate(items):
        vec = raw_vecs[idx] if idx < len(raw_vecs) else []
        et_attrs = _attr_name_set(et)
        et_norm = _normalize(et.name)

        best_ci = -1
        best_score = -1.0
        for ci, cluster in enumerate(clusters):
            if run_idx in cluster.run_indices():
                continue  # one vote per run
            name_hit = any(
                et_norm == _normalize(m_et.name) for _, m_et in cluster.members
            )
            if name_hit:
                score = 1.0
            else:
                if not vec or not centroids[ci]:
                    continue
                cos = _cosine(vec, centroids[ci])
                if cos < threshold:
                    continue
                if _jaccard(et_attrs, _cluster_attr_names(cluster)) < attr_jaccard_min:
                    continue
                score = cos
            if score > best_score:
                best_score = score
                best_ci = ci

        if best_ci >= 0:
            n_before = len(clusters[best_ci].members)
            clusters[best_ci].members.append((run_idx, et))
            centroids[best_ci] = _update_centroid(
                centroids[best_ci], n_before, vec
            )
        else:
            clusters.append(_Cluster(members=[(run_idx, et)]))
            centroids.append(list(vec))

    # Merge each cluster down to a single EntityType, partition by support.
    confirmed_pairs: list[tuple[_Cluster, EntityType]] = []
    candidates: list[EntityType] = []
    dtype_conflicts: list[str] = []
    for cluster in clusters:
        merged, conflicts = _merge_cluster(cluster)
        dtype_conflicts.extend(conflicts)
        if len(cluster.run_indices()) >= min_runs:
            confirmed_pairs.append((cluster, merged))
        else:
            candidates.append(merged)

    # Detect confirmed clusters whose final names collide.
    grouped: dict[str, list[EntityType]] = {}
    order: list[str] = []
    for _, merged_et in confirmed_pairs:
        key = _normalize(merged_et.name)
        if key not in grouped:
            grouped[key] = []
            order.append(key)
        grouped[key].append(merged_et)

    confirmed: list[EntityType] = []
    duplicate_name_groups: list[tuple[EntityType, ...]] = []
    for key in order:
        group = grouped[key]
        if len(group) == 1:
            confirmed.append(group[0])
        else:
            # Surface the collision; do not silently demote either side.
            duplicate_name_groups.append(tuple(group))

    profile = DomainProfile(
        topic=_pick_most_common([r.topic for r in ok_runs]),
        description=max(
            (r.description for r in ok_runs), key=len, default=""
        ),
        entity_types=tuple(confirmed),
        canon=(),
    )
    return InductionResult(
        profile=profile,
        candidates=tuple(candidates),
        runs=tuple(runs),
        dtype_conflicts=tuple(dtype_conflicts),
        total_cost_usd=sum(r.cost_usd for r in runs),
        flagged_large=len(confirmed) > LARGE_ONTOLOGY_FLAG,
        duplicate_name_groups=tuple(duplicate_name_groups),
    )


# --------------------------------------------------------------------------
# Orchestrator
# --------------------------------------------------------------------------


def induce_schema(
    client: LLMClient,
    papers: list[InductionPaper],
    embed_fn: EmbedFn,
    k: int = DEFAULT_K,
    sample_size: int = DEFAULT_SAMPLE_SIZE,
    seed: int | None = None,
    model: str = INDUCTION_MODEL,
    threshold: float = DEFAULT_MATCH_THRESHOLD,
    attr_jaccard_min: float = DEFAULT_ATTR_JACCARD_MIN,
) -> InductionResult:
    """Run the full schema induction pipeline: sample, induce K times, merge."""
    samples = draw_samples([p.paper_id for p in papers], k, sample_size, seed)
    runs = [induce_once(client, papers, sample, model) for sample in samples]
    return merge_inductions(runs, embed_fn, threshold, attr_jaccard_min=attr_jaccard_min)
