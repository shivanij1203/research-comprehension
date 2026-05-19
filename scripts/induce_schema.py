"""Induce a domain profile from a corpus by schema induction.

See docs/RFC-domain-general.md section 5.

Usage:
    python scripts/induce_schema.py
    python scripts/induce_schema.py --k 3 --sample-size 12 --seed 42
    python scripts/induce_schema.py --compare-fer    # known-good FER check

The induced profile is written to data/domain_profile.json for human review
(section 5.5). Extraction must not run against an unreviewed profile.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")

from src.cache import APICache  # noqa: E402
from src.embeddings import embed_texts  # noqa: E402
from src.llm_client import LLMClient  # noqa: E402
from src.schema_induction import (  # noqa: E402
    InductionResult,
    induce_schema,
    load_induction_papers,
)
from src.domain_profile import EntityType, save_profile, validate_profile  # noqa: E402

DATA = ROOT / "data"

# The hand-written FER schema, used by --compare-fer as ground truth. If
# induction on the FER corpus recovers types close to these, induction works.
KNOWN_FER_SCHEMA = {
    "dataset": "a dataset or benchmark used to train or evaluate models",
    "metric": "a reported quantitative performance result such as accuracy or F1",
    "architecture": "the model architecture or network backbone used",
    "methodology": "a methodological or design choice such as data augmentation",
}
FER_MATCH_THRESHOLD = 0.55  # loose: semantic match, not exact wording


def _print_entity_type(et: EntityType, indent: str = "  ") -> None:
    canon = " [canonical]" if et.is_canonical else ""
    print(f"{indent}{et.name}{canon} - {et.description}")
    for a in et.attributes:
        print(f"{indent}    . {a.name} ({a.dtype}) - {a.description}")


def _print_result(result: InductionResult) -> None:
    print()
    print("=" * 70)
    print("INDUCED DOMAIN PROFILE")
    print("=" * 70)
    profile = result.profile
    print(f"topic:       {profile.topic}")
    print(f"description: {profile.description}")
    print()

    print(f"CONFIRMED entity types ({len(profile.entity_types)}) "
          f"- present in >= 2 of {len(result.runs)} runs:")
    for et in profile.entity_types:
        _print_entity_type(et)
    if not profile.entity_types:
        print("  (none)")

    if result.candidates:
        print()
        print(f"CANDIDATE entity types ({len(result.candidates)}) "
              f"- proposed by one run only, reviewer decides:")
        for et in result.candidates:
            _print_entity_type(et)

    if result.dtype_conflicts:
        print()
        print("DTYPE CONFLICTS (resolve during review):")
        for c in result.dtype_conflicts:
            print(f"  ! {c}")

    if result.flagged_large:
        print()
        print("FLAG: more than 10 confirmed entity types - types may not be "
              "atomic; review whether some should be merged.")

    print()
    print("-" * 70)
    print("per-run summary:")
    for i, run in enumerate(result.runs, 1):
        status = "ok" if run.parse_ok else "PARSE FAILED"
        print(f"  run {i}: {status}, {len(run.entity_types)} types, "
              f"${run.cost_usd:.4f}{' (cached)' if run.cached else ''}")
    print(f"total cost: ${result.total_cost_usd:.4f}")
    print("-" * 70)

    issues = validate_profile(profile)
    if issues:
        print()
        print("VALIDATION ISSUES (must be fixed during review):")
        for issue in issues:
            print(f"  - {issue}")


def _compare_to_fer(result: InductionResult) -> None:
    """Match each known FER entity type to its closest induced type."""
    print()
    print("=" * 70)
    print("COMPARISON TO KNOWN FER SCHEMA")
    print("=" * 70)
    induced = list(result.profile.entity_types) + list(result.candidates)
    if not induced:
        print("no induced types to compare")
        return

    induced_texts = [f"{et.name}: {et.description}" for et in induced]
    known_texts = [f"{k}: {v}" for k, v in KNOWN_FER_SCHEMA.items()]
    induced_vecs = embed_texts(induced_texts)
    known_vecs = embed_texts(known_texts)

    matched = 0
    for ki, known_name in enumerate(KNOWN_FER_SCHEMA):
        scores = [
            float((known_vecs[ki] * induced_vecs[ii]).sum())
            for ii in range(len(induced))
        ]
        best = max(range(len(induced)), key=lambda ii: scores[ii])
        score = scores[best]
        hit = score >= FER_MATCH_THRESHOLD
        matched += int(hit)
        mark = "MATCH  " if hit else "MISSING"
        print(f"  {mark} {known_name:<14} -> {induced[best].name} "
              f"(cosine {score:.2f})")
    print()
    print(f"recovered {matched}/{len(KNOWN_FER_SCHEMA)} known FER entity types")
    if matched == len(KNOWN_FER_SCHEMA):
        print("induction recovered the known FER ontology - strong signal.")
    else:
        print("induction did not fully recover the FER ontology - inspect the "
              "induced types above before trusting induction on a new topic.")


def main() -> int:
    parser = argparse.ArgumentParser(description="Induce a domain profile.")
    parser.add_argument("--db", default=str(DATA / "facts.db"),
                        help="SQLite database with papers + sections tables.")
    parser.add_argument("--k", type=int, default=3,
                        help="Number of induction runs.")
    parser.add_argument("--sample-size", type=int, default=12,
                        help="Papers per induction run.")
    parser.add_argument("--seed", type=int, default=None,
                        help="Random seed for sample selection.")
    parser.add_argument("--threshold", type=float, default=0.80,
                        help="Cosine threshold for matching types across runs.")
    parser.add_argument("--model", default="claude-haiku-4-5",
                        help="Model used for induction.")
    parser.add_argument("--out", default=str(DATA / "domain_profile.json"),
                        help="Where to write the induced profile.")
    parser.add_argument("--compare-fer", action="store_true",
                        help="Compare the induced ontology to the known FER schema.")
    args = parser.parse_args()

    db_path = Path(args.db)
    if not db_path.exists():
        print(f"error: database not found: {db_path}", file=sys.stderr)
        return 1

    papers = load_induction_papers(db_path)
    print(f"loaded {len(papers)} papers from {db_path}")
    if len(papers) < args.sample_size:
        print(f"error: need at least {args.sample_size} papers, have "
              f"{len(papers)}", file=sys.stderr)
        return 1

    client = LLMClient(APICache(ROOT / "cache"))
    result = induce_schema(
        client=client,
        papers=papers,
        embed_fn=embed_texts,
        k=args.k,
        sample_size=args.sample_size,
        seed=args.seed,
        model=args.model,
        threshold=args.threshold,
    )

    _print_result(result)
    if args.compare_fer:
        _compare_to_fer(result)

    save_profile(result.profile, args.out)
    print()
    print(f"wrote induced profile to {args.out}")
    print("review it (RFC section 5.5) before running extraction.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
