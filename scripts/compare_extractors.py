"""Parity report between the migrated FER facts and the profile extractor.

Compares the rows in `facts` where source='fer_migration' (P2 migration of
the four legacy typed tables) against the rows where
source='profile_extractor' (the new induced-ontology extractor).

The report separates two failure classes the way P1's --compare-fer did:

  Class A: same instance, attribute disagreement.
    Both sources found an instance with the same normalized name within
    a mapped entity type, but their attribute dicts differ. This is
    typically a finding about *what metadata each schema captures* about
    the same thing, not a regression.

  Class B: instance found by only one source.
    One source found an entity instance in a paper that the other source
    did not. This is the harder finding because it tests whether the
    induced schema can locate the same things the hand-curated schema
    located. Split into B.1 (migration-only) and B.2 (profile-only).

Entity types that exist in only one source are reported as findings
without comparison, since there is nothing to compare against.

Output: data/parity_report.json (full machine-readable detail) plus a
printed Markdown summary.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.extraction_common import normalize_name  # noqa: E402

DEFAULT_DB = ROOT / "data" / "facts.db"
DEFAULT_OUT = ROOT / "data" / "parity_report.json"


# Migration label -> profile label. Each pair compares like-for-like.
# Migration types absent from this map (and profile types absent) are
# reported separately as findings, not as failures.
ENTITY_TYPE_ALIGNMENT: dict[str, str] = {
    "dataset": "dataset",
    "metric": "evaluation_metric",
    "architecture": "neural_network_architecture",
}


@dataclass
class FactRow:
    paper_id: str
    entity_type: str
    name: str
    attributes: dict
    confidence: float


@dataclass
class ClassARow:
    """Same normalized name in both sources, different attribute dicts."""
    paper_id: str
    aligned_type: str
    name: str
    attrs_migration: dict
    attrs_profile: dict
    shared_keys: list[str]
    keys_only_in_migration: list[str]
    keys_only_in_profile: list[str]
    value_disagreements: list[dict]


@dataclass
class ClassBRow:
    """Entity in one source only."""
    paper_id: str
    aligned_type: str
    name: str
    side: str  # "migration_only" or "profile_only"
    attributes: dict


@dataclass
class ParityReport:
    aggregate: dict = field(default_factory=dict)
    per_aligned_type: dict = field(default_factory=dict)
    unmapped_entity_types: dict = field(default_factory=dict)
    class_a_attribute_disagreements: list = field(default_factory=list)
    class_b_presence_disagreements: list = field(default_factory=list)


def _load_facts(conn: sqlite3.Connection, source: str) -> list[FactRow]:
    rows = conn.execute(
        "SELECT paper_id, entity_type, name, attributes, confidence "
        "FROM facts WHERE source = ?",
        (source,),
    ).fetchall()
    out: list[FactRow] = []
    for pid, et, name, attrs_json, conf in rows:
        try:
            attrs = json.loads(attrs_json) if attrs_json else {}
        except json.JSONDecodeError:
            attrs = {}
        out.append(
            FactRow(
                paper_id=pid or "",
                entity_type=et or "",
                name=name or "",
                attributes=attrs,
                confidence=float(conf or 0.0),
            )
        )
    return out


def _group_by_paper_and_type(
    facts: list[FactRow],
) -> dict[str, dict[str, dict[str, FactRow]]]:
    """Map paper_id -> entity_type -> normalized_name -> FactRow.

    If a (paper, type, normalized_name) appears more than once in the
    source, the highest-confidence fact wins so the parity comparison is
    deterministic.
    """
    out: dict[str, dict[str, dict[str, FactRow]]] = defaultdict(
        lambda: defaultdict(dict)
    )
    for f in facts:
        key = normalize_name(f.name)
        if not key:
            continue
        existing = out[f.paper_id][f.entity_type].get(key)
        if existing is None or f.confidence > existing.confidence:
            out[f.paper_id][f.entity_type][key] = f
    return out


def _diff_attributes(a: dict, b: dict) -> tuple[list[str], list[str], list[str], list[dict]]:
    """Compare two attribute dicts, return shared/only-a/only-b/value-disagreements."""
    keys_a = set(a)
    keys_b = set(b)
    shared = sorted(keys_a & keys_b)
    only_a = sorted(keys_a - keys_b)
    only_b = sorted(keys_b - keys_a)
    disagreements: list[dict] = []
    for k in shared:
        va, vb = a[k], b[k]
        if va != vb:
            disagreements.append({"key": k, "migration": va, "profile": vb})
    return shared, only_a, only_b, disagreements


def build_report(conn: sqlite3.Connection) -> ParityReport:
    migration = _load_facts(conn, "fer_migration")
    profile = _load_facts(conn, "profile_extractor")

    report = ParityReport()

    # Aggregate stats
    papers_mig = {f.paper_id for f in migration}
    papers_prof = {f.paper_id for f in profile}
    report.aggregate = {
        "migration_facts": len(migration),
        "profile_facts": len(profile),
        "migration_papers": len(papers_mig),
        "profile_papers": len(papers_prof),
        "papers_in_both": len(papers_mig & papers_prof),
        "papers_migration_only": sorted(papers_mig - papers_prof),
        "papers_profile_only": sorted(papers_prof - papers_mig),
    }

    # Entity-type distributions
    mig_type_counts: dict[str, int] = defaultdict(int)
    prof_type_counts: dict[str, int] = defaultdict(int)
    for f in migration:
        mig_type_counts[f.entity_type] += 1
    for f in profile:
        prof_type_counts[f.entity_type] += 1

    # Unmapped types: those in one source whose counterpart is missing
    mapped_mig_types = set(ENTITY_TYPE_ALIGNMENT.keys())
    mapped_prof_types = set(ENTITY_TYPE_ALIGNMENT.values())
    report.unmapped_entity_types = {
        "migration_only_types": {
            t: c for t, c in sorted(mig_type_counts.items())
            if t not in mapped_mig_types
        },
        "profile_only_types": {
            t: c for t, c in sorted(prof_type_counts.items())
            if t not in mapped_prof_types
        },
    }

    # Per-aligned-type comparison.
    # Scope to papers that exist in both sources so the "instance only in
    # one source" counts measure extractor disagreement, not just papers
    # that have not been processed by the profile extractor yet. Papers
    # in only one source are reported separately in the aggregate block.
    mig_grouped = _group_by_paper_and_type(migration)
    prof_grouped = _group_by_paper_and_type(profile)
    all_papers = sorted(papers_mig & papers_prof)

    per_type: dict[str, dict] = {}
    class_a: list[ClassARow] = []
    class_b: list[ClassBRow] = []

    for mig_type, prof_type in ENTITY_TYPE_ALIGNMENT.items():
        aligned_label = f"{mig_type}/{prof_type}"
        n_both = 0
        n_mig_only = 0
        n_prof_only = 0
        n_attr_agree = 0
        n_attr_disagree = 0

        for pid in all_papers:
            mig_keys = mig_grouped[pid].get(mig_type, {})
            prof_keys = prof_grouped[pid].get(prof_type, {})
            both = set(mig_keys) & set(prof_keys)
            mig_only = set(mig_keys) - set(prof_keys)
            prof_only = set(prof_keys) - set(mig_keys)

            n_both += len(both)
            n_mig_only += len(mig_only)
            n_prof_only += len(prof_only)

            for k in both:
                mig_fact = mig_keys[k]
                prof_fact = prof_keys[k]
                shared, ka, kb, disagreements = _diff_attributes(
                    mig_fact.attributes, prof_fact.attributes
                )
                if not disagreements and not ka and not kb:
                    n_attr_agree += 1
                else:
                    n_attr_disagree += 1
                    class_a.append(
                        ClassARow(
                            paper_id=pid,
                            aligned_type=aligned_label,
                            name=mig_fact.name,
                            attrs_migration=mig_fact.attributes,
                            attrs_profile=prof_fact.attributes,
                            shared_keys=shared,
                            keys_only_in_migration=ka,
                            keys_only_in_profile=kb,
                            value_disagreements=disagreements,
                        )
                    )

            for k in mig_only:
                f = mig_keys[k]
                class_b.append(
                    ClassBRow(
                        paper_id=pid,
                        aligned_type=aligned_label,
                        name=f.name,
                        side="migration_only",
                        attributes=f.attributes,
                    )
                )
            for k in prof_only:
                f = prof_keys[k]
                class_b.append(
                    ClassBRow(
                        paper_id=pid,
                        aligned_type=aligned_label,
                        name=f.name,
                        side="profile_only",
                        attributes=f.attributes,
                    )
                )

        per_type[aligned_label] = {
            "migration_total_instances": mig_type_counts[mig_type],
            "profile_total_instances": prof_type_counts[prof_type],
            "instances_found_in_both_per_paper": n_both,
            "instances_only_in_migration_per_paper": n_mig_only,
            "instances_only_in_profile_per_paper": n_prof_only,
            "matched_with_attr_agreement": n_attr_agree,
            "matched_with_attr_disagreement": n_attr_disagree,
        }

    report.per_aligned_type = per_type
    report.class_a_attribute_disagreements = [asdict(r) for r in class_a]
    report.class_b_presence_disagreements = [asdict(r) for r in class_b]
    return report


def print_summary(report: ParityReport) -> None:
    agg = report.aggregate
    print("# Parity report: profile_extractor vs fer_migration\n")
    print("## Aggregate")
    print(
        f"  migration: {agg['migration_facts']} facts across "
        f"{agg['migration_papers']} papers"
    )
    print(
        f"  profile:   {agg['profile_facts']} facts across "
        f"{agg['profile_papers']} papers"
    )
    print(f"  papers in both sources: {agg['papers_in_both']}")
    if agg["papers_migration_only"]:
        print(
            f"  papers in migration only: "
            f"{len(agg['papers_migration_only'])}"
        )
    if agg["papers_profile_only"]:
        print(
            f"  papers in profile only:   "
            f"{len(agg['papers_profile_only'])}"
        )

    print("\n## Per aligned entity type")
    print(
        f"  {'aligned':<45} {'mig':>6} {'prof':>6} "
        f"{'both':>6} {'m-only':>7} {'p-only':>7} "
        f"{'attrOK':>7} {'attr!=':>7}"
    )
    for label, stats in report.per_aligned_type.items():
        print(
            f"  {label:<45} "
            f"{stats['migration_total_instances']:>6} "
            f"{stats['profile_total_instances']:>6} "
            f"{stats['instances_found_in_both_per_paper']:>6} "
            f"{stats['instances_only_in_migration_per_paper']:>7} "
            f"{stats['instances_only_in_profile_per_paper']:>7} "
            f"{stats['matched_with_attr_agreement']:>7} "
            f"{stats['matched_with_attr_disagreement']:>7}"
        )

    print("\n## Unmapped entity types (finding, not regression)")
    mig_only = report.unmapped_entity_types["migration_only_types"]
    prof_only = report.unmapped_entity_types["profile_only_types"]
    if mig_only:
        for t, c in mig_only.items():
            print(f"  migration only: {t:30} {c:6d} facts")
    if prof_only:
        for t, c in prof_only.items():
            print(f"  profile only:   {t:30} {c:6d} facts")
    if not mig_only and not prof_only:
        print("  (every entity type is aligned)")

    print(
        f"\n## Class A: same instance, attribute disagreement "
        f"({len(report.class_a_attribute_disagreements)} cases)"
    )
    print("  paper_id      aligned_type                  name")
    for row in report.class_a_attribute_disagreements[:20]:
        print(
            f"  {row['paper_id']:<13} {row['aligned_type']:<29} "
            f"{row['name'][:40]}"
        )
    if len(report.class_a_attribute_disagreements) > 20:
        print(
            f"  ... and "
            f"{len(report.class_a_attribute_disagreements) - 20} more"
        )

    print(
        f"\n## Class B: presence disagreement "
        f"({len(report.class_b_presence_disagreements)} cases)"
    )
    n_mig_only = sum(
        1 for r in report.class_b_presence_disagreements
        if r["side"] == "migration_only"
    )
    n_prof_only = sum(
        1 for r in report.class_b_presence_disagreements
        if r["side"] == "profile_only"
    )
    print(f"  migration only: {n_mig_only} instances")
    print(f"  profile only:   {n_prof_only} instances")
    print("  Sample (top 10 of each side):")
    shown_mig = 0
    shown_prof = 0
    for row in report.class_b_presence_disagreements:
        if row["side"] == "migration_only" and shown_mig < 10:
            print(
                f"    [mig-only ]   {row['paper_id']:<13} "
                f"{row['aligned_type']:<29} {row['name'][:40]}"
            )
            shown_mig += 1
    for row in report.class_b_presence_disagreements:
        if row["side"] == "profile_only" and shown_prof < 10:
            print(
                f"    [prof-only]   {row['paper_id']:<13} "
                f"{row['aligned_type']:<29} {row['name'][:40]}"
            )
            shown_prof += 1


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", default=str(DEFAULT_DB))
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    args = parser.parse_args()

    conn = sqlite3.connect(args.db)
    report = build_report(conn)
    conn.close()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(asdict(report), indent=2) + "\n")
    print(f"wrote {out_path}\n")

    print_summary(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
