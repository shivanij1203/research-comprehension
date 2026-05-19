"""Tighten the relevance filter to strictly facial expression recognition.

The initial feasibility check captured emotion recognition across modalities
(EEG, speech, physiological, body). This re-filters to face-centric work only.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"

# Strict positive signals — paper must mention face/facial prominently
FACE_TERMS = [
    r"\bfacial\b",
    r"\bface\b",
    r"\bfaces\b",
]

# Topic signals — paper must be about expression/emotion/affect/AU
TOPIC_TERMS = [
    r"\bexpression\b",
    r"\bemotion\b",
    r"\baffect\b",
    r"\baffective\b",
    r"\baction unit\b",
    r"\bau detection\b",
    r"\bvalence\b",
    r"\barousal\b",
    r"\bmicro[- ]?expression\b",
]

# Hard exclusions — non-facial modalities
EXCLUDE_TERMS = [
    r"\beeg\b",
    r"\belectroencephalogra",
    r"\bphysiological signal",
    r"\bspeech emotion\b",
    r"\bspeech-based\b",
    r"\bvocal\b",
    r"\bbodily\b",
    r"\bbody expression",
    r"\bgait\b",
    r"\bgalvanic\b",
    r"\bgsr\b",
    r"\bheart rate\b",
    r"\becg\b",
    r"\bfmri\b",
    r"\bvirtual reality social\b",
    r"\bsocial cognition training",
    r"\bautism therapy\b",
]

# Strong positive (auto-include if title contains)
STRONG_POSITIVE = [
    r"facial expression recognition",
    r"facial action unit",
    r"facial affect",
    r"facial expression analysis",
    r"facial micro[- ]?expression",
    r"face emotion",
    r"affectnet",
    r"fer\d{4}",  # FER2013, FER+, etc.
    r"\bfer\b",
    r"action unit detection",
    r"facial expression classification",
    r"facial emotion recognition",
]


def matches_any(text: str, patterns: list[str]) -> bool:
    return any(re.search(p, text, re.IGNORECASE) for p in patterns)


def is_strict_fer(paper: dict) -> tuple[bool, str]:
    """Return (is_relevant, reason)."""
    title = (paper.get("title") or "").lower()

    # Auto-accept on strong positive
    if matches_any(title, STRONG_POSITIVE):
        # But still reject if exclusion term in title
        if matches_any(title, EXCLUDE_TERMS):
            return False, "strong_pos_but_excluded"
        return True, "strong_positive"

    # Auto-reject on exclusion term in title
    if matches_any(title, EXCLUDE_TERMS):
        return False, "excluded_modality"

    # Otherwise require BOTH face AND topic terms in title
    if matches_any(title, FACE_TERMS) and matches_any(title, TOPIC_TERMS):
        return True, "title_match"

    return False, "no_match"


def main() -> None:
    candidates = json.loads((DATA / "feasibility_candidates.json").read_text())
    print(f"loaded {len(candidates)} candidates")

    accepted = []
    reasons: dict[str, int] = {}
    for p in candidates:
        ok, reason = is_strict_fer(p)
        reasons[reason] = reasons.get(reason, 0) + 1
        if ok:
            accepted.append(p)

    print(f"accepted: {len(accepted)}")
    print("reason breakdown:")
    for r, n in sorted(reasons.items(), key=lambda kv: -kv[1]):
        print(f"  {r}: {n}")

    accepted.sort(key=lambda p: p.get("citation_count", 0), reverse=True)
    accepted_with_pdf = [p for p in accepted if p.get("has_oa_pdf")]
    print(f"\nstrict-FER with PDFs: {len(accepted_with_pdf)}")
    print(f"strict-FER without PDFs: {len(accepted) - len(accepted_with_pdf)}")

    if accepted_with_pdf:
        print(f"\ntop 100 PDF-having strict-FER citation range:")
        if len(accepted_with_pdf) >= 100:
            print(f"  citations: {accepted_with_pdf[0]['citation_count']} -> {accepted_with_pdf[99]['citation_count']}")
        else:
            print(f"  only {len(accepted_with_pdf)} available")

        print(f"\nyear distribution of top 100 strict-FER (PDF-having):")
        top100 = accepted_with_pdf[:100]
        year_dist: dict[int, int] = {}
        for p in top100:
            y = p.get("year") or 0
            year_dist[y] = year_dist.get(y, 0) + 1
        for y in sorted(year_dist):
            print(f"  {y}: {year_dist[y]}")

        print("\ntop 30 strict-FER with PDFs:")
        for i, p in enumerate(accepted_with_pdf[:30], 1):
            t = (p.get("title") or "")[:75]
            print(f"  {i:2}. [{p['citation_count']:>5}] [{p.get('year', '?')}] {t}")

    # Save the strict corpus
    out = DATA / "strict_fer_candidates.json"
    out.write_text(json.dumps(accepted, indent=2))
    print(f"\nsaved {len(accepted)} strict-FER candidates to {out}")

    # Decision
    print("\n" + "=" * 60)
    if len(accepted_with_pdf) >= 100:
        print("DECISION: GO ✓ — strictly-facial corpus has 100+ PDFs available")
    elif len(accepted_with_pdf) >= 80:
        print("DECISION: MARGINAL-GO — need 20 more PDFs from arXiv/author pages")
    else:
        print("DECISION: investigate — may need to broaden to 'facial+AU+micro' or pivot")
    print("=" * 60)


if __name__ == "__main__":
    main()
