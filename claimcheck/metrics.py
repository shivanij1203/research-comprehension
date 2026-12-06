"""Scores comparable with the Citation-Integrity paper, plus how often it abstains.

The paper reports micro and macro F1 over ACCURATE / NOT_ACCURATE / IRRELEVANT.
When the checker sends a claim to a person (NEEDS_REVIEW), it is scored two ways:
as wrong (strict, comparable with the paper) and left out (what a reader sees when
the tool does give a verdict), along with the share it answered.
"""

from __future__ import annotations

from claimcheck.benchmark import LABELS
from claimcheck.judge import NEEDS_REVIEW


def f1_scores(gold: list[str], pred: list[str]) -> dict[str, float]:
    per = {}
    for label in LABELS:
        tp = sum(g == p == label for g, p in zip(gold, pred, strict=True))
        fp = sum(p == label and g != label for g, p in zip(gold, pred, strict=True))
        fn = sum(g == label and p != label for g, p in zip(gold, pred, strict=True))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        per[label] = {"precision": round(precision, 3), "recall": round(recall, 3),
                      "f1": round(2 * precision * recall / (precision + recall), 3) if precision + recall else 0.0,
                      "support": sum(g == label for g in gold)}
    micro = sum(g == p for g, p in zip(gold, pred, strict=True)) / len(gold) if gold else 0.0
    return {"micro_f1": round(micro, 3), "macro_f1": round(sum(v["f1"] for v in per.values()) / len(LABELS), 3),
            "per_label": per}


def summarize(gold: list[str], pred: list[str]) -> dict[str, object]:
    answered = [(g, p) for g, p in zip(gold, pred, strict=True) if p != NEEDS_REVIEW]
    return {
        "n": len(gold),
        "strict": f1_scores(gold, pred),
        "answered_share": round(len(answered) / len(gold), 3) if gold else 0.0,
        "when_answered": f1_scores([g for g, _ in answered], [p for _, p in answered]),
    }
