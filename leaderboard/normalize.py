"""Rules that turn extracted results into comparable numbers.

Extraction leaves the same benchmark under several spellings, accuracy under a
dozen metric names, and values as fractions or percents. These rules merge only
what is genuinely the same and keep apart what isn't (CK is not CK+; a
cross-dataset transfer result is a different task). Unclear cases stay out of
the comparison instead of being guessed into it.
"""

from __future__ import annotations

import re

# Benchmarks people compare across papers, keyed by a squashed name (lowercase, letters and digits only).
_ALIASES = {
    "fer2013": "FER2013",
    "ferplus": "FERPlus", "fer": "FERPlus",          # "FER+" squashes to "fer"
    "ck": "CK", "ckplus": "CK+", "cohnkanadeckplus": "CK+", "extendedcohnkanadeckplus": "CK+",
    "rafdb": "RAF-DB",
    "affectnet": "AffectNet",
    "sfew": "SFEW", "sfew20": "SFEW",
    "mmi": "MMI",
    "jaffe": "JAFFE",
    "ouluca": "Oulu-CASIA", "oulucasia": "Oulu-CASIA", "oulucasianirvis": "Oulu-CASIA",
    "bu3dfe": "BU-3DFE",
    "multipie": "Multi-PIE",
}
# Variants that change the task: occluded or posed subsets, transfer between datasets.
_DIFFERENT_TASK = re.compile(r"^(occlusion|pose)-|\bto\b|cross", re.IGNORECASE)
# A class count written into a dataset name ("CK+ 7 expressions", "AffectNet-8") is protocol, not identity.
_CLASS_SUFFIX = re.compile(r"[\s-]*\d+\s*(?:expressions|classes|class)?\s*$", re.IGNORECASE)

_ACCURACY = re.compile(r"accuracy|recognition[_ ]rate", re.IGNORECASE)
_NOT_OVERALL_TOP1 = re.compile(
    r"top-?[2-9]|improvement|baseline|cross|gender|ethnicity|age|head pose|balanced|weighted|"
    r"_(?:neutral|happy|sad|sadness|anger|angry|fear|disgust|surprise|contempt)\b|per emotion|"
    r"(?:happiness|sadness|anger|fear|disgust|surprise)_recognition", re.IGNORECASE)
_CLASS_COUNT = re.compile(r"(\d+)\s*[- ]?\s*(?:class|classes|expressions|categories|emotions)\b|(?:affectnet)-(\d+)", re.IGNORECASE)
_NUMBER = re.compile(r"\d+(?:\.\d+)?")


def _squash(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower().replace("+", "plus"))


def canonical_dataset(raw: str) -> str | None:
    """The benchmark this name refers to, or None when it isn't a comparable benchmark."""
    raw = (raw or "").strip()
    if not raw or _DIFFERENT_TASK.search(raw):
        return None
    stem = raw if raw.lower().startswith("fer") else _CLASS_SUFFIX.sub("", raw)
    key = _squash(stem)
    if key in _ALIASES:
        return _ALIASES[key]
    inner = re.search(r"\(([^)]+)\)", raw)  # "Extended Cohn-Kanade (CK+)" -> "CK+"
    return _ALIASES.get(_squash(inner.group(1))) if inner else None


def is_top1_accuracy(metric_name: str) -> bool:
    """Overall top-1 accuracy under any of its spellings; not top-2, per-emotion or relative numbers."""
    name = metric_name or ""
    return bool(_ACCURACY.search(name)) and not _NOT_OVERALL_TOP1.search(name)


def to_percent(value: float) -> tuple[float, bool] | None:
    """(percent, converted_from_fraction), or None for a value that can't be an accuracy."""
    if value is None or value < 0 or value > 100:
        return None
    if value <= 1:
        return value * 100, True
    return value, False


def number_in_text(percent: float, text: str) -> bool:
    """Whether the quote really contains this number, as a percent or as a fraction."""
    for match in _NUMBER.findall(text or ""):
        number = float(match)
        if abs(number - percent) < 0.051 or abs(number * 100 - percent) < 0.051:
            return True
    return False


def class_count(*texts: str) -> int | None:
    for text in texts:
        match = _CLASS_COUNT.search(text or "")
        if match:
            return int(match.group(1) or match.group(2))
    return None


def protocol_tags(dataset_raw: str, metric_name: str, conditions: str) -> list[str]:
    text = f"{dataset_raw} {metric_name} {conditions}".lower()
    tags = []
    if "subject-independent" in text or "subject independent" in text:
        tags.append("subject-independent")
    elif "subject-dependent" in text or "subject dependent" in text:
        tags.append("subject-dependent")
    n = class_count(dataset_raw, metric_name, conditions)
    if n:
        tags.append(f"{n}-class")
    return tags
