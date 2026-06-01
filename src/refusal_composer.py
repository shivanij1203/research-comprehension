"""Refusal composer for out-of-scope router classifications.

When the router classifies a question as out_of_scope (any of the five
sub-categories: recommendation, judgment, prediction, ethics,
off_corpus), the QAPipeline calls compose_refusal here instead of
dispatching to a tier solver. The result is a structured refusal that
explains why the question is out of scope, names what the system can
answer instead, and invites a rephrase.

The composer is deliberately template-driven with no LLM call inside.
That choice is what makes the output deterministic across invocations
(same sub-category produces the same structural response pattern, with
question-specific text drawn from the original question), free, and
testable. The cost is that the refusal reads in a fixed register
across many invocations; if that ever becomes a problem in practice,
an LLM-paraphrase pass can be added without changing the public
interface here.

Four-part output structure, assembled in this order:

  1. acknowledgment   one sentence echoing what the question asked
  2. explanation      one or two sentences on why the question is out
                      of scope, varied per sub-category
  3. alternative      one or two example questions the system would
                      answer, drawn from a per-sub-category set
  4. offer            one short closing sentence inviting a rephrase

Tone constraints: professional, factual, redirective. No exclamation
points, no markdown, no headers, no apology language.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .domain_profile import DomainProfile

# Sub-category set kept in sync with src/router.VALID_SUB_CATEGORIES.
VALID_SUB_CATEGORIES = (
    "recommendation", "judgment", "prediction", "ethics", "off_corpus",
)

OUT_OF_SCOPE = "out_of_scope"


# --------------------------------------------------------------------------
# Templates
# --------------------------------------------------------------------------


# Explanations per sub-category. The {topic} placeholder is the
# DomainProfile.topic value. Templates that do not reference {topic} are
# domain-agnostic by design.
_EXPLANATIONS: dict[str, str] = {
    "recommendation": (
        "This system answers questions about what the {topic} research "
        "corpus reports. Designing or recommending systems is "
        "engineering judgment that is outside the corpus content."
    ),
    "judgment": (
        "Questions asking which approach is best, without a measurable "
        "criterion specified in the question itself, require value "
        "judgments the corpus does not provide. The system can report "
        "what specific metrics each paper claims; choosing among them "
        "is a judgment call the human reviewer makes."
    ),
    "prediction": (
        "Predictions about future trends are outside the corpus. The "
        "corpus contains a finite set of papers indexed at build time; "
        "the system cannot extrapolate beyond what those papers "
        "actually report."
    ),
    "ethics": (
        "Ethical and policy questions are outside the system's scope. "
        "The system reports what the corpus contains; ethical "
        "positions are not derivable from research findings alone."
    ),
    "off_corpus": (
        "The corpus indexed by this system covers {topic}. Questions "
        "about other research fields or sources are out of scope "
        "unless that field's papers are added to the corpus first."
    ),
}


# Alternative-question examples per sub-category. FER-specific defaults
# referenced via the actual eval-set tier conventions so a reader sees
# concrete examples of what the system would handle. A future generalized
# composer can swap these in via a per-profile alternatives table; for
# now the FER defaults are acceptable.
_ALTERNATIVES: dict[str, str] = {
    "recommendation": (
        "Try asking what specific approaches the corpus reports. For "
        "example: 'Which datasets are used most often in the corpus?' "
        "or 'What accuracy do CNN-based approaches report on FER2013?'"
    ),
    "judgment": (
        "Try asking for the specific facts. For example: 'Which paper "
        "reports the highest accuracy on FER2013?' is a Tier 8 "
        "question the system can answer because the ranking is by a "
        "measurable quantity in the corpus."
    ),
    "prediction": (
        "Try asking about historical trends already in the corpus. For "
        "example: 'How has model architecture changed across years in "
        "this corpus?' is a Tier 4 temporal question the system can "
        "answer."
    ),
    "ethics": (
        "Try asking about what the corpus reports on the topic. For "
        "example: 'Which papers discuss bias or fairness in FER "
        "datasets?' is a multi-hop question the system can answer."
    ),
    "off_corpus": (
        "Try asking about the available corpus. For example: 'What "
        "datasets does this corpus cover?' or 'How many papers from a "
        "given year are in the corpus?'"
    ),
}


# Consistent closing offer used by every refusal. Same wording every
# invocation, by design: the offer's job is to be reliable, not novel.
CLOSING_OFFER = (
    "Rephrase your question to ask about specific corpus content, and "
    "the system will route it to the appropriate tier solver."
)


# Acknowledgment patterns. Each entry is (regex, template). The regex
# captures group(1) carries the question's topic phrase. The template
# is filled with the captured group via .format(topic=...).
#
# Patterns are tried in order; first match wins. The fallback case
# (no pattern matches) uses _SUB_CATEGORY_LABEL below for a stable,
# never-empty acknowledgment.
#
# Matching is case-insensitive, anchored to the start of the question
# after leading whitespace. Each pattern strips a small set of common
# trailing punctuation from the captured topic.
_ACKNOWLEDGMENT_PATTERNS: list[tuple[str, str]] = [
    (r"^how would you\s+(.+?)[?.]?$",
     "Your question asks how to {topic}."),
    (r"^how should (?:i|we|one)\s+(.+?)[?.]?$",
     "Your question asks how to {topic}."),
    (r"^how does (.+?)\s+handle\s+(.+?)[?.]?$",
     "Your question asks how {topic} handles a related problem."),
    (r"^what'?s the best\s+(.+?)[?.]?$",
     "Your question asks about the best {topic}."),
    (r"^what is the best\s+(.+?)[?.]?$",
     "Your question asks about the best {topic}."),
    (r"^which\s+(.+?)\s+is the best[?.]?$",
     "Your question asks which {topic} is best."),
    (r"^which\s+(.+?)[?.]?$",
     "Your question asks about {topic}."),
    (r"^should (?:we|i|researchers|one)\s+(.+?)[?.]?$",
     "Your question asks whether to {topic}."),
    (r"^should\s+(.+?)[?.]?$",
     "Your question asks about whether {topic}."),
    (r"^is it (?:ethical|acceptable|appropriate) to\s+(.+?)[?.]?$",
     "Your question asks whether it is ethical to {topic}."),
    (r"^is\s+(.+?)\s+a better choice for\s+(.+?)[?.]?$",
     "Your question asks whether {topic} is a better choice."),
    (r"^is\s+(.+?)[?.]?$",
     "Your question asks about whether {topic}."),
    (r"^are there (.+?)[?.]?$",
     "Your question asks about {topic}."),
    (r"^are\s+(.+?)[?.]?$",
     "Your question asks about {topic}."),
    (r"^will\s+(.+?)[?.]?$",
     "Your question asks about whether {topic}."),
    (r"^what direction will\s+(.+?)\s+take\s+(.+?)[?.]?$",
     "Your question asks about the future direction of {topic}."),
    (r"^what does (.+?)\s+say about\s+(.+?)[?.]?$",
     "Your question asks what {topic} says."),
    (r"^what do (.+?)\s+show\s+(.+?)[?.]?$",
     "Your question asks what {topic} show."),
    (r"^what does (.+?)\s+say\s+(.+?)[?.]?$",
     "Your question asks what {topic} says."),
    (r"^predict\s+(.+?)[?.]?$",
     "Your question asks for a prediction about {topic}."),
    (r"^suggest\s+(.+?)[?.]?$",
     "Your question asks for a suggestion about {topic}."),
]


# Fallback labels per sub-category, used when no acknowledgment pattern
# matches the question shape. Keeps the acknowledgment field non-empty
# even on unusual phrasings.
_SUB_CATEGORY_LABEL: dict[str, str] = {
    "recommendation": "an engineering or design recommendation",
    "judgment": "a value judgment about the corpus content",
    "prediction": "a prediction about the future",
    "ethics": "an ethical or policy position",
    "off_corpus": "a topic that lies outside this corpus",
}


@dataclass(frozen=True)
class RefusalResult:
    """Structured refusal for an out-of-scope question.

    Carries `primary="out_of_scope"` as a self-describing field so the
    result is meaningful even when handled outside the QAPipeline wrapper
    (testing harness, CLI tool, future integration).
    """

    primary: str  # always "out_of_scope" for refusals
    sub_category: str
    acknowledgment: str
    explanation: str
    alternative: str
    offer: str
    text: str  # the four components joined into a final user-facing string


# --------------------------------------------------------------------------
# Topic extraction
# --------------------------------------------------------------------------


def _extract_topic(question: str) -> str | None:
    """Heuristic noun-phrase extraction.

    Tries each pattern in _ACKNOWLEDGMENT_PATTERNS in order; returns
    the rendered acknowledgment sentence if a pattern matches. Returns
    None if no pattern matches (caller falls back to the sub-category
    label).

    Captured groups are normalized: trimmed, leading articles preserved
    or not depending on the template, trailing punctuation stripped.
    Matching is case-insensitive (via the IGNORECASE flag) but the
    captured group preserves the question's original case so acronyms
    like FER are not lowercased to "fer" in the rendered acknowledgment.
    """
    q = question.strip()
    for pattern, template in _ACKNOWLEDGMENT_PATTERNS:
        m = re.match(pattern, q, flags=re.IGNORECASE)
        if not m:
            continue
        # Use the first non-empty captured group as the topic.
        groups = [g for g in m.groups() if g]
        if not groups:
            continue
        topic = groups[0].strip().rstrip("?.,;:")
        if len(topic) < 3:
            continue
        try:
            return template.format(topic=topic)
        except (KeyError, IndexError):
            continue
    return None


# --------------------------------------------------------------------------
# Public composer
# --------------------------------------------------------------------------


def compose_refusal(
    question: str,
    sub_category: str,
    reason: str,
    profile: DomainProfile,
) -> RefusalResult:
    """Render a structured refusal for an out-of-scope question.

    Arguments:
      question      the original user question (used by the
                    acknowledgment template)
      sub_category  one of the five values in VALID_SUB_CATEGORIES;
                    selects the explanation and alternative templates
      reason        the router's one-sentence rationale (currently
                    informational; future enhancements may surface it
                    in the explanation, but the v1 composer does not)
      profile       the active DomainProfile; profile.topic substitutes
                    into the templates that reference {topic}

    Raises ValueError if sub_category is not recognized. Returns a
    RefusalResult with all four components plus the assembled text.
    """
    if sub_category not in VALID_SUB_CATEGORIES:
        raise ValueError(
            f"unrecognized sub_category '{sub_category}'; expected one "
            f"of {sorted(VALID_SUB_CATEGORIES)}"
        )

    topic = profile.topic or "this research field"

    extracted = _extract_topic(question)
    if extracted:
        acknowledgment = extracted
    else:
        acknowledgment = (
            f"Your question asks about {_SUB_CATEGORY_LABEL[sub_category]}."
        )

    explanation = _EXPLANATIONS[sub_category].format(topic=topic)
    alternative = _ALTERNATIVES[sub_category]
    offer = CLOSING_OFFER

    # Assemble the four components into the final user-facing text.
    # Single blank line between components, no headers, no markdown.
    text = "\n\n".join([acknowledgment, explanation, alternative, offer])

    return RefusalResult(
        primary=OUT_OF_SCOPE,
        sub_category=sub_category,
        acknowledgment=acknowledgment,
        explanation=explanation,
        alternative=alternative,
        offer=offer,
        text=text,
    )
