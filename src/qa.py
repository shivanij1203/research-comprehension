"""End-to-end question answering pipeline.

Question → Router → Solver → Composer → Final Answer

Supports budget tiers for the cost-vs-budget plot:
  - "0":   local model only (e.g. via Ollama), no paid API
  - "1":   fast model only, no narrative synthesis
  - "5":   fast model for solvers, reasoning model for narrative synthesis
  - "20":  reasoning model for hard-tier solvers + synthesis
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .cache import APICache
from .composer import FinalAnswer, compose
from .domain_profile import DomainProfile, load_profile
from .limited_evidence_composer import LIMITED_EVIDENCE, compose_limited_evidence
from .llm_client import LLMClient
from .refusal_composer import compose_refusal
from .router import OUT_OF_SCOPE, RouterDecision, route
from .solvers import SOLVERS, SolverContext, SolverResult

# Confidence floor for in-scope answers. An in-scope question whose
# best solver confidence falls strictly below this value does not get a
# narrative answer; it gets a structured limited-evidence response
# instead (see limited_evidence_composer). The value 0.4 matches the
# existing fallback-dispatch threshold in _answer_in_scope and the
# composer's "low" confidence boundary, and sits above the RFC noise
# floor (0.20 at n=5). Strict less-than: a confidence of exactly 0.4
# passes through to a normal answer.
CONFIDENCE_FLOOR = 0.4


@dataclass
class QAResult:
    question: str
    final: FinalAnswer
    router: RouterDecision
    solver: SolverResult
    total_cost_usd: float
    # Out-of-scope refusal metadata. Defaults preserve backward
    # compatibility for in-scope callers that never read these fields.
    sub_category: str | None = None
    is_refusal: bool = False
    # Set when an in-scope question fell strictly below the confidence
    # floor and was answered with a structured limited-evidence response
    # rather than a narrative answer. Default preserves backward
    # compatibility for callers that never read this field.
    is_limited_evidence: bool = False


class QAPipeline:
    def __init__(
        self,
        db_path: Path | str,
        cache_dir: Path | str,
        faiss_index_dir: Path | str | None = None,
        citation_graph_path: Path | str | None = None,
        budget_tier: str = "default",
        profile_path: Path | str | None = None,
        confidence_floor: float = CONFIDENCE_FLOOR,
    ):
        self.db_path = Path(db_path)
        self.cache = APICache(cache_dir)
        self.client = LLMClient(self.cache)
        self.budget_tier = budget_tier
        self.confidence_floor = confidence_floor
        self.faiss_index_dir = Path(faiss_index_dir) if faiss_index_dir else None
        self.citation_graph_path = Path(citation_graph_path) if citation_graph_path else None

        # Domain profile is used by the refusal composer for the
        # {topic} template substitution on out-of-scope refusals. Lazy
        # loaded so the in-scope path pays no cost on questions that
        # never trigger a refusal.
        self.profile_path = Path(profile_path) if profile_path else None
        self._profile: DomainProfile | None = None

        self.context = SolverContext(
            db_path=self.db_path,
            citation_graph_path=self.citation_graph_path,
            faiss_index_dir=self.faiss_index_dir,
            llm_client=self.client,
            budget_tier=budget_tier,
        )

    def _get_profile(self) -> DomainProfile:
        """Lazy-load the domain profile for refusal text substitution.

        Resolution order:
          1. The explicit profile_path passed at construction time
          2. The canonical reviewed profile at data/profiles/fer.json
             relative to the repo root
          3. A minimal stub profile (topic="this corpus") so refusals
             still render even if the profile file is missing
        """
        if self._profile is not None:
            return self._profile
        if self.profile_path is None:
            default_path = (
                Path(__file__).resolve().parent.parent
                / "data" / "profiles" / "fer.json"
            )
            if default_path.exists():
                self.profile_path = default_path
        if self.profile_path is not None and self.profile_path.exists():
            self._profile = load_profile(self.profile_path)
        else:
            self._profile = DomainProfile(
                topic="this corpus", description="", entity_types=(),
            )
        return self._profile

    def answer(self, question: str) -> QAResult:
        # 1. Route
        router_decision = route(self.client, question)

        # 2. Dispatch by primary classification. Out-of-scope questions
        # bypass the tier solvers entirely and route to the refusal
        # composer instead. In-scope questions follow the normal path.
        if router_decision.primary == OUT_OF_SCOPE:
            return self._answer_out_of_scope(question, router_decision)
        return self._answer_in_scope(question, router_decision)

    def _answer_in_scope(
        self,
        question: str,
        router_decision: RouterDecision,
    ) -> QAResult:
        """Existing in-scope dispatch path, unchanged in behavior.

        Routes the question to the primary tier solver, falls back to
        the first fallback tier on low confidence, then composes the
        final narrative answer."""
        primary_tier = router_decision.primary
        solver_fn = SOLVERS.get(primary_tier)
        result: SolverResult
        if solver_fn is None:
            result = SOLVERS["T1"](question, self.context)
            result.tier = "T1 (router fallback)"
        else:
            result = solver_fn(question, self.context)

        # If primary returned low confidence, try the first fallback tier
        if result.confidence < 0.4 and router_decision.fallbacks:
            fallback_tier = router_decision.fallbacks[0]
            fallback_solver = SOLVERS.get(fallback_tier)
            if fallback_solver:
                fallback_result = fallback_solver(question, self.context)
                if fallback_result.confidence > result.confidence:
                    result = fallback_result
                    result.tier = f"{fallback_tier} (fallback from {primary_tier})"

        # 2b. Confidence floor. If the best solver result is still below
        # the floor, the corpus does not hold enough evidence for a
        # confident answer. Return a structured limited-evidence response
        # instead of synthesizing a narrative over thin evidence. Gating
        # here (before compose) skips the narrative-synthesis LLM call we
        # would otherwise discard; compose passes result.confidence
        # through unchanged, so this is the same value the design refers
        # to as final.confidence. Strict less-than: exactly-floor passes.
        if result.confidence < self.confidence_floor:
            return self._answer_limited_evidence(question, router_decision, result)

        # 3. Compose final answer with narrative synthesis + citations + confidence
        final = compose(
            result, self.db_path,
            question=question,
            llm_client=self.client,
            budget_tier=self.budget_tier,
        )

        total_cost = (
            router_decision.cost_usd
            + result.cost_usd
            + (final.cost_usd - result.cost_usd)
        )
        return QAResult(
            question=question,
            final=final,
            router=router_decision,
            solver=result,
            total_cost_usd=total_cost,
        )

    def _answer_limited_evidence(
        self,
        question: str,
        router_decision: RouterDecision,
        result: SolverResult,
    ) -> QAResult:
        """Limited-evidence path for in-scope questions below the floor.

        The question was correctly classified as in-scope and a tier
        solver ran (so this is not a refusal), but the best confidence
        the solver produced fell strictly below self.confidence_floor.
        Rather than synthesize a narrative over evidence the system does
        not trust, compose a structured limited-evidence response that
        states what happened, lists the facts that were found, and
        suggests a rephrase.

        No additional LLM call is made: the limited-evidence composer is
        template-driven. The original solver result is preserved on the
        QAResult.solver field so callers can inspect the raw evidence.
        The wrapped FinalAnswer carries the composed text and the
        solver's own (sub-floor) confidence for transparency.
        """
        profile = self._get_profile()
        limited = compose_limited_evidence(
            question=question,
            confidence=result.confidence,
            floor=self.confidence_floor,
            facts=result.evidence,
            tier=result.tier or router_decision.primary,
            profile=profile,
        )

        final = FinalAnswer(
            text=limited.text,
            paper_ids=list(result.paper_ids),
            citations=[],
            tier=LIMITED_EVIDENCE,
            confidence=result.confidence,
            cost_usd=0.0,
        )

        total_cost = router_decision.cost_usd + result.cost_usd
        return QAResult(
            question=question,
            final=final,
            router=router_decision,
            solver=result,
            total_cost_usd=total_cost,
            is_limited_evidence=True,
        )

    def _answer_out_of_scope(
        self,
        question: str,
        router_decision: RouterDecision,
    ) -> QAResult:
        """Refusal path for out-of-scope questions.

        No tier solver is invoked; no facts.db query for the question
        content is issued. The refusal composer is called directly with
        the router's sub_category and a one-sentence reason, then the
        result is wrapped in a FinalAnswer-shaped object so callers
        reading result.final.text continue to work unchanged.

        A stub SolverResult is attached to the QAResult so the
        solver field stays non-optional (preserves the existing
        QAResult shape contract). Callers checking is_refusal=True
        should not try to read solver-specific evidence; the stub
        carries text "(refused; see final.text)" as the only
        non-default field.
        """
        profile = self._get_profile()
        # If the router somehow produced out_of_scope without a
        # sub_category (defensive; the router validates this), default
        # to "judgment" as a generic refusal category.
        sub_category = router_decision.sub_category or "judgment"
        refusal = compose_refusal(
            question=question,
            sub_category=sub_category,
            reason=router_decision.reasoning,
            profile=profile,
        )

        final = FinalAnswer(
            text=refusal.text,
            paper_ids=[],
            citations=[],
            tier=OUT_OF_SCOPE,
            confidence=1.0,
            cost_usd=0.0,
        )

        # Stub solver result so QAResult.solver stays non-optional.
        # Tier reflects the refusal path; text is informational only.
        stub_solver = SolverResult(
            text="(refused; see final.text for the user-facing refusal)",
            paper_ids=[],
            evidence=[],
            confidence=1.0,
            cost_usd=0.0,
            cached=False,
            tier=OUT_OF_SCOPE,
        )

        return QAResult(
            question=question,
            final=final,
            router=router_decision,
            solver=stub_solver,
            total_cost_usd=router_decision.cost_usd,
            sub_category=sub_category,
            is_refusal=True,
        )
