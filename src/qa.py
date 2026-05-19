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
from .llm_client import LLMClient
from .router import RouterDecision, route
from .solvers import SOLVERS, SolverContext, SolverResult


@dataclass
class QAResult:
    question: str
    final: FinalAnswer
    router: RouterDecision
    solver: SolverResult
    total_cost_usd: float


class QAPipeline:
    def __init__(
        self,
        db_path: Path | str,
        cache_dir: Path | str,
        faiss_index_dir: Path | str | None = None,
        citation_graph_path: Path | str | None = None,
        budget_tier: str = "default",
    ):
        self.db_path = Path(db_path)
        self.cache = APICache(cache_dir)
        self.client = LLMClient(self.cache)
        self.budget_tier = budget_tier
        self.faiss_index_dir = Path(faiss_index_dir) if faiss_index_dir else None
        self.citation_graph_path = Path(citation_graph_path) if citation_graph_path else None

        self.context = SolverContext(
            db_path=self.db_path,
            citation_graph_path=self.citation_graph_path,
            faiss_index_dir=self.faiss_index_dir,
            llm_client=self.client,
            budget_tier=budget_tier,
        )

    def answer(self, question: str) -> QAResult:
        # 1. Route
        router_decision = route(self.client, question)

        # 2. Solve with primary tier; fall back if low confidence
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

        # 3. Compose final answer with narrative synthesis + citations + confidence
        final = compose(
            result, self.db_path,
            question=question,
            llm_client=self.client,
            budget_tier=self.budget_tier,
        )

        total_cost = router_decision.cost_usd + result.cost_usd + (final.cost_usd - result.cost_usd)
        return QAResult(
            question=question,
            final=final,
            router=router_decision,
            solver=result,
            total_cost_usd=total_cost,
        )
