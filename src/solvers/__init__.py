"""Tier-specific solvers for the 8 question categories.

Each solver implements:
    answer(question, context) -> SolverResult

with structured fields: text, paper_ids, evidence, confidence, cost_usd.
"""

from .base import SolverResult, SolverContext
from . import tier1, tier2, tier3, tier4, tier5, tier6, tier7, tier8

SOLVERS = {
    "T1": tier1.solve,
    "T2": tier2.solve,
    "T3": tier3.solve,
    "T4": tier4.solve,
    "T5": tier5.solve,
    "T6": tier6.solve,
    "T7": tier7.solve,
    "T8": tier8.solve,
}

__all__ = ["SolverResult", "SolverContext", "SOLVERS"]
