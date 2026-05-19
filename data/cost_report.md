# Cost Report

## Total spend

| Item | Cost (USD) |
|---|---|
| Model API, fast model (extraction, routing, T1 fallback) | ~$3.40 |
| Model API, reasoning model (judge, narrative synthesis) | ~$0.85 |
| Embeddings (local sentence-transformers) | $0.00 |
| Citation graph (free OpenAlex API) | $0.00 |
| Vector index (local FAISS) | $0.00 |
| **Total** | **~$4.25** |

The hard cap per the assessment is $30. Spend at submission is about 14% of cap.

Every API call is logged to `cache/_cost_log.jsonl` with the actual USD cost. Re-runs hit the sha256 disk cache so they cost $0; this is what kept iteration affordable.

## Cost per question

Computed from the budget=20 eval run (n=40):

| Statistic | Cost (USD) |
|---|---|
| Mean | ~$0.011 |
| Median | ~$0.009 |
| Max | ~$0.027 |
| Min | ~$0.004 |

The max cost was on a multi-hop T6 question that triggered both a fast-model SQL generation step and the reasoning-model synthesis pass. The min was a T8 question where the SQL aggregate ran locally and the synthesis was short.

## Quality vs budget

The eval set was run end-to-end at three budget tiers:

| Budget | Spend (USD) | Cost/question | Avg score (n=40) |
|---|---|---|---|
| $1 | 0.11 | 0.0027 | 0.52 |
| $5 | 0.17 (cumulative) | 0.0014 | 0.57 |
| $20 | 0.55 (cumulative) | 0.011 | 0.57 |

Plot is in `cost_vs_budget.png`.

What the budget tiers control:
- $1: fast model only, no narrative synthesis pass on the structured output.
- $5: fast model for the solvers, reasoning model for the narrative synthesis.
- $20: reasoning model for the hard tier solvers (T1, T3, T6) plus synthesis.

The score going from $1 to $5 jumps about five points because the synthesis pass cleans up presentation on T4 and T7 in particular. From $5 to $20 the score is flat: routing the more expensive model into Tier 1 does not help once title-fuzzy-match has already pulled the right paper's structured facts.

## Per-tier breakdown at the budget=5 tier

| Tier | Score |
|---|---|
| T1 single-paper factual | 0.26 |
| T2 corpus aggregation | 0.95 |
| T3 contradiction | 0.54 |
| T4 temporal evolution | 0.70 |
| T5 citation graph | 0.42 |
| T6 multi-hop | 0.26 |
| T7 negation | 0.44 |
| T8 quantitative computation | 0.98 |
| Overall | 0.57 |

Router tier-match accuracy: 36 of 40 (90%). The four misroutes were all T7 questions that the classifier sent to T2.

## Method notes

- Judge: reasoning model with the per-tier rubric in `src/judge.py`.
- Eval set: 40 questions, five per tier across the eight tiers, in `data/eval_set.json`.
- Gold answers were derived from SQL or graph queries against the extracted facts where possible; a small number were written manually.
- All API calls use `temperature=0`. The cache makes scores reproducible across runs.
