# Architecture

This is a short overview of how the system is put together. It is meant to help someone reading the code know what to look at first, not to advocate for design decisions.

## What the system does

It answers natural-language questions over a corpus of 100 facial-expression-recognition papers. The questions span the eight tiers described in the assessment: single-paper factual, corpus aggregation, contradiction, temporal evolution, citation-graph reasoning, multi-hop, negation, and quantitative computation.

The core idea is to do most of the work up front: every paper is parsed once and the extracted facts go into a SQLite database. After that, each question is routed to whichever reasoning engine fits the tier (SQL, vector retrieval over sections, or graph algorithms over the in-corpus citation network).

## Tier coverage

The eight tiers are handled as follows.

T1 (single-paper factual). The question is matched against paper titles in the manifest using word-overlap. Once a target paper is identified, the system pulls its extracted facts from SQLite (datasets, metrics, architectures, methodology choices, abstract, section excerpts) and answers from that context. If no title matches, it falls back to FAISS retrieval over chunked sections.

T2 (corpus aggregation). Hand-tuned SQL templates handle the most common patterns (most-used datasets, metric distributions, paper counts by dataset, architecture-family distribution). For questions that do not fit a template, the model writes the SQL.

T3 (contradiction). A self-join on the metrics table, grouping by dataset and metric name, flags clusters where the spread of reported values is at least 0.05. The disagreement itself is the answer; papers and numbers are surfaced together.

T4 (temporal evolution). The question is parsed for what to track over time (parameter count, accuracy, architecture family, methodology choice). The system runs a GROUP BY year query against the appropriate table and reports the trend.

T5 (citation graph). Built from OpenAlex's `referenced_works` field, restricted to in-corpus edges. The system computes in-degree centrality, PageRank, and shortest paths depending on the question.

T6 (multi-hop). Compositional questions are split. Patterns like "among papers using X, which Y" become a SQL filter intersection. Patterns like "highest-cited paper's datasets and which other papers also use them" are decomposed into a top-k lookup and a cross-reference query.

T7 (negation and absence). For benchmark-absence questions, a curated `field_canon` of standard FER datasets is compared against actual extracted dataset usage. For "papers that do not use X" patterns, the system runs a SQL `WHERE id NOT IN` query with appropriate filters.

T8 (quantitative computation). SQL aggregates (SUM, AVG, MIN, MAX, MEDIAN) over the relevant column. Pearson correlation is computed in Python.

## Layout

```
src/cache.py            sha256-keyed disk cache for all paid API calls
src/llm_client.py       cached client; routes to the configured model
src/pdf_parser.py       pymupdf-based parser; sections, tables, abstract
src/extractor.py        per-paper extraction with two-prompt agreement
src/embeddings.py       local sentence-transformer index over sections
src/citation_graph.py   in-corpus reference graph builder
src/schema.py           SQLite schema for facts.db
src/router.py           question -> tier classifier (with keyword fallback)
src/composer.py         final answer assembly with citations and confidence
src/judge.py            automated per-tier rubric scoring for evaluation
src/qa.py               end-to-end pipeline (router + solver + composer)
src/solvers/            one module per tier
scripts/                pipeline runners
tests/                  unit tests for the cache layer
data/                   corpus, manifest, indexes, eval results, cost report
```

## Things worth flagging for someone reading the code

The methodology table in SQLite has free-form `(choice_name, choice_value)` columns rather than a fixed enum. The reason is that the eight question tiers (especially the hidden test set) can ask about any methodological decision, so the extractor is asked to capture whatever it sees. A question like "which papers use cross-database evaluation" can then be answered with `WHERE LOWER(choice_name) LIKE '%cross_database%'` without code changes.

Each fact is extracted twice (with two differently-worded prompts) and tagged with confidence 1.0 if both prompts agree, 0.5 otherwise. Downstream queries can filter strictly when high precision matters.

Citations on every answer are ordered by the paper's external citation count, descending. This is a small thing but it surfaces the most-cited supporting work first when the user reads the answer.

## Cost notes

Hard cap is $30 per the assessment. I bought $20 in prepaid API credits with auto-reload disabled, set the workspace spend limit to $20 in the console, and rely on the disk cache so re-runs cost nothing. Total spend at submission is around $4.50.

Three budget tiers were evaluated end-to-end; details and the plot are in `data/cost_report.md` and `data/cost_vs_budget.png`.

## Known issues

T5 ranks papers by in-corpus in-degree. A handful of gold answers expected ranking by external citation count, which differs slightly.

T7 negation does not detect "are there years with no papers" gaps. The solver path for that pattern was not implemented.

The `field_canon` is curated for FER benchmarks specifically. Porting the system to a different topic would require rebuilding it.

Self-consistency agreement is around 30-40% across extracted facts; the rest sit at confidence 0.5. They are still queryable; queries that need strict matching can filter on confidence = 1.0.

## Reproducibility

All dependency versions are pinned in `requirements.txt`. All API calls use `temperature=0`. The full pipeline runs from a clean clone with `bash scripts/run_all.sh`. Some publisher PDFs needed institutional library access for the direct download; those are included in the data folder rather than re-fetched from the publisher each time.
