# fer-research-comprehension

A research comprehension system over 100 papers in Facial Expression Recognition (FER). It answers natural-language questions across the 8 difficulty tiers in the assessment: single-paper factual, corpus aggregation, contradictions, temporal evolution, citation graph, multi-hop, negation, and quantitative computation.

The approach is to do most of the work up front. Each paper is parsed once and the extracted facts go into a SQLite database. After that, every question is routed to whichever reasoning engine fits the tier (SQL, vector retrieval over sections, or graph algorithms over the in-corpus citation network). See `ARCHITECTURE.md` for the design notes.

## Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

cp .env.example .env
# open .env and set ANTHROPIC_API_KEY=...
```

Before the first run, set a spend limit in the API console (I used $20). The pipeline shouldn't approach that but it is a safety net.

On macOS the local sentence-transformer can crash without these environment variables. The `run_all.sh` script sets them, but if you call individual scripts directly:

```bash
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
```

## Run

End to end, from corpus assembly through evaluation:

```bash
bash scripts/run_all.sh
```

Re-runs hit a sha256 disk cache so they cost nothing in API spend. To run individual steps, look at the script names in `scripts/`. The `scripts/status.py` script prints a snapshot of corpus size, DB row counts, indexes built, and total spend so far.

To add a new paper to the corpus by hand (e.g. one you sourced through institutional library access):

```bash
python scripts/add_paper.py <DOI-or-paper-id> <path-to-pdf>
```

The script validates the PDF first-page text against the expected title before accepting it.

## Web UI

A local web app over the same pipeline: ask a question, see which of the 8 question types it was routed to and why, the answer, the source papers (click one for its abstract), a confidence meter, and the work behind it (the SQL it ran, the raw result, the evidence rows).

```bash
venv/bin/python -m app.server          # then open http://127.0.0.1:8000
PORT=8010 venv/bin/python -m app.server   # any other port
```

It binds to 127.0.0.1 only, because every new question spends the API key in `.env`. Questions asked before come from the cache and cost nothing; the "Spent" figure on each answer counts only new API calls.

## Project layout

```
src/         core modules: cache, parser, extractor, solvers, judge, qa
app/         local web UI (FastAPI server + static page)
scripts/     pipeline runners
data/        corpus, manifest, indexes, eval results, cost report
tests/       unit tests
```

## Corpus

The goal was "top 100 most-cited FER papers, citation count >= 100, year 2010 onwards". Sourcing went through OpenAlex first, then Unpaywall and Semantic Scholar and arXiv title search for paywalled top-cited papers, and finally institutional library access for the gaps. Every PDF was title-validated against the manifest entry before being added to the corpus, which catches the case where a search returns the wrong paper.

The final corpus is 100 papers, with citation counts from 129 to 2095, median 316, and publication years from 2010 to 2024. The manifest with the schema requested in the assessment (id, title, authors, year, venue, citation_count, source_url) is at `data/manifest.csv`.

## Eval

40 questions across the 8 tiers, 5 per tier. Most gold answers were derived from SQL or graph queries against the extracted facts; a small number were written manually. The set is in `data/eval_set.json`.

Scoring uses an automated judge against a per-tier rubric. The score at the budget=5 tier is 0.57 average across the 40 questions, with router tier-match accuracy of 36 out of 40 (90%). Per-tier and per-budget breakdown is in `data/cost_report.md`.

## Cost

Hard cap is $30 per the assessment. I prepaid $20 in API credits with auto-reload disabled and set the workspace spend limit to $20 in the console. Every API call goes through `src/cache.py` which logs USD cost to `cache/_cost_log.jsonl` for the cost report. Total spend at submission is around $4.25.

The cost-vs-budget plot at three spend levels ($1, $5, $20) is at `data/cost_vs_budget.png`. Full breakdown is in `data/cost_report.md`.
