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

A local web app that works like a chat. The home page asks one question, "What do you want to understand?", and offers two ways in: add your own documents, or try the example collection of 100 papers. Answers cite their sources as numbered chips; opening one shows the passage (or the paper's abstract) in place. Follow-up questions ("what about the second one?") are rewritten into full questions from the last two turns before searching. The details behind each answer (question type, match strength, cost, closest passages) sit under "How this answer was made".

Other pages: `/tour` walks through how the paper pipeline works, and `/results` compares the accuracy numbers the example papers report.

```bash
venv/bin/python -m app.server          # then open http://127.0.0.1:8000
PORT=8010 venv/bin/python -m app.server   # any other port
```

It binds to 127.0.0.1 only, because every new question spends the API key in `.env`. Questions asked before come from the cache and cost nothing; the "Spent" figure on each answer counts only new API calls.

## Upload your own documents

The chat takes up to 100 PDFs or text files (drop them anywhere on the page) and answers from them, citing the document and page. Keyword search (BM25) picks about 30 candidate passages per question, the local embedding model ranks them, and the answer is written from the best eight. Questions that need advice, opinions or predictions are declined, and when the best passage is a weak match it says the documents don't cover it.

### How well it finds the right source

`data/docqa_eval_set.json` has 39 questions over all 100 PDFs: 29 that one specific paper answers, and 10 the papers can't answer. `scripts/eval_docqa.py` scores retrieval and the decline decision without any API calls:

| Measure | Result |
|---|---|
| Right paper among the top 8 passages | 28 / 29 (96.6%) |
| Right paper as the top passage | 18 / 29 (62.1%) |
| Answerable questions it attempts | 29 / 29 |
| Unanswerable questions declined at the match floor | 8 / 10 |
| Reading 100 PDFs (8,448 passages) | 44 s on a 2020 laptop CPU |

The two unanswerable questions that pass the floor are near the topic (lidar pedestrian detection, machine translation); the writing step is told to reply NOT_FOUND when the passages don't answer. `--answers` also writes the answers and has a judge model check that each cited passage supports its claim (needs API credit).

## Deploying

`deploy/build_space.sh` assembles a Hugging Face Docker Space in `build/space`: the uploads-only version, called Lemma. It contains code only. The example collection, the source PDFs, saved answers and `.env` stay out. Set the API key as a Space secret. The container runs with `UPLOADS_ONLY=1` (no example collection, tour or results page) and `PUBLIC_DEPLOY=1`: a $2 daily cap on model calls, 30 questions per visitor per hour, and generic error messages. `/api/stats` shows today's questions, spend, latency, refusal rate and helpful ratings.

Uploaded files, questions and answers are held in memory only. The one thing written to disk about a question is its cost, timing and outcome, so asking the same question about an upload twice costs twice.

## Project layout

```
src/         core modules: cache, parser, extractor, solvers, judge, qa
app/         web UI (FastAPI server, limits, stats, static pages)
docqa/       upload-your-own-documents: reading, search, answers, eval scoring
deploy/      Hugging Face Space bundle: Dockerfile, pinned requirements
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
