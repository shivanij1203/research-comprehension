# RFC: Domain-General Research Comprehension System

Status: Draft v2 (revised after technical review)
Author: Shivani Jagannatham
Date: 2026-05-19

## 1. Motivation

The current system answers questions over a corpus of 100 Facial Expression
Recognition (FER) papers across 8 question tiers. It works, but the corpus
topic is baked into the code: extraction prompts say "FER paper", the database
has an `architectures` table that only makes sense for vision models, and the
canon of expected benchmarks is a hand-written FER list.

The goal of this project is to lift that limitation. Point the system at any
research topic, give it ~100 papers, and have it work without code changes.
This matters for the USF Behavioral AI Lab, where corpora change with each
research question.

## 2. Core thesis

The system has two layers, and only one of them is topic-specific.

- **The taxonomy of question types is universal.** The 8 tiers (single-paper
  factual, corpus aggregation, contradiction, temporal evolution, citation
  graph, multi-hop, negation, quantitative) describe *how* a question is
  answered. They apply to any research corpus.
- **The ontology is not universal.** The set of entities and attributes worth
  extracting from a paper depends entirely on the field. FER papers have
  `{dataset, metric, architecture, method-choice}`. A clinical-trials corpus
  has `{drug, dosage, sample-size, outcome, effect-size}`. An NLP corpus has
  `{task, model, dataset, metric}`.

So the generalization is a clean decoupling: keep the field-agnostic machinery
exactly as it is, and route everything that is field-specific through a single
**domain profile** that is *induced from the corpus itself*.

## 3. What is reused vs what changes

Reused without modification:

- The 8-tier taxonomy and the router architecture (primary tier plus ranked
  fallbacks).
- `QAPipeline`, `composer`, `cache`, `judge`, the FAISS embedding layer, the
  NetworkX citation graph.
- The `papers`, `sections`, and `refs` database tables.
- The self-consistency strategy (multiple framings, agreement raises
  confidence). This project reuses it twice: in extraction, and in induction.

Changes required:

- `extractor.py` prompts are templated from the domain profile instead of
  hardcoding "FER paper".
- `schema.py` replaces the four ad-hoc tables (`datasets`, `metrics`,
  `architectures`, `methodology`) with one generic fact store.
- `tier2.py` and `tier8.py` read entity types and numeric attributes from the
  profile instead of hardcoding column knowledge.
- `tier7.py` reads the field canon from the profile instead of a hardcoded
  benchmark list.
- The router few-shot examples become topic-neutral or profile-injected.
- `composer.py` gains answer-level confidence propagation (section 8).

## 4. The domain profile

A `DomainProfile` is a structured description of a corpus's ontology. It is the
single source of truth for everything field-specific.

```
DomainProfile
  topic: str                  # "Facial Expression Recognition"
  description: str            # one paragraph describing the field
  entity_types: list[EntityType]
  canon: list[CanonItem]      # standard things expected in the field (drives T7)

EntityType
  name: str                   # snake_case: "dataset", "metric", "drug"
  description: str
  is_canonical: bool          # instances form a standard set the field uses
  attributes: list[Attribute]

Attribute
  name: str
  dtype: "text" | "number" | "bool"
  description: str

CanonItem
  name: str
  category: str
  description: str
```

The set of numeric attributes (used by Tier 8) is derived from the profile:
every attribute with `dtype == "number"`. The profile is stored as JSON at
`data/domain_profile.json` and is small enough to read and edit by hand.

## 5. Schema induction

This is the research contribution, so it is specified in full. The profile is
not hand-written per topic. It is induced from a sample of the corpus by an
LLM, made stable by consensus across multiple runs, and then gated by a human
review step before extraction begins.

### 5.1 Input to an induction run

One run sees a sample of 12 papers drawn at random from the corpus. For each
sampled paper the run is given:

- title and abstract,
- the list of section headers,
- the first ~1500 characters of any method, approach, experiments, or results
  section.

Section headers and method/results excerpts are included deliberately: an
abstract alone does not reveal what is reported in tables, and the quantitative
and aggregation tiers depend on knowing what is reported, not just what is
claimed. The total input is bounded to the same ~8000-token budget the
extractor already uses.

### 5.2 The induction prompt

The run is asked to propose the entity types to extract. The prompt enforces an
explicit four-part rubric. An entity type qualifies only if it meets all four:

1. **Recurrence.** Instances appear in a majority of the sampled papers.
2. **Queryability.** Answering factual, aggregation, quantitative, or
   comparison questions about this field requires it.
3. **Extractability.** It is stated concretely in papers, not something a
   reader must infer.
4. **Atomicity.** It is a single concept, not a bundle of several.

The prompt (system role, abbreviated):

```
You are analyzing a sample of research papers from a single field in order to
design a data schema for a research comprehension system. Propose the set of
ENTITY TYPES that should be extracted from every paper in this field.

An entity type qualifies ONLY if it meets ALL four criteria:
  1. Recurrence    - instances appear in a majority of the sampled papers
  2. Queryability  - factual, aggregation, quantitative, or comparison
                     questions about this field require it
  3. Extractability- it is stated concretely in papers, not inferred
  4. Atomicity     - it is one concept, not a bundle

For each proposed entity type return:
  - name           snake_case label
  - description    one sentence
  - justification  one sentence on how it meets criteria 1-4
  - is_canonical   true if instances form a standard set the field is
                   expected to use (benchmarks, standard datasets)
  - attributes     list of {name, dtype: text|number|bool, description}

Also return: topic (short field name), description (one paragraph).
Do not pad the list. Propose only types that genuinely meet all four
criteria. Return strict JSON, no prose, no markdown fences.
```

Requiring a per-type justification against the rubric forces the model to
reason about each candidate rather than free-associate, and gives the human
reviewer something concrete to check.

### 5.3 Consensus across runs (merge logic)

A single run is unstable: the sample it saw biases the result. Induction is run
**K = 3 times** over three disjoint 12-paper samples. The three proposals are
then merged.

Two proposed entity types from different runs are considered the **same type**
if either:

- their `name` values match after normalization (lowercase, strip
  non-alphanumeric), or
- the cosine similarity of their `description` embeddings exceeds **0.80**,
  using the same `bge-small-en-v1.5` model the retrieval layer already uses.

A type is **confirmed** if, after matching, it appears in at least **2 of the 3
runs**. This is the same self-consistency principle the extractor already uses,
applied one level up. Attributes inside a confirmed type are unioned across the
runs and deduplicated by the same name-or-embedding rule. When two runs
disagree on an attribute's `dtype`, the conflict is surfaced to the reviewer
rather than resolved silently.

A type that appears in only one run is **not** dropped. It goes to a separate
`candidates` list in the induction output, shown to the reviewer as
"proposed by one run only", so a genuine but rare entity type is not lost.

The cosine threshold is a tunable parameter, not a derived constant. It is
expected to need adjustment per corpus and is exposed as a CLI parameter
rather than hardcoded. The default is set to 0.82, tuned empirically on the
FER reference domain (section 12) under the stability check.

A second signal protects against the failure mode where two semantically
distinct types share enough description vocabulary to embed close (for
example, "neural_architecture" and "dataset" both mentioning "modality"):
when matching by embedding alone (no normalized-name equality), the candidate
and the cluster must also share enough attribute names. Concretely, the
Jaccard similarity of their normalized attribute-name sets must be at least
0.20. Name-match is exempt from this check, since the names already carry
strong evidence of the same concept; attribute disagreements there are
unioned and any dtype conflict is reported.

Cluster representatives are running-mean centroids of all current member
vectors, not the first member's vector. This makes cluster identity
independent of iteration order, and is paired with best-match placement: a
new candidate goes to the highest-scoring eligible cluster rather than the
first cluster it qualifies for.

When two confirmed clusters happen to settle on the same final name (the
merge-by-majority can produce this when distinct concepts pick the same
label), both are excluded from the profile and surfaced in a
`duplicate_name_groups` field. Silent demotion would discard a real entity
type; raising it to the reviewer preserves the signal.

### 5.4 Stopping condition

There is no fixed cap on the number of entity types. The earlier draft said "4
to 7"; that bound is removed because a field may genuinely have more. The
consensus rule (confirmed in 2 of 3 runs) is the real filter. As a guardrail,
if more than 10 types are confirmed the induction output flags this for
reviewer attention, since a very large ontology usually means types are not
atomic and should be split or merged.

### 5.5 The human review gate

The induced profile is written to `data/domain_profile.json` and printed for
review. This is a real gate, not a rubber stamp. The reviewer checks:

- every entity type is atomic and clearly named,
- numeric attributes are correctly flagged `dtype: number` (this directly
  drives Tier 8),
- no entity type critical to the field is missing (reviewer domain knowledge),
- no two types are near-duplicates that the merge step failed to catch,
- the `is_canonical` flags and resulting canon list reflect genuinely standard
  items,
- one-run `candidates` are either promoted or discarded with intent.

The reviewer edits the JSON directly. The edited profile is then frozen and is
the sole input to extraction. Extraction does not run against an unreviewed
profile.

## 6. The fact store (EAV)

The four ad-hoc tables collapse into one generic, evidence-carrying table.

```sql
CREATE TABLE facts (
    id            INTEGER PRIMARY KEY,
    paper_id      TEXT,
    entity_type   TEXT,    -- an entity type name from the profile
    name          TEXT,    -- the primary identifying name of this instance
    attributes    TEXT,    -- JSON object: attribute name -> value
    evidence_text TEXT,
    confidence    REAL,
    FOREIGN KEY (paper_id) REFERENCES papers(id)
);
CREATE INDEX idx_facts_paper ON facts(paper_id);
CREATE INDEX idx_facts_type  ON facts(entity_type);
```

`papers`, `sections`, and `refs` are unchanged. `field_canon` becomes `canon`,
populated from the profile. A small `domain_meta` table stores the topic and
description.

Aggregation queries use SQLite's built-in JSON support, for example:

```sql
SELECT CAST(json_extract(attributes, '$.value') AS REAL)
FROM facts WHERE entity_type = 'metric';
```

**Scale-bounded tradeoff (deliberate).** A JSON `attributes` column is flexible
but `json_extract` cannot use a normal index, so attribute-filtered aggregation
is a table scan. At 100 papers the `facts` table is a few thousand rows and the
scan is irrelevant. This is an explicit, bounded decision. If a corpus ever
grew past roughly a few thousand papers, the migration path is either a SQLite
generated column over `json_extract` with an index on it, or a normalized
`fact_attributes(fact_id, name, value_text, value_num)` table. Neither is built
now; the limit is named so it is a known boundary rather than a surprise.

## 7. Profile-driven extractor and solvers

- **Extractor.** Both self-consistency prompts are built from the profile: the
  topic and description go in the system role, and the JSON schema is generated
  from the entity types and attributes. Extraction output is normalized into
  `facts` rows.
- **Tier 2 (aggregation).** The SQL-generation prompt describes the `facts`
  table and lists the available entity types and attributes from the profile.
- **Tier 8 (quantitative).** The hardcoded target detection is replaced by
  profile lookup: numeric attributes come from the profile, and the question is
  mapped to an `(entity_type, attribute)` pair.
- **Tier 7 (negation).** Absence questions compare the corpus against the
  `canon` table, populated from the profile.
- **Tiers 1, 3, 4, 5, 6.** These mostly query `papers`, `sections`, `refs`,
  and the citation graph. They need an audit pass to swap any direct references
  to the old tables for `facts`, but no structural change.

The loaded profile is carried on `SolverContext` so every solver can introspect
the ontology.

## 8. Answer-level confidence propagation

The FER system scored each extracted fact at 1.0 or 0.5 and each solver emitted
a confidence, but the final answer did not expose what it rested on. In a
general system this matters more, because an induced ontology is inherently
less reliable than a hand-tuned one, so the user needs a trust signal.

This is a first-class requirement, not a future nicety. The composer must:

- collect the confidences of the specific facts an answer is built from,
- emit an answer-level confidence that aggregates them,
- emit a short breakdown the user can read, for example "this answer rests on
  3 facts: 2 high-confidence, 1 low-confidence".

A researcher deciding whether to trust a system answer can then calibrate it.
Confidence-calibrated answers over an induced ontology is itself a clean,
defensible contribution.

## 9. Migration and backward compatibility

FER stays a supported topic, used as the known-good reference domain during
development. A one-time migration script copies the existing
`datasets / metrics / architectures / methodology` rows into the new `facts`
table, so the FER corpus does not need to be re-extracted and no extraction
cost is repaid. A FER profile is written to `data/profiles/fer.json`.

Because migration changes how data is stored but not what the data is, it must
not change any answer. This is verified by the regression checkpoint in
section 11.

## 10. Validation plan

The proof that generalization works is running the full pipeline on a second
topic the system was never tuned for, and comparing the result against the FER
reference on a defined bar that is fixed *before any code is written*.

### 10.1 FER reference baseline

Per-tier accuracy of the current FER system, judge-scored, budget-$5 run,
40 questions, 5 per tier:

| Tier | Accuracy | Tier | Accuracy |
|------|----------|------|----------|
| T1   | 0.26     | T5   | 0.42     |
| T2   | 0.95     | T6   | 0.26     |
| T3   | 0.54     | T7   | 0.44     |
| T4   | 0.70     | T8   | 0.98     |

Overall: **0.569**. The strong tiers are the structured ones (T2 aggregation,
T8 quantitative). The weak tiers are T1 and T6, both 0.26. These numbers are
the reference the generalized system is measured against.

### 10.2 Second-topic procedure

1. Assemble ~40 papers on a new topic.
2. Induce the profile (section 5), review it, freeze it.
3. Extract, build indexes, build the citation graph.
4. Write a gold question set. The FER gold set used 5 questions per tier;
   n = 5 is noisy under a judge (one flipped question moves a tier by 0.20).
   The second-topic gold set uses **8 questions per tier (64 total)** so
   per-tier numbers carry signal. Overall accuracy (n = 64) is the primary
   metric; per-tier is secondary.
5. Run the existing eval harness and judge.

### 10.3 Success metric (fixed before P1)

Generalization is considered successful if, on the second topic:

- **overall accuracy is within 10 percentage points of the FER reference**,
  that is, **>= 0.47**; and
- **T2 and T8 accuracy are each >= 0.80**. These are the structured tiers; if
  the induced ontology supports aggregation and quantitative questions nearly
  as well as the hand-tuned FER schema did, the ontology is sound.

T1 and T6 are tracked but not gated, because they are weak in FER already and
their failures are not generalization failures. Setting this bar now means the
P6 result either clears a pre-committed line or it does not; it cannot be
rationalized after the fact.

### 10.4 Topic sequencing

Validate easy to hard so a failure localizes the boundary.

- **First (P6): EEG-based emotion recognition.** Ontologically distinct from
  FER (different signals, datasets, features) but still empirical with clean
  reported metrics, so it isolates the generalization variable without also
  stress-testing the unstructured-field failure mode (section 11).
- **Later, harder tests:** graph neural networks, or a qualitative
  social-science field, to find where the system stops working.

## 11. Proactive insight surface (stretch, P8)

All 8 tiers are reactive: the system waits for a question. The highest-value
thing a research lab actually wants is the opposite, the system surfacing
observations nobody asked for. Examples:

- "Three papers report contradictory results on the same benchmark and none
  cite each other."
- "This methodology choice appears in 40% of papers but its justification has
  shifted over the years."

This is not a 9th tier. It is a **composition layer over the existing tiers**:
it runs contradiction detection, citation-graph analysis, and temporal analysis
without a prompt and ranks the findings. Framing it as a composition layer
keeps the universal-taxonomy thesis in section 2 intact, since no new question
type is introduced.

It is scoped as a stretch goal (P8) because it depends on the generalized
pipeline being solid first. It is also the strongest possible demo for the lab,
because it shows the system reasoning rather than retrieving.

## 12. Phased roadmap

- **P1.** Domain profile module, schema induction (the prompt, K = 3 consensus,
  merge logic, and review gate of section 5), induction CLI, tests.
  - **P1 acceptance gate (stability check).** Run induction on the FER
    reference corpus 5 times with different seeds. Required: 5/5 runs
    recover the 4 hand-curated FER entity types under the section 10.1
    comparison, AND 5/5 runs produce no structural validation issues and
    no duplicate-name collisions. One run is a point estimate; five is the
    confidence claim. P1 closes only when this gate passes. Note that the
    confirmed-type count can vary substantially across seeds (observed
    range on FER: 2 to 5) while recovery stays stable at 4/4: the
    candidate list catches concepts that did not reach 2-of-3 consensus,
    and the human review step settles the final ontology. The system is
    behaving correctly when confirmed counts move and recovery does not.
- **P2.** EAV schema, migration script from the FER tables, tests.
- **Checkpoint (between P2 and P3).** Re-run the full FER eval on the migrated
  EAV system. See section 11-bis below; this is a hard gate.
- **P3.** Profile-driven extractor.
- **P4.** Profile-driven solvers (Tier 2 and Tier 8 rewrites, audit of the
  rest).
- **P5.** Profile carried through `QAPipeline` and `SolverContext`, router
  examples generalized, answer-level confidence propagation (section 8).
- **P6.** End-to-end validation on EEG-based emotion recognition against the
  section 10.3 success metric.
- **P7.** Documentation: rewrite `ARCHITECTURE.md` and `README.md` around the
  general system, repository naming cleanup.
- **P8 (stretch).** Proactive insight surface (section 11).

### Post-checkpoint is a legitimate ship point

The roadmap is a nine-stage chain, and a solo build against a moving lab
context can stall mid-chain. To guard against ending up with a half-migrated
system that is worse than the frozen FER original, the state right after P2 and
its passing checkpoint is treated as a real, complete artifact, not just an
internal gate: "four hardcoded tables unified into an induced-ontology fact
store, proven not to regress the reference domain." If the project is
redirected after that point, it has shipped something whole. P3 onward improves
on a complete artifact rather than completing a partial one.

### The P2/P3 regression checkpoint

The migration moves data; it must not change answers. Before any
profile-driven code is written, re-run the full 40-question FER eval against
the migrated EAV database and compare per-tier accuracy to the section 10.1
baseline. Gate:

- overall accuracy within 0.03 of 0.569,
- no tier moves by more than 0.20 (one question) without a traced explanation,
- T1 and T6, already the weak tiers, must not regress at all.

If anything regresses, stop and fix before P3. This checkpoint exists so that
when P6 runs, any failure is unambiguously a generalization problem and not a
migration bug left undetected.

## 13. Risks

- **The dominant risk: induction quality depends on how structured the field's
  literature is.** Empirical ML papers report metrics in clean tables and have
  consistent reporting conventions, so extraction is reliable. A theory-heavy
  field, a qualitative social-science field, or a field with inconsistent
  reporting will have few cleanly extractable entities. This does not just
  weaken Tier 8; weak extraction poisons T1, T2, T3, T4, and T8 at once,
  because they all read the fact store. **Honest scope statement:** this system
  targets empirical research fields whose papers report structured, tabular
  results. It is not expected to perform well on predominantly theoretical or
  qualitative literatures, and the P6-and-later validation sequence
  (section 10.4) is designed to find exactly where that boundary is. Naming the
  failure boundary is part of the contribution.
- **Induced ontology too coarse or too fine.** Mitigated by the K = 3 consensus
  rule and the human review gate.
- **Generalization regresses already-weak tiers.** An induced ontology may be
  less precise than the hand-tuned FER schema, so T1 and T6 could get worse.
  The P2/P3 checkpoint isolates migration regressions; the section 10.3 metric
  tracks (without gating) T1 and T6 on the second topic so a regression is at
  least visible.
- **A field has no numeric metrics at all.** The fact store still works; Tier 8
  returns low confidence and the fallback mechanism routes elsewhere. This is
  the mild case; the severe case is the dominant risk above.
- **Sparse citation graph on a small corpus.** Tier 5 already degrades
  gracefully; this is a corpus-size issue, not a generalization issue.
- **Migration drift.** Covered by the P2/P3 checkpoint and by migration tests
  that compare row counts and spot-check values against the old tables.
