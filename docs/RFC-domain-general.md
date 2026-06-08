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

**Measurement-bearing entity rule (added after P3 parity work).** The
four-part rubric does not directly require that an entity type representing
a measurement, evaluation, or quantitative result must capture both the
measured value and the context in which it was measured. The original FER
induction missed this: it proposed `evaluation_metric` with `metric_name`
and `metric_type` attributes but neither a `value` nor a `dataset`. A
reasonable read of the rubric let the model describe what a metric *is*
called without describing what it *measures*. The result was an entity
type that satisfied criteria 1-4 in isolation but could not answer Tier 8
(quantitative) questions because the numbers were not in the fact store.

The rule, to be enforced both in the induction prompt and in the human
review gate:

> For any proposed entity type that represents a measurement, an
> evaluation, a result, a score, or any quantitative observation, the
> attribute set MUST include (a) the measured value as a number-typed
> attribute, and (b) the context in which the measurement was taken,
> typically a text attribute storing the normalized name of the entity
> the measurement applies to (for example, the dataset name for a
> metric value). The review gate flags any measurement-like entity
> type that does not satisfy this.
>
> Entity types that represent design choices, descriptive categories,
> identifiers, or qualitative attributes are explicitly EXEMPT. A
> `methodology_choice` entity capturing data-augmentation decisions
> does not have a measured value, and forcing one onto it would
> manufacture nonsense. The rule applies to measurements, not to
> categorical metadata.

The context attribute is stored as text, not as a foreign-key reference,
because the EAV design is deliberately non-relational. Query-time joins
across entities happen at the solver layer by normalized name; the
extractor's job is to record what the paper says.

The lesson generalizes: induction will produce schemas that capture
*identity* attributes more reliably than *measurement* attributes, because
identity is what the rubric's Recurrence and Atomicity criteria most
naturally reward. Measurement-bearing entities need an explicit rule.

**Case study: the rule has fired twice on FER, both times correctly.**
The rule has been invoked twice during development. The first invocation
added `value`, `dataset`, and `conditions` to `evaluation_metric` after
the P3 parity audit found Tier 8 numerics missing from the fact store.
The second invocation added `params_millions` to
`neural_network_architecture` after the early-P4 Tier 8 audit found the
parameter-count attribute missing on the architecture entity. In both
cases the original induction proposed only identity attributes
(metric_name and metric_type; architecture_type, key_components,
key_innovation, etc.) without the quantitative attribute the same entity
class needed. In both cases the human review approved the schema before
this rule existed. In both cases the audit at the next layer caught the
omission and pushed a fix back into the profile.

Two independent firings is evidence that the rule generalizes within the
same domain. It also surfaces a real weakness in the original review gate
in section 5.5: the gate is descriptive ("the human reviewer checks the
schema") rather than enforcing. A reviewer working without the rule in
hand would not have caught either omission. The reviewer with the rule
in a checklist might. A `validate_profile` function that mechanically
flags measurement-vocabulary entity types (names or descriptions
containing words like *metric, score, result, evaluation, measurement,
performance, accuracy, error rate, count, total, parameter count, size*)
without both a numeric-typed attribute and a context anchor attribute
would catch the omission at induction time, before the review step ever
runs. The flag is a warning to surface for the reviewer, not a hard
rejection: a real qualitative entity type can still pass review with an
override. Future enhancement, deferred until P6 or the third domain
audit, whichever comes first. Tier 8 implementation is the current
critical path.

**Empty extraction on out-of-schema papers is correct, not a failure.**
A related finding from the iter-2 Tier 8 audit. Four of the 100 FER
corpus papers (one cognitive-science paper, one cognitive-architecture
paper, one book-chapter index, and one preprint draft with no
extractable ML content) returned valid JSON with empty entity lists when
extracted under the FER profile. The legacy extractor pulled methodology
facts from three of them because its schema treated methodology as a
catch-all. The induced profile has no `methodology` entity type, and
those papers do not contain `dataset`, `evaluation_metric`,
`neural_network_architecture`, `feature_extraction_method`, or
`action_unit` instances. The empty return is the correct response of the
profile-driven extractor to a paper that does not fit the schema. A
future generalized system pointed at a mixed corpus (empirical and
theoretical papers, ML and cognitive science) should be evaluated with
this in mind: an extractor that hallucinates entities from a theoretical
paper to avoid an empty return is worse than one that correctly returns
empty.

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

### 8.1 The confidence floor and limited-evidence response (Piece 4)

Piece 4 wired a confidence floor into the pipeline. An in-scope question whose
best solver confidence falls strictly below 0.4 no longer gets a narrative
answer synthesized over thin evidence; it gets a structured limited-evidence
response instead. This is a third response mode alongside the full answer and
the out-of-scope refusal. Three findings from wiring it are recorded here.

**a. Known limitations: two gold eval questions trip the floor (both Tier 6).**
The 40-question gold eval set was expected to clear the floor everywhere. Two
questions do not, and both are Tier 6 issues rather than Piece 4 issues:

- Q28 (gold T6, routed T6): Tier 6's empty-multi-hop fallback returns 0.30, so
  the floor correctly catches thin retrieval. Before the floor, that 0.30
  result reached the composer and produced a thin narrative that looked like an
  answer.
- Q30 (gold T6, routed T8): the router misclassifies this multi-constraint
  question as a Tier 8 quantitative question. Tier 8's unrecognized-attribute
  branch returns 0.30, which replaced the pre-Commit-2 "Total papers in corpus:
  N" at 0.95, a silently confidently-wrong answer. The floor caught what was
  previously hidden behind a fabricated count.

Both are tracked in `data/known_limited_evidence_questions.json` with their
reasons and the audit that will address them. The Tier 6 audit will pull these
forward: Q28 needs a review of the empty-multi-hop fallback at `tier6.py`, and
Q30 needs a router-prompt refinement for the multi-constraint pattern. Neither
was fixed in Piece 4, whose scope was the pipeline wiring, not solver or router
work.

**b. Empirical verification discipline: the bidirectional invariant.** The
eval-regression test pins the floor behavior in both directions. It asserts that
exactly the allowlisted questions trip, no more and no less. A question outside
the allowlist tripping is a new finding to investigate. An allowlisted question
no longer tripping means a solver was improved without removing the stale
allowlist entry, which the test surfaces so the allowlist cannot rot. This is
stronger than a one-directional "at least N pass" threshold and is the
recommended pattern for future tier audits.

**c. Test infrastructure: the OpenMP duplicate-runtime segfault.** Running all
40 eval questions in one process segfaulted on macOS. torch, faiss, and sklearn
each link a libomp, and loading more than one copy faults under inference load.
The fault site was `torch.nn.functional.layer_norm` during embedding, not faiss
search. The fix is an environment guard in `tests/conftest.py`, applied before
torch imports: `OMP_NUM_THREADS=1`, `KMP_DUPLICATE_LIB_OK=TRUE`,
`OPENBLAS_NUM_THREADS=1`. This is recorded so the root cause is not
re-investigated when a future tier audit runs the same many-questions-in-one-
process pattern.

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
  - **Audit-before-rewrite sub-discipline.** Each solver rewrite is
    preceded by a written audit with explicit sign-off criteria.
    Implementation proceeds only when all criteria pass. The audit
    pastes the verbatim current SQL from the typed-table solver,
    expresses each query against the EAV facts table using the
    reviewed profile, runs the new query on real data and shows a
    sample of its output, and categorizes any gaps as data (missing
    attribute), normalization (attribute present but unusable shape),
    or expressive (the EAV+JSON shape cannot express what the typed
    table expressed cleanly). Pass criteria include numeric coverage
    thresholds, compound-query nesting limits, and non-empty output
    on a fixed number of eval-set questions. Implementation never
    starts on a failing audit; the failure is fixed at the data
    layer first, then the audit reruns. The Tier 8 audit caught two
    such failures before any solver code was written and pushed the
    fixes back into the profile (the metric `value` augmentation in
    P3 and the architecture `params_millions` augmentation early in
    P4). The pattern is the same empirical-checkpoint discipline
    used at every previous phase boundary; P4 does not skip it just
    because the phase is "solver rewrites" rather than "data layer
    changes."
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

The migration moves data; it must not change the system's factual conclusions.
Before any profile-driven code is written, re-run the full 40-question FER
eval against the migrated EAV database and compare to the section 10.1
baseline.

**Original criterion (P2 design) and why it was replaced.** The first draft of
this gate read: "no tier moves by more than 0.20 (one question) without a
traced explanation, and T1 and T6 must not regress at all." That criterion
treated per-question score stability as testable directly. In practice it is
not. The reason was found empirically during the actual P2 checkpoint run:

- Re-judging the same baseline system answers five times in a row produced
  identical scores for every question tested (Q03, Q12, Q29, Q35: range 0.00
  on three of four, 0.10 on one). The judge is essentially deterministic at
  temperature 0 when the inputs are identical. So judge variance is not the
  source of per-question motion.
- The motion was traced to the system answers themselves drifting slightly
  between the May-6 reference run and the post-P2 run, even though the
  migration touched only schema (new tables, no solver code change). The
  upstream change was a numpy version pin (2.x to 1.26.4) made between the
  two runs. Different numpy/BLAS builds produce small floating-point
  differences in embedding vectors, which can re-order FAISS retrieval and
  cause the composer to write the same conclusion in different prose. On
  Q29 the prose moved and the judge scored the new prose 0.30 lower; on Q35
  the new retrieval surfaced data the original run could not find, turning
  a non-answer ("I cannot retrieve...") into a correct year-coverage answer
  worth +0.40.
- At n=5 per tier, one question worth of motion is 0.20 of the tier score.
  The original gate flagged any single-question shift, but at this sample
  size single-question shifts include genuine improvements (Q35), not just
  regressions. This is the structural problem: **a per-tier gate that
  triggers on any 0.20 move triggers on improvements too**. Q35 went from
  a non-answer to a correct one and would have failed the gate by +0.40,
  identically to a 0.40 regression. A criterion that flags improvements
  as failures is not just poorly calibrated, it is testing the wrong
  thing: it tests for prose stability, not for factual stability. Any
  upstream change that improves retrieval will trip it.

**Replacement criterion.** Hold the aggregate fixed, allow per-tier
single-question motion, require per-question regressions to be either
explained or reproduced under matched-numpy/matched-cache conditions before
they count as real:

- overall accuracy within **0.02** of 0.569 on the 40-question set
  (empirically observed: 0.571, delta +0.002),
- any per-tier delta larger than 0.20 must be attributed to specific
  questions, and those questions must be inspected to confirm the answer
  change is factual (not just prose) before the run is flagged,
- T1 and T6, already the weak tiers, are tracked separately and a
  *factual* regression on either is a stop-and-fix.

**P2 checkpoint result.** Overall 0.571 vs 0.569 baseline (delta +0.002).
Two per-question movers: Q29 T6 (-0.30, prose-only, same paper IDs and
factual conclusion) and Q35 T7 (+0.40, real improvement from non-answer to
correct answer). T6 moved by -0.08, T7 by +0.08. Net aggregate stable. Gate
passes.

**Operational lesson, captured for later.** P2 was supposed to be a pure
no-op on the QA path. It was not, because the numpy version pin (2.x to
1.26.4) committed between the baseline run and the migration run produced
different floating-point results in the embedding step, which shifted FAISS
retrieval order on a few questions. Treat any dependency bump that touches
numpy, FAISS, the embedding model, or the model client as something that
can change system outputs. Re-run the FER eval after any such bump and
attach the new aggregate to the change.

### Post-P4 regression test (specified now, run after P4)

P4 rewrites Tier 2 and Tier 8 solvers to read from the EAV store via the
profile. That is the first code change that can move *factual* answers, not
just prose. The regression test for P4 is specified now so the criterion
is fixed before the code is written:

- Sample size: **8 questions per tier, 64 total**, matching the section 10.2
  second-topic plan. At n=8 a single question worth of motion is 0.125 of
  the tier score, so per-tier numbers carry resolvable signal.
- Aggregate gate: **overall within 0.02** of the baseline run on the same
  64-question set.
- Per-tier gate: **no tier moves by more than 0.25** (two questions at
  n=8). T2 and T8 must each stay >= 0.80, matching the second-topic bar
  in section 10.3.
- If a per-question regression is observed, it must be re-run with the
  judge cache cleared and the numpy version pinned to whatever it was
  at the baseline run. Only motion that survives both controls counts as
  a real regression.

This checkpoint exists so that when P6 runs, any failure is unambiguously
a generalization problem and not a migration or solver-rewrite bug left
undetected.

**Caveat on what the migration data represents.** The P3 parity work
turned up that the migrated rows are not a clean ground truth for the
profile extractor to be measured against. Two examples found by spot
check on the architecture entity type: the legacy extractor occasionally
emitted multiple rows for the same architecture under paraphrased names
in a single paper ("CNN with LSTM" and "CNN and LSTM" both extracted
from the same paper), and it tended to flatten named systems into their
constituent techniques (extracting "CNN", "LSTM", "HOG" instead of
"EMERSK posture module"). Neither is a bug introduced by the migration;
both are pre-existing extraction-quality issues in the original FER
build that the migration faithfully copied. Some divergence between
sources at the P3 parity gate, and at any future regression check that
compares against the migrated data, reflects the profile extractor
producing cleaner output rather than producing wrong output. Future
regression criteria should keep this in mind: a per-paper instance
count gap is not by itself evidence that the profile side is missing
something.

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
