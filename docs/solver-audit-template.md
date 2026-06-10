# Solver audit template

> **Template version: 5.** Adds Section 7 (LLM-generated SQL quality), the
> first template section for a solver whose SQL is model-generated rather
> than authored. Tier 2 is the trigger: its fallback path generates SQL via
> a model call, so the v4 assumption in Section 1 ("paste the exact SQL the
> solver runs") does not hold for the generated branch. v5 also clarifies
> that Section 2's facts-table equivalent is written for divergence
> measurement and migration-readiness, not necessarily as the implementation
> target: a tier may, on evidence, deliberately stay on the legacy store, in
> which case Section 2's output is recorded as cross-store divergence rather
> than as the query to ship. See
> `docs/audits/tier2-pre-audit-divergence-investigation.md` for the worked
> divergence measurement and `data/cross_store_divergence.json` for the
> tracked artifact.
>
> Prior versions:
>
> - v4 (after Tier 8 iteration 3): refines Bucket B in Section 6c into B.1
>   (stale gold, record a correction) and B.2 (extraction-layer fix, gold
>   was right). The original Bucket B bundled them together, but the
>   recommended action differs. Tier 8 Q36's recovery is the canonical B.2
>   case: gold right at 137.6M, iter-2 wrong at 275.2M from a merge-key bug,
>   fixed at the extraction layer (dedup), iter-3 recovered cleanly. See
>   `docs/audits/tier8-audit-iter3.md`.
>
> - v3 (Piece 1 of the discipline updates): adds Section 6
>   (post-implementation eval verification with a staleness-
>   bucketing protocol for failing questions, plus a per-paper
>   coverage invariant folded in from v2's reframing). See
>   `docs/audits/tier8-audit-iter3.md` (the first worked example
>   of Section 6, also the audit that surfaced the v4 refinement).
>
> - v2 (after Tier 8 iteration 2): (a) Gate 1 numeric-coverage threshold
>   now distinguishes sparse-attribute from dense-attribute cases, since
>   attributes the literature itself rarely reports cannot be held to
>   the same threshold as attributes that should appear on every row;
>   (b) per-paper coverage invariant reframed away from "= 100 distinct
>   paper_ids" toward "every paper either has facts or returned cleanly
>   empty without parse errors", which is the property the original
>   invariant was really trying to test. See
>   `docs/audits/tier8-audit-iter2.md`.

Every solver rewrite during P4 is preceded by a written audit that follows this
shape. Implementation never starts on a failing audit; the failure is fixed at
the data layer first, then the audit reruns. See the audit-before-rewrite
sub-discipline in RFC section 12.

## When to run an audit

- Before rewriting any tier solver to read from the EAV `facts` table via the
  reviewed domain profile.
- Before re-running a solver's implementation if the profile schema has been
  augmented (a profile change can invalidate the previous audit).

## Audit deliverable

A single document with the five sections below. Filename convention:
`docs/audits/tier<N>-audit-<iteration>.md` (the iteration number lets
re-audits after a fix sit alongside the original for diff inspection).

Every audit (including iteration 1) carries a header block at the top:

```
- Tier: <number>
- Iteration: <n>
- Previous audit: <path or "none" for iteration 1>
- Trigger: <one line, e.g. "first audit before P4 Tier 8 implementation"
            or "re-audit after params_millions profile augmentation">
- Result: <pass / fail>
```

The `Previous audit` field is what makes the audit chain readable later.
An iteration-2 audit is self-contained (a reader does not need the
iteration-1 doc to understand it) but the link back tells the story of
what changed between audits. The same pattern as RFCs that cite prior
versions. Six months from now, when someone reads the Tier 4 audit and
wants to know why this audit format exists, the chain back to Tier 8
iteration 1 tells them.

### 1. Current SQL, verbatim

Paste the exact SQL the existing solver runs against the legacy typed tables.
Do not paraphrase. If queries are constructed dynamically, paste the
construction logic too so the actual query shape is visible. Cite by file
path and line range so the source is reproducible.

Each branch of the solver gets its own labelled block. Branches that hit
tables unaffected by the EAV migration (typically `papers`, `refs`,
`sections`) are noted as out of scope and not rewritten.

**Note for generated-SQL solvers.** When a branch generates SQL through a
model call rather than running authored SQL, there is no single query to paste.
Paste the system prompt and the construction logic instead, and state that the
exact SQL is non-deterministic and is evaluated in Section 7 rather than pinned
here. The hand-tuned shortcut queries are still pasted verbatim.

### 2. Equivalent facts-table queries, with real output

For each in-scope branch:

- Write the query against `facts` filtered to `source='profile_extractor'`,
  using `entity_type` from the reviewed profile and `json_extract` on the
  `attributes` JSON for per-attribute access.
- Run it on the actual database.
- Show 10-15 rows of sample output.
- If the output is empty or sparse, the audit has surfaced a blocker;
  surface that here rather than in section 4.

The point of running the query is to confirm that the data supports the
query, not just that the query is writable.

**Note when the tier is staying on the legacy store by decision.** If a prior
investigation has established that the tier will deliberately stay on the
legacy tables, Section 2 is run as a divergence measurement rather than as the
implementation target. Its output is recorded in `data/cross_store_divergence.json`
(which store is more correct per question, and the extraction-layer gap that
drives each disagreement), not adopted as the query to ship. The Tier 2
pre-audit investigation is the worked example.

### 3. Sign-off criteria check

A table with four required criteria. Each row is pass or fail against an
explicit threshold. Implementation proceeds only when every row passes.

| Criterion | Threshold | Result |
|---|---|---|
| Numeric / target-attribute coverage (see calibration note) | calibrated per attribute class | pass / fail |
| Numeric coercion works on real data | 100% of present values coerce cleanly via `CAST AS REAL` | pass / fail |
| Compound queries executable in reasonable nesting | ≤ 4 nested `json_extract` calls per query | pass / fail |
| Non-empty output on sample eval-set questions | ≥ 3 of the tier's questions in `data/eval_set.json` produce non-empty queries | pass / fail |

Tiers may add tier-specific criteria (e.g., Tier 5 might require a citation
graph property; Tier 7 might require a canon-membership check). Tier-
specific additions stack on top of the four required ones; they do not
replace them.

**Calibration note on the coverage criterion.** Attribute coverage is two
different problems depending on whether the attribute should be on every
row or is sparse in the source literature. Pick the calibration mode that
matches the attribute, and state which mode you picked in the audit:

- **Dense attribute** (should appear on every row). Examples: the `dataset`
  attribute on a metric fact (every metric is measured on a dataset), the
  `value` attribute on a metric fact (every metric has a value),
  `paper_id` on any fact (every fact comes from a paper). Flat threshold
  applies: ≥ 70% (or 90% if the audit's tier demands it).

- **Sparse attribute** (sparse in the literature itself, regardless of
  extractor quality). Examples: `params_millions` on an architecture
  (papers often skip the parameter count), `citation_count` on a paper
  before it accrues citations. For sparse attributes, the flat threshold
  is aspirational and almost always fails on real data. The correct
  threshold is **"beats the legacy extractor's baseline coverage by ≥1
  percentage point"**. If the profile-driven extractor surfaces more
  signal than the legacy extractor did on the same corpus, the rule is
  working; the data ceiling is the literature, not the extractor.

The Tier 8 iteration 2 audit triggered this distinction. `params_millions`
coverage came in at 11.4%, against an aspirational 30% threshold, but the
legacy baseline was 8.6%. Treating 11.4% as a fail led to "do not proceed"
on a metric that was actually an improvement. Recalibrating to the
beats-legacy rule for sparse attributes correctly read the result as
"rule firing, improvement landed, proceed."

Do not use the beats-legacy rule for attributes that should be on every
row. A 70% coverage rate on a dense attribute is a real extraction problem
even if the legacy extractor was at 60%; the data is the ceiling on a
sparse attribute, but the extractor is the ceiling on a dense one.

### 4. Gaps, categorized

Three classes. Be explicit about which class each gap falls into; the
class drives the fix.

- **Data gaps.** The attribute the solver needs is missing from the
  profile entirely, or is null on most rows. Fix: augment the profile
  with the missing attribute, re-extract, re-audit. The same fix the
  P3 `evaluation_metric` value gap and the early-P4
  `neural_network_architecture` params_millions gap both used.

- **Normalization gaps.** The attribute is present but in a shape the
  solver cannot use directly: free-form prose where a structured value
  is needed, a string where a number is needed, or a name variant the
  solver's filter pattern misses. Fix: tighten the prompt to elicit the
  needed shape, or post-process the attribute before storing.

- **Expressive gaps.** The EAV+JSON shape genuinely cannot express what
  the typed table expressed cleanly. This is the most important class
  to surface because it requires a design conversation, not a tactical
  fix. Examples that would count: a query that needs more than 4
  nested `json_extract` calls; a join across entity types that has no
  clean text-key equivalent; an index the solver depends on that the
  EAV layout cannot provide.

Each gap entry includes the affected branch, a one-line description, the
class, the proposed fix, and the cost or risk of the fix.

### 5. Sign-off

Either:

- **Pass.** All four required criteria (plus any tier-specific ones) pass.
  Implementation can proceed. State the implementation scope explicitly
  so the post-implementation regression test knows what to compare
  against.

- **Fail.** State which criteria failed and why. State the recommended
  fix, the expected re-audit threshold (e.g., "params_millions coverage
  on neural_network_architecture rows ≥ 30%", matching or beating the
  legacy baseline), and the cost of the fix in API spend, time, and
  any code changes the fix requires beyond the profile.

A failing audit never recommends "proceed with caveats." Either the gate
clears or it does not. The discipline of an explicit gate is what makes
the audit useful; soft-passing it would turn the audit into description.

### 6. Post-implementation eval verification

Required whenever Section 5 has signed off and the solver has actually
been written. The point of Section 6 is to catch the failure modes that
audit-time data inspection cannot catch: shifts in answer text the
judge scores differently, score regressions caused by stale gold
answers rather than by the new solver being wrong, and cases where the
new solver and the legacy data simply disagree at the conceptual level.

#### 6a. Eval run and score recording

Run the FER eval (or the active corpus's eval) against the new solver
at the same budget tier as the baseline. Record:

- Per-tier scores before and after the cutover, on every tier (not
  only the tier the audit targets, so cross-tier side effects show up)
- Per-question scores for the audit's tier, with judge reasoning
- Total cost of the run and which questions hit cache vs ran fresh
- The post-extraction state of the profile_extractor source, framed as
  the per-paper coverage invariant: every paper in the corpus either
  has at least one extracted fact OR returned cleanly empty without
  parse errors. Distinguish those two cases in the count. The
  cleanly-empty case is correct behavior when a paper does not fit
  the profile schema (cognitive science papers in a corpus induced
  from empirical ML papers will correctly return empty under that
  profile). Counting raw distinct paper IDs would conflate cleanly-
  empty with parse-failed and produce a check that fires on a finding
  rather than on a defect.

#### 6b. Staleness verification trigger

If the audit's tier score drops by **0.20 or more** below its
committed baseline (one question worth of motion at n=5; matches the
noise floor documented in the RFC P2/P3 checkpoint section), Section
6c is mandatory for every failing question on that tier. If the score
moves by less than 0.20 in either direction, Section 6c is optional;
the audit can note "no staleness verification needed, drop within
noise floor" and move on.

A score *improvement* is also worth bucketing if it crosses the same
0.20 threshold, because an unexplained jump often signals stale gold
answers anchored to a previous extraction bug that the new solver
happens to dodge. The protocol applies symmetrically: a question that
went from 0.00 to 1.00 after a dedup fix gets bucketed (typically as
B.2 below, validating that the iter-N regression was an extraction-
layer issue and the iter-N+1 fix closed it). Documenting recovery
cases alongside still-failing ones makes the audit the canonical
record of which problems the fix actually closed.

#### 6c. Bucket diagnosis (four classes: A, B.1, B.2, C)

Each question scoring outside the noise floor gets exactly one
bucket. Criteria are evaluated top-to-bottom; first match wins.

**Bucket A: solver-layer bug (gold right, dispatch or aggregation
or filter logic in the solver is wrong).**
The auditor reads the gold answer, the new system answer with its
evidence quotes, and the actual papers cited. The gold answer is
consistent with what the papers say. The new system answer disagrees,
and the disagreement traces to solver-layer logic: dispatch routes
the wrong way, an aggregation operates on the wrong set, a filter
pattern matches rows it should not. The extraction layer is fine;
the data is correct; the solver mishandles it. Recommended action:
fix the solver. Diagnosis and fix stay in separate commits.

  The Q37 CNN filter side issue from Tier 8 iteration 3 is the
  canonical Bucket A finding: the underlying data is right (16 of 17
  CNN architectures are correctly extracted with verbatim paper
  evidence), but the solver's `_detect_arch_filter` returns `%cnn%`
  as a LIKE pattern that matches "Transformer with CNN feature
  fusion" by substring, wrongly admitting one hybrid transformer
  into the CNN aggregate. Pure solver logic; pure separate-commit
  fix.

**Bucket B.1: stale gold (gold anchored to legacy extraction
artifact, gold needs correcting).**
The new system answer is consistent with what the papers say. The
gold answer is consistent with the legacy extractor's output but
inconsistent with what the papers actually report. Common causes:
legacy extractor missed entries the profile extractor surfaces (the
gold under-counts), legacy extractor double-counted entries the new
extractor correctly dedups (the gold over-counts), legacy extracted
lower-quality numbers, or legacy pulled facts from a paper whose
content does not fit the schema (the new extractor correctly returns
empty for that paper, so the gold's "facts from this paper" answer
is now stale). The data layer is right; the gold is wrong.
Recommended action: record the correction in
`data/eval_set_corrections.json` with the question id, the corrected
expected answer, the rationale, the audit doc that found it, and
the date. The original `data/eval_set.json` is the submitted-artifact
historical record and is immutable; corrections always go through
the overlay.

  Tier 8 iteration 3's Q40 (max params) is the canonical Bucket B.1
  finding: the gold cites 100M from a paper whose extracted facts
  contain no parameter counts in either source; the profile correctly
  surfaces 134.3M from a different paper with verbatim evidence.
  Gold is stale, profile is right, fix is to update the gold.

**Bucket B.2: extraction-layer fix (gold was right, current system
output is wrong because of an extraction-layer artifact that needs
fixing in the data layer, not in the gold).**
The new system answer disagrees with the gold and with what the
papers say. The cause is not solver logic (Bucket A) and not stale
gold (B.1); it is an extraction artifact like uncollapsed duplicates,
missing required attribute, prompt truncation, or a similar data
layer issue. The fix lives at extraction or in the data layer.
Recommended action: fix the extraction layer. Gold stays. Diagnosis
and fix stay in separate commits (same separation-of-concerns rule
as Bucket A).

  Tier 8 iteration 2's Q36 was the canonical B.2 case retrospectively:
  iter-2 returned 275.2M against a gold of 137.6M because ViT and
  VTFF were emitted twice per paper under acronym and expansion
  forms; the legacy gold was right; the fix was at the extraction
  layer (the `_canonical_name_part` dedup in the merge key); iter-3
  recovered cleanly. When recovery happens before the audit is
  written, B.2 is the retrospective bucket and the recommended
  action is "none, already closed in the named commit."

**Bucket C: genuinely ambiguous.**
The auditor cannot determine within a small effort budget (roughly
ten minutes per question) which of A or B applies. Common causes:
the papers themselves are ambiguous about the answer (e.g.,
parameter counts reported inconsistently across sections), the
question itself is ill-formed in retrospect, or verifying the answer
requires reading more of the paper than the section budget surfaces.
Recommended action: escalate as a finding. One or two ambiguous
questions per tier is acceptable; a phase-wide pattern triggers a
gold-set review as a separate piece of P4 work.

Render the diagnosis as a table in the audit doc:

| Question id | Tier score (was -> now) | Bucket | Evidence summary | Recommended action |
|---|---|---|---|---|
| Q36 | 0.00 -> 1.00 | B.2 (retrospective) | (recovery after dedup fix; the named commit closed it) | none |
| Q37 | 0.10 -> 0.10 | B.1 + A (side) | (gold under-counts; one solver filter side issue) | record correction; track filter fix |
| Q40 | 0.00 -> 0.10 | B.1 | (gold is unverifiable; profile surfaces real value) | record correction |

Recovery cases (questions that went from failing to passing across
the same cycle) get the same table with their own bucket attribution.
This validates the protocol retrospectively and produces the canonical
record of what the fix closed.

#### 6d. The corrections overlay file (data/eval_set_corrections.json)

When Bucket B.1 applies and the recommended action is to update
gold, the correction lands in `data/eval_set_corrections.json` as a
list entry. (Bucket B.2 does not produce a correction file entry,
because the fix is at the extraction layer and the gold stays.)
Required schema per entry:

```json
{
  "question_id": "Q36",
  "corrected_gold": "<new gold answer text>",
  "rationale": "<one paragraph on why the original was stale>",
  "audit_doc": "docs/audits/tier8-audit-iter3.md",
  "added_at": "<ISO date>"
}
```

Operational rules:

- The `audit_doc` field is required and must point to an existing
  file. The eval runner refuses to load corrections whose `audit_doc`
  is missing or does not exist. This forces the audit trail and
  protects against silent gold rewrites.
- Editing `data/eval_set.json` in place is forbidden under this
  protocol. All corrections route through the overlay.
- The eval runner loads corrections at startup, applies them in
  memory, and prints which corrections are active so the auditor sees
  what is overriding.

The loader is not implemented at the time this section is written.
It lands when the first stale-gold correction needs to ship, with a
test that asserts the hard-fail behavior on a missing audit_doc.

### 7. LLM-generated SQL quality

Required for any tier whose solver generates SQL through a model call rather
than running authored SQL. Tier 2's fallback path is the first such case: a
model translates the question into SQL against the schema described in the
solver's system prompt. Section 1 cannot pin "the SQL the solver runs" for this
branch because it is generated per question and is non-deterministic, so its
quality is evaluated here instead. Four sub-checks, each with an explicit
threshold, same pass/fail discipline as Section 3.

#### 7a. Prompt-schema fidelity

Read the solver's system prompt against the live schema it actually queries.
Every table and column named in the prompt must exist and must be one the
solver queries; there must be no phantom columns and no tables the solver does
not use. For a tier staying on the legacy store, this checks the prompt against
the legacy typed-table columns; for a migrated tier, against the facts EAV
shape. Threshold: full correspondence, pass or fail.

#### 7b. Generated-SQL correctness versus intent

For a fixed probe set of questions, sample the generated SQL and check that it
targets the right table, the right filter, and the right aggregate for the
question's intent, and that it executes without error. Because generation is
probabilistic, the threshold is a hit rate over the probe set, not a single
pass: at least N-1 of N probe questions produce SQL that is correct against
intent. This is the generated-SQL analogue of the v4 compound-expressiveness
criterion: the question shifts from "can a human author this" to "can the model
reliably generate it".

#### 7c. Generation determinism

For each probe question, run the generation N=5 times at temperature 0.0 and
collect the 5 SQL strings and the 5 result sets.

Gate: all 5 result sets must be identical, per question. Result stability is
the user-visible correctness property, and that is what the gate pins. Pass or
fail.

Diagnostic (does not affect the gate): if the 5 SQL strings are not identical
even though the results match, record the variance under a "SQL variance
observed" note for that question. State which question produced variance, how
many distinct SQL strings emerged, and a brief description (whitespace, alias
differences, column order, and so on). Differing SQL for the same question can
signal semantic instability that might surface on a slightly different
question, or it might be harmless cosmetic variance. Logging preserves that
diagnostic signal without failing the gate on cosmetic differences.

This mirrors the Piece 4 bidirectional pattern: the gate pins one direction
strictly (results identical across runs), and the diagnostic captures
information in the other direction (SQL varies while results do not) without
polluting the gate.

#### 7d. SQL safety under generation

Across the entire probe set and every run, 100% of generated SQL must pass the
solver's safety filter (no INSERT, UPDATE, DELETE, DROP, ALTER, CREATE, ATTACH,
or PRAGMA, and no multi-statement). This is a safety gate with zero tolerance,
evaluated separately from 7c so that result stability and safety stay distinct
concerns.

A worked instance of a 7b and 7d style probe is the pre-audit investigation's
Part 4 (`docs/audits/tier2-pre-audit-divergence-investigation.md`): three
questions, all of which generated valid, safe, correctly filtered SQL. That was
a three-sample probe; the formal audit runs the full N.

## Re-audit after a fix

When a gap is closed (profile augmented, re-extracted, etc.), the re-audit
reuses the same template. It does not start from scratch. The point of
keeping iteration numbers in the filename is to make the before/after diff
inspectable: which numbers moved, which gaps closed, which (if any)
remain.

A clean re-audit produces a one-line summary at the top: "Re-audit after
{fix description}. Criteria 1-4: pass / pass / pass / pass. Implementation
green." Anything more verbose than that is a sign the re-audit itself
needs more work.
