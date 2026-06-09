# Tier 2 pre-audit divergence investigation

- Tier: 2
- Type: pre-audit measurement (not the formal audit)
- Previous audit: none (Tier 2 has not been audited)
- Trigger: Tier 2 reads the legacy typed tables while Tier 8 reads the EAV
  `facts` store under `source='profile_extractor'`. Before deciding whether to
  migrate Tier 2 to the EAV store, measure how much the two stores actually
  disagree and in which direction.
- Date: 2026-06-08
- Result: measurement complete; recommendation below for the architectural call

## Scope

This document measures four things and nothing more:

1. Cross-store disagreement on the five Tier 2 eval questions (Q06 to Q10).
2. The category of each disagreement (numeric precision, set-level, aggregation
   or normalization).
3. The direction of each disagreement (which store is more correct against the
   actual papers), with paper-level evidence where a count can be checked.
4. A small LLM-SQL feasibility probe: can the model generate correct EAV SQL.

What this document does NOT do: it does not write the formal Tier 2 audit, does
not change any Tier 2 code, does not modify `TIER2_SYSTEM` or the hand-tuned
SQL, does not run the full eval set, and does not compute new baselines. The
LLM-SQL section is a three-question probe, not an evaluation.

## Background: the two stores

Tier 2 queries the legacy typed tables (`datasets`, `metrics`, `architectures`)
in both its hand-tuned SQL (`src/solvers/tier2.py` lines 66, 70, 74, 148) and
the schema its prompt describes (`TIER2_SYSTEM`). Tier 8 queries `facts WHERE
source='profile_extractor'`. Row counts confirm these are two different
extractions of the same corpus:

- Legacy tables: datasets 387, metrics 860, architectures 304, methodology 1401
  (sum 2952).
- `facts` table: 5118 rows = 2952 `fer_migration` + 2166 `profile_extractor`.
- The `fer_migration` count (2952) equals the legacy sum exactly: it is the
  faithful copy of the legacy extraction. `profile_extractor` (2166) is the new
  extraction Tier 8 reads.

So Tier 2 answers from the old extraction and Tier 8 from the new one. They can
disagree about the same corpus.

## 1. Cross-store comparison (Q06 to Q10)

For each question, the legacy query is the hand-tuned SQL verbatim where one
exists; Q06 and Q10 have no hand-tuned shortcut, so a canonical legacy query is
reconstructed. The EAV query is hand-constructed against `facts` with the
`profile_extractor` source filter.

| Q | Question | Legacy | EAV | Gold |
|---|---|---|---|---|
| Q06 | papers in corpus | 100 | 100 (papers table is shared, not migrated) | 100 |
| Q07 | 5 most-used datasets | CK+ 25, MMI 18, JAFFE 14, RAF-DB 13, AffectNet 13 | CK+ 31, MMI 21, JAFFE 18, AffectNet 17, RAF-DB 13 | CK+ 25, MMI 18, JAFFE 14, RAF-DB 13, AffectNet 13 |
| Q08 | most common metric | accuracy 418; then F1 48, recognition_rate 32 | accuracy 483; then recognition accuracy 51, Fairness (Equal Opportunity) 42 | accuracy 418; then F1 48, recognition_rate 32 |
| Q09 | papers using FER2013 | 12 | 18 | 12 |
| Q10 | architecture family distribution | CNN 95, handcrafted 41, hybrid 27, Convolutional Neural Network 12, RNN 9 | CNN 106, CNN with attention 7, Transformer 5, GAN 5, RNN 4 | CNN, handcrafted, hybrid, convolutional neural network, rnn |

The single most important row is the Gold column: the gold answers for Q07, Q08,
Q09, and Q10 match the legacy extraction, not the EAV one. The gold was written
from the legacy store.

## 2. Disagreement categorization

- Q06: no disagreement. The `papers` table was never migrated; both stores read
  the same table.
- Q07: numeric precision plus a minor rank swap. Same five datasets in both top
  fives, but EAV counts are uniformly higher (CK+ 31 vs 25, MMI 21 vs 18, JAFFE
  18 vs 14, AffectNet 17 vs 13), and AffectNet and RAF-DB swap positions 4 and 5.
- Q08: set-level plus normalization. The headline answer (accuracy is most
  common) agrees. The tail diverges: EAV surfaces "Fairness (Equal Opportunity)"
  that legacy does not, and the two stores normalize names differently
  ("F1" vs "F1-score", "Accuracy" vs "accuracy" casing). Both stores carry
  casing and naming noise.
- Q09: numeric (count). Legacy 12, EAV 18. Checkable at the paper level (Part 3).
- Q10: aggregation and normalization, the hardest case. The two stores use
  different family taxonomies. Legacy has clean top-level families (CNN,
  handcrafted, hybrid, RNN) but splits CNN from "Convolutional Neural Network".
  EAV's `architecture_type` is more granular and free-form, fragmenting CNN
  across "CNN", "CNN with attention mechanism", "CNN with Inception modules",
  and dozens of one-off variants.

## 3. Direction analysis (which store is more correct)

Q09 is the cleanest to verify because it is a count with paper-level evidence.
The EAV store returns 6 papers that legacy does not (legacy returns none that
EAV does not). Reading the `evidence_text` for those 6 facts:

- P062013fcd1: "Mentioned as one of three most popular ITW FER datasets in
  abstract" (a mention, not a use).
- P321328fb88: "FER2013 is a widely used facial expression recognition dataset
  mentioned in the context of" (a mention).
- P36fd9fd9e8: "FER2013 is referenced as a standard dataset for facial
  expression recognition in the field" (a reference).
- P733249e62e: "Each CNN model is initialized randomly and pre-trained on a
  larger dataset provided by the" (ambiguous, evidence truncated, does not
  clearly assert FER2013 use).
- P966893251a: "Referenced in evaluation metrics and benchmarking results in the
  paper" (suggests actual use).
- Pde0c797106: "Table 1 shows FER-2013 with approximately 35,887 subjects, wild
  condition" (a dataset-listing table, likely a survey description, not
  necessarily use).

At least four of the six EAV-extra papers mention or reference FER2013 rather
than use it. For the question "how many papers USE FER2013", the legacy answer
(12) is more correct than the EAV answer (18). The root cause is a data-shape
gap, not raw extractor quality: the legacy `datasets` table has a `role` column
(train, eval, and so on) that distinguishes use from mention, while the EAV
`dataset` facts carry no role or use attribute, so a mention is stored
indistinguishably from a use.

Q07 shows the same recall-versus-precision pattern in milder form: EAV counts
are uniformly higher, consistent with EAV capturing more dataset associations,
some of which are likely mentions rather than uses. The headline ranking is
stable, so the effect is bounded.

Q08 is mixed. EAV surfaces a real additional signal (fairness metrics) that the
legacy extractor missed, which argues for EAV recall, but it also carries more
naming-normalization noise. Neither store is cleanly better.

Q10 favors neither store on cleanliness. Both fragment the architecture
taxonomy. Legacy splits CNN across "CNN" and "Convolutional Neural Network";
EAV fragments it across many free-form `architecture_type` strings. The legacy
top-level families happen to align with the gold, because the gold was written
from legacy.

Summary of direction: legacy is more precise on use-versus-mention (Q09, Q07)
and aligns with gold; EAV has higher recall and surfaces some signal legacy
missed (Q08 fairness) but conflates mention with use and has a more fragmented
architecture taxonomy. The picture is mixed, leaning legacy on precision.

## 4. LLM-SQL feasibility probe (small)

Three Tier 2 questions were given to the model behind a hand-built EAV-schema
prompt (facts table, entity_type values, the attributes JSON, json_extract
syntax, and a required `source='profile_extractor'` filter). The probe uses the
same fast model and temperature 0.0 that the Tier 2 fallback path uses (see the
model configured at `src/solvers/tier2.py:142`). This is a three-sample probe,
not an evaluation.

| Question | Source filter | json_extract | Runs | Verdict |
|---|---|---|---|---|
| 5 most-used datasets | yes | yes | yes (CK+ 31, MMI 21, ...) | pass |
| papers using FER2013 | yes | n/a | yes, returns 10 | partial: safe and runs, but exact-match `name='fer2013'` missed "FER 2013" and "FER-2013" variants |
| architecture family distribution | yes | yes | yes (CNN 106, ...) | pass on syntax and safety; inherits the EAV taxonomy fragmentation |

Verdict: SQL generation against the EAV schema is feasible. All three queries
were valid, safe, and carried the source filter; two of three used json_extract
correctly. The two shortcomings were not generation failures. One was
matching-robustness (the model used exact match instead of the
dash-and-space-normalizing LIKE that the current hand-tuned shortcut uses), and
the other was the model faithfully querying an already-fragmented
`architecture_type` field. The model can write EAV SQL; the blockers live in the
data, not in the generation.

## Cross-cutting findings

1. Gold is anchored to the legacy extraction. Q07, Q08, Q09, and Q10 gold
   answers equal the legacy output. Migrating Tier 2 to EAV would make all four
   register as regressions against the current gold, so migration is not just a
   solver rewrite; it requires re-validating and correcting the Tier 2 gold
   answers through the corrections overlay (Bucket B.1 work).
2. EAV trades precision for recall on dataset use. The `dataset` facts lack a
   role or use attribute, so EAV cannot distinguish "uses FER2013" from
   "mentions FER2013". Legacy could, via its `role` column. This is a data and
   normalization gap that a migration would have to close at the extraction
   layer, not in the solver.
3. EAV's `architecture_type` is more fragmented than legacy's `family`. Clean
   distribution answers (Q10) would need a normalization or canonicalization
   step on top of the EAV field.
4. LLM-SQL generation against EAV is feasible and safe. The model handles the
   schema; this is not a reason to avoid migration.

## Recommendation

The evidence supports treating migration as its own scoped piece of work, not as
a quick rewrite folded into the Tier 2 audit, and in the near term keeping Tier 2
on the legacy tables.

Reasoning. Migration is technically feasible at the SQL layer (Part 4), but it is
not a clean win. It would lower precision on use-versus-mention questions (Q09,
and to a lesser degree Q07), it would inherit a more fragmented architecture
taxonomy (Q10), and it would require re-validating all four legacy-anchored gold
answers (cross-cutting finding 1). The legacy extractor was hand-tuned for FER
and is more precise on exactly the distinctions the Tier 2 questions test, and
the gold reflects that. Keeping Tier 2 on legacy is therefore defensible on
correctness grounds today.

The real cost of keeping legacy is permanent Tier 2 versus Tier 8 data
divergence, which is a genuine consistency concern and should be recorded as an
accepted, documented risk rather than left implicit. If cross-tier consistency
later becomes the priority, migration should be scoped as a piece that does three
things in order: add a use-versus-mention (role) distinction to the EAV dataset
extraction, add an architecture_type canonicalization step, and re-validate the
Tier 2 gold against the new extraction. That is extraction and gold work with a
solver rewrite at the end, not a solver rewrite alone.

Of the three options put before the architectural decision (migrate now, keep
legacy now, investigate first), this investigation was the third. Its finding is
that the evidence points to keep-legacy-now with migration deferred to its own
piece, and that the formal Tier 2 audit should be written against the legacy
store with the cross-store divergence documented as a known, accepted risk.

The decision is the reviewer's to make with this evidence in hand. The formal
Tier 2 audit follows the decision.
