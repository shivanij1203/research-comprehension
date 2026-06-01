# Tier 8 audit, iteration 1

- Tier: 8 (quantitative computation)
- Iteration: 1
- Previous audit: none
- Trigger: first audit before P4 Tier 8 implementation
- Result: **fail**, recommend profile augmentation and re-audit

## 1. Current SQL, verbatim

Source: `src/solvers/tier8.py`. Four branches read the legacy typed tables.
The other two branches (`citation_count`, default `papers count`) hit the
`papers` table, which is unaffected by the EAV migration, so they stay
authoritative and are out of scope here.

**Branch A, correlation, `src/solvers/tier8.py:87-109`:**
```sql
SELECT p.id,
       (SELECT COUNT(*) FROM datasets WHERE paper_id = p.id) AS n_ds,
       (SELECT AVG(value) FROM metrics WHERE paper_id = p.id
        AND metric_name LIKE '%accur%') AS avg_acc
FROM papers p
```

**Branch B, params_millions, `src/solvers/tier8.py:111-131`:**
```sql
SELECT params_millions FROM architectures WHERE params_millions IS NOT NULL
-- optional: AND LOWER(family) LIKE ?   -- pattern from _detect_arch_filter
```

**Branch C, metric_value, `src/solvers/tier8.py:133-146`:**
```sql
SELECT value FROM metrics WHERE value IS NOT NULL
```

**Branch D, datasets per paper, `src/solvers/tier8.py:160-171`:**
```sql
SELECT paper_id, COUNT(*) FROM datasets GROUP BY paper_id
```

## 2. Equivalent facts-table queries, with real output

**Branch C, profile-driven:**
```sql
SELECT CAST(json_extract(attributes, '$.value') AS REAL) FROM facts
WHERE source = 'profile_extractor'
  AND entity_type = 'evaluation_metric'
  AND json_extract(attributes, '$.value') IS NOT NULL
```
Returns 705 rows on the post-P3 data. Sample values: 95.17, 97.35, 97.3,
88.0, 73.23, 84.17, 81.39, 74.41, 89.5, 72.92. Clean numerics, no string
garbage.

**Compound filter (accuracy on FER2013):**
```sql
SELECT name,
       json_extract(attributes, '$.dataset') AS ds,
       CAST(json_extract(attributes, '$.value') AS REAL) AS v
FROM facts
WHERE source = 'profile_extractor'
  AND entity_type = 'evaluation_metric'
  AND LOWER(name) LIKE '%accur%'
  AND LOWER(json_extract(attributes, '$.dataset')) LIKE '%fer2013%'
```
Returns 20 rows. Mean 69.71, median 70.81. Nesting depth 2.

## 3. Sign-off criteria check

| # | Criterion | Threshold | Result | Status |
|---|---|---|---|---|
| 1 | `value` coverage on `evaluation_metric` | ≥ 70% | 94.8% (705/744) | pass |
| 2 | Coercion of present values | 100% | 100% | pass |
| 3 | Compound query nesting | ≤ 4 calls | 2 calls | pass |
| 4 | T8 eval questions answerable | ≥ 3 of 5 | **2 of 5** | **fail** |

Additional finding from running each T8 eval question's intended branch:
three of the five T8 questions are about parameter counts (Q1 "total
parameter count of all transformer-based models," Q2 "average parameter
count of CNN-based models," Q5 "maximum reported parameter count of any
model"). All three route to the `params_millions` branch. The profile's
`neural_network_architecture` entity type has no `params_millions`
attribute (0 of 179 rows carry it). These three questions are unanswerable
from `source='profile_extractor'` alone.

## 4. Gaps, categorized

**Data gap:** `params_millions` is entirely missing from the profile
schema for `neural_network_architecture`. Class A in the template's
gaps-by-category rubric. Same class of induction miss as the metric
`value` gap that prompted the measurement-bearing entity rule in P3.
The legacy schema captured this attribute on 26 of 304 architecture rows
(8.6%); the profile schema does not capture it at all.

**Normalization gap:** the `conditions` attribute added to
`evaluation_metric` during P3 is free-form prose ("AU06, ResNet18
trained on aug-1 dataset", "pose variation ≥45°", "7-class, local
representation with LBP+NCM features"). Cannot be filtered on in SQL.
Does not block Tier 8 today; flagged for future use.

**Expressive gap:** none structural. The EAV+JSON shape expresses every
Tier 8 query at ≤ 2 nested `json_extract` calls.

**Coercion edge case:** `CAST('' AS REAL)` returns `0.0` silently in
SQLite. None of the current data has empty-string values, but the
solver's defense should be explicit (`IS NOT NULL AND != ''` before the
cast). Pinned as a guard requirement for the implementation.

## 5. Sign-off

**Fail.** Criterion 4 fails because three of the five T8 eval questions
route to a branch the profile data cannot answer. Root cause is a single
data gap (`params_millions` missing on `neural_network_architecture`),
the same class of induction miss as the P3 metric augmentation.

**Recommended fix:** augment the profile to add `params_millions`
(number) to `neural_network_architecture`. Re-extract under the augmented
profile (cache invalidates on prompt change; cost roughly $3 fresh).
Re-audit.

**Re-audit threshold for the augmented attribute:** ≥ 30% coverage on
neural_network_architecture rows, intended to match or beat the legacy
8.5% baseline. (This threshold turned out to be miscalibrated and was
revised in iteration 2 to "beats legacy baseline by ≥ 1 pp" for sparse
attributes; see `tier8-audit-iter2.md` and the calibration note in the
template, which moved to version 2 as a result.)

**Parallel finding from this audit:** parse-error investigation surfaced
that 9.5% of prompt calls (19 of 200) hit the `max_tokens=4000` cap and
truncated mid-JSON, especially on heavily-evaluated papers. The metric
augmentation in P3 roughly doubled per-metric character count. Fix:
raise `max_tokens` to 8000 in `src/profile_extractor.py`. Documented in
the iteration 2 re-audit.
