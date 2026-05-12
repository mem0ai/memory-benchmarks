# BENCH-143 Late-Rank Rescue Discriminator

Status: diagnostic complete; opt-in experimental mode implemented and verified
against the saved-candidate replay.

## Scope

This report follows the guarded complete-loss RCA and gauntlet. The goal is to
test whether a runtime-visible discriminator can recover the 13 guarded
complete-loss rows without reopening the prior `best_primary_once` hit-loss trade.

Primary replay directory:
`/Users/pith/Documents/New project/test-outputs/bench143_guarded_plan_broad_replay_20260511_1842Z`

Generated matrix:
`/Users/pith/Documents/New project/test-outputs/bench143_guarded_plan_broad_replay_20260511_1842Z/late_rank_rescue_discriminator_matrix.json`

Experimental replay:
`/Users/pith/Documents/New project/test-outputs/bench143_guarded_plan_broad_replay_20260511_1842Z/best_primary_once_guarded_late_rank_rescue.json`

## Cohorts

| Cohort | Count | Purpose |
|---|---:|---|
| Complete-loss positives | 13 | Rows where guarded loses a complete answer that `best_primary_once` gets. |
| Recovery controls | 29 | Rows where guarded protects against a `best_primary_once` hit loss. |
| Blocked best-win boundary rows | 25 | Rows where `best_primary_once` gains hits but guarded blocks it. |

These are cohort memberships, not disjoint row classes. All 13 complete-loss
positive rows also belong to the blocked best-win boundary cohort. The disjoint
primary classes are 13 positives, 29 recovery controls, and 12 additional blocked
best-win boundary rows.

## Matrix Result

No tested runtime-visible predicate cleanly separated all 13 complete-loss
positives from the 29 recovery controls. The boundary cohort is not a hard
negative control because it includes the positive rows and additional rows where
`best_primary_once` gains hits.

The useful finding is narrower: `best_only_rank_gt_25` separates a small subset
from the 29 recovery controls. It matches these cohort memberships:

- 2 complete-loss positives;
- 0 recovery controls;
- 4 blocked best-win boundary rows.

Applied as a saved-candidate simulation across all 400 replay rows, switching from
guarded to best only when `best_only_rank_gt_25` is true produces:

| Mode | Hits | Complete | Partial |
|---|---:|---:|---:|
| `first_accepted` | 381/1109 | 138 | 106 |
| `best_primary_once` | 378/1109 | 143 | 103 |
| `best_primary_once_guarded` | 383/1109 | 139 | 105 |
| simulated `late_rank_rescue` | 387/1109 | 141 | 106 |

The simulated rescue switches 23 rows and has:

- 4 hit wins versus guarded;
- 0 hit losses versus guarded;
- 2 complete wins versus guarded;
- 0 complete losses versus guarded.

Equivalent variants that also require source-like >= 0.9, source marker, or no
required-slot regression produce the same saved-candidate score movement:
387/1109 hits and 141 complete.

## Interpretation

The discriminator is real enough for a benchmark-private experimental mode, but
not strong enough to make guarded arbitration default. It is narrow, rank-shaped,
and probably overfit to the saved candidate pool until a fresh replay confirms it.

Implemented opt-in arbitration mode:
`best_primary_once_guarded_late_rank_rescue`.

The rule should start from guarded behavior and allow the `best_primary_once`
output only when:

1. guarded rejected best;
2. every best-only selected candidate has original rank greater than 25;
3. saved-candidate replay still shows zero hit and complete losses versus guarded.

## Verification

Focused unit tests passed:

```bash
/Users/pith/Documents/New\ project/memory-benchmarks/.venv/bin/python -m pytest \
  benchmarks/beam/test_protocol_integrity.py::test_source_pressure_late_rank_rescue_requires_all_best_only_ranks_late \
  benchmarks/beam/test_protocol_integrity.py::test_source_pressure_late_rank_rescue_rejects_non_late_best_only_rank \
  benchmarks/beam/test_protocol_integrity.py::test_source_pressure_late_rank_rescue_rejects_mixed_best_only_ranks \
  benchmarks/beam/test_protocol_integrity.py::test_source_pressure_merge_accepts_late_rank_rescue_arbitration_name -q
```

Saved-candidate replay passed with zero fallbacks and matched the matrix
simulation:

| Mode | Hits | Complete | Partial |
|---|---:|---:|---:|
| `best_primary_once_guarded` | 383/1109 | 139 | 105 |
| `best_primary_once_guarded_late_rank_rescue` | 387/1109 | 141 | 106 |

Delta versus guarded:

- 23 rescue switches;
- 4 hit wins;
- 0 hit losses;
- 2 complete wins;
- 0 complete losses.

## Next Move

Do not make this mode default yet. The next validation move is:

1. focused review of the 23 switched rows;
2. fresh diagnostic replay only if switched-row review holds;
3. default-mode consideration only after fresh replay confirms no mechanism trade.
