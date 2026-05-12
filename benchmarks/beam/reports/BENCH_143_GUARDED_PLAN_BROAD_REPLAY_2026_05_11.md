# BENCH-143 Guarded Plan Broad Replay

Status: diagnostic replay complete on saved 400-row candidate surface.

## Run Class

This is a diagnostic-only saved-candidate replay. It does not regenerate memories
or certify a score-bearing post-merge benchmark because the worktree is still
unmerged and `memory-benchmarks` has disabled upstream push.

Input:
`/Users/pith/Documents/New project/test-outputs/bench143_summarization_repair_75b9e92_8cc3519_screen_20260510_1516Z/results/beam_results_20260510_100627_predict_only_candidates.json`

Output directory:
`/Users/pith/Documents/New project/test-outputs/bench143_guarded_plan_broad_replay_20260511_1842Z`

Preflight:

- Candidate surface: 400 rows, `predict_only_candidates`.
- Selector: `selected_count=400`, `missing_ids=[]`, `extra_ids=[]`.
- Integrity gate: passed.
- Seed manifest: passed; zero concepts, zero fatal floor-breach events, zero
  verbatim fragments, zero FTS verbatim rows.

## Aggregate Results

| Mode | Hits | Complete | Partial | Fallbacks |
|---|---:|---:|---:|---:|
| `first_accepted` | 381/1109 | 138 | 106 | 0 |
| `best_primary_once` | 378/1109 | 143 | 103 | 0 |
| `best_primary_once_guarded` | 383/1109 | 139 | 105 | 0 |

The guard beats `first_accepted` by +2 hits and +1 complete question, and beats
`best_primary_once` by +5 hits. However, `best_primary_once` still has +4 complete
questions over the guard, so the guard is safer for source-hit preservation but
too conservative for some complete-question gains.

## Row-Level Trade Accounting

Compared with `first_accepted`:

- `best_primary_once`: 27 hit wins, 29 hit losses, 344 ties.
- `best_primary_once_guarded`: 2 hit wins, 0 hit losses, 398 ties.
- `best_primary_once_guarded`: 1 complete-question win, 0 complete losses, 399 ties.

Compared with `best_primary_once`:

- Guard wins on hits in 29 rows.
- Guard loses on hits in 25 rows.
- Guard loses 13 complete-question wins that `best_primary_once` would have taken.

Guard decision distribution:

| Reason | Rows |
|---|---:|
| `best_plan_metric_regression` | 279 |
| `best_plan_no_swaps` | 47 |
| `best_plan_not_runtime_visible_improvement` | 37 |
| `best_plan_runtime_visible_improvement` | 18 |
| `best_plan_displaces_more_high_confidence` | 9 |
| `best_plan_marker_replacement_regression` | 6 |
| `best_plan_final_source_like_regression` | 4 |

## Interpretation

The guarded arbitration is a real improvement over the failed `best_primary_once`
prototype for exact-source hit preservation. It also slightly improves the broad
saved replay over `first_accepted`. The remaining failure mode is not the original
mechanism trade; it is now over-conservative rejection of some best-plan swaps
that complete questions despite tripping source-preservation regression signals.

## Next Diagnostic Slice

Run a focused RCA on the 13 rows where `best_primary_once` completes and the guard
does not. The useful question is whether those completions are legitimate
runtime-visible wins that need an exception path, or whether they are benchmark
artifact wins that would reintroduce exact-source instability.
