# BENCH-143 Same-Pool Primary Arbitration Prototype
**Date:** 2026-05-11
**Status:** PROTOTYPE COMPLETE - DO NOT PROMOTE

## Scope
This prototype compared the current BEAM source-pressure greedy `first_accepted`
path against a diagnostic `best_primary_once` same-candidate-pool arbitration path
on the saved BENCH-143 focused replay artifact.

Input artifact:
`/Users/pith/Documents/New project/test-outputs/bench143_pressure_followup_4ee7faf_8cc3519_focus_20260511_0038Z/results/beam_results_20260510_174820_predict_only_candidates.json`

Output artifacts:
`/Users/pith/Documents/New project/test-outputs/bench143_same_pool_primary_arbitration_prototype_20260511_1730Z/first_accepted_same_pool.json`

`/Users/pith/Documents/New project/test-outputs/bench143_same_pool_primary_arbitration_prototype_20260511_1730Z/best_primary_once_same_pool.json`

`/Users/pith/Documents/New project/test-outputs/bench143_same_pool_primary_arbitration_prototype_20260511_1730Z/same_pool_comparison_summary.json`

## Result
The simple gold-free bounded arbitration tuple regressed the saved same-pool result.

| Row | Current `first_accepted` | Prototype `best_primary_once` | Delta |
|---|---:|---:|---:|
| `100K_0_q16_summarization` | `3/10` | `2/10` | `-1` |
| `100K_6_q16_summarization` | `2/5` | `1/5` | `-1` |
| `100K_6_q17_summarization` | `2/6` | `2/6` | `0` |
| `100K_8_q17_summarization` | `2/5` | `1/5` | `-1` |

Aggregate focused source hits moved from `11/37` under `first_accepted` to `8/37`
under `best_primary_once`.

## Conclusion
Do not promote `best_primary_once` into runtime behavior. The prototype proves the
obvious gold-free primary arbitration tuple is not enough to resolve the mechanism
trade. The next useful move is a same-pool oracle analysis or richer diagnostic
feature that can explain exact source-preservation losses without leaking benchmark
gold into runtime selection.

## Verification
- `pytest benchmarks/beam/test_protocol_integrity.py -k 'source_pressure or replay_candidate_surface or replay_evaluation_can_use_source_set_assembly or replay_acceptance' -q`
- `python -m py_compile benchmarks/beam/source_set_assembly.py benchmarks/beam/replay_source_context_pack.py`
