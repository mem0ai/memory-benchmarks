# BENCH-143 Guarded Plan Arbitration Prototype

Status: prototype verified on focused BENCH-143 replay slice.

## Problem

The previous feature-discovery pass showed that no single runtime-visible
candidate feature separated the exact-source losses caused by
`best_primary_once`. The failure mode was a mechanism trade: the best plan could
improve one aggregate runtime signal while losing exact-source recall that
`first_accepted` preserved.

## Change

This prototype adds `best_primary_once_guarded`. The mode runs the existing
`first_accepted` and `best_primary_once` plans, then promotes the best plan only
when it is a strict runtime-visible improvement over first-accepted and does not
regress conservative source-preservation metrics:

- source identity count
- source group count
- covered required slots
- required relation bundle count
- source marker count
- anchor hit count
- displaced high-confidence count
- marker-replacement support
- final source-like strength

The guard records its decision in `debug.source_pressure_merge.guarded_best_decision`
and does not use benchmark gold labels.

## Focused Evidence

Input:
`/Users/pith/Documents/New project/test-outputs/bench143_pressure_followup_4ee7faf_8cc3519_focus_20260511_0038Z/results/beam_results_20260510_174820_predict_only_candidates.json`

Diagnostic artifact:
`/Users/pith/Documents/New project/test-outputs/bench143_guarded_plan_arbitration_20260511_1832Z/source_pressure_guarded_plan_discovery.json`

Rows:

| Question | `best_primary_once` delta | Guarded delta | Guard decision |
|---|---:|---:|---|
| `100K_0_q16_summarization` | -1 | 0 | `best_plan_marker_replacement_regression` |
| `100K_6_q16_summarization` | -1 | 0 | `best_plan_metric_regression` |
| `100K_6_q17_summarization` | 0 | 0 | `best_plan_no_swaps` |
| `100K_8_q17_summarization` | -1 | 0 | `best_plan_metric_regression` |

Aggregate diagnostic result:
`delta_hits_total=-3`, `guarded_delta_hits_total=0`.

Focused replay:

```bash
PYTHONPATH=/Users/pith/Desktop/_session_worktrees/memory-benchmarks/beam-exact-source-feature-discovery-20260511 \
  /Users/pith/Documents/New\ project/memory-benchmarks/.venv/bin/python \
  -m benchmarks.beam.replay_source_context_pack \
  --input /Users/pith/Documents/New\ project/test-outputs/bench143_pressure_followup_4ee7faf_8cc3519_focus_20260511_0038Z/results/beam_results_20260510_174820_predict_only_candidates.json \
  --answer-window 10 \
  --source-set-assembly \
  --source-pressure-primary-arbitration best_primary_once_guarded \
  --require-predict-only \
  --fail-on-fallback \
  --min-after-hits 10 \
  --no-complete-regression
```

Result: passed, `after_hits=11`, `before_hits=8`, `fallback_count=0`.

## Verification

```bash
PYTHONPATH=/Users/pith/Desktop/_session_worktrees/memory-benchmarks/beam-exact-source-feature-discovery-20260511 \
  /Users/pith/Documents/New\ project/memory-benchmarks/.venv/bin/python \
  -m pytest benchmarks/beam/test_protocol_integrity.py -k source_pressure -q
```

Result: `43 passed, 3 skipped, 154 deselected`.

Full `test_protocol_integrity.py` still has one unrelated local-artifact-sensitive
BENCH-139 ranked-below diagnostic expectation mismatch:
`test_ranked_below_source_window_diagnostics_partitions_review_required_rows`.
