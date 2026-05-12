# BENCH-143 Feature Discovery Prototype

**Date:** 2026-05-11  
**Status:** DIAGNOSTIC_ONLY_NOT_PUBLISHABLE  
**Branch:** `codex/beam-exact-source-feature-discovery-20260511`  
**Base:** `codex/beam-q16-q6-same-pool-prototype-20260511` at `7ea3c1c`  
**Input artifact:** `/Users/pith/Documents/New project/test-outputs/bench143_pressure_followup_4ee7faf_8cc3519_focus_20260511_0038Z/results/beam_results_20260510_174820_predict_only_candidates.json`  
**Output artifact:** `/Users/pith/Documents/New project/test-outputs/bench143_feature_discovery_20260511_1820Z/source_pressure_feature_discovery.json`

## Purpose

This prototype tests the BENCH-143 RCA recommendation: before changing runtime selection again, check whether runtime-visible candidate features can distinguish lost expected sources from the non-expected sources chosen by `best_primary_once`.

Offline expected-source labels are used only to evaluate separation. The diagnostic code does not feed expected source IDs into any selector.

## Result

No simple runtime-visible candidate feature separates the observed losses.

Across three exact-source loss pairs, no feature wins all comparisons for the lost expected source:

| Feature | Lost expected wins | Added non-expected wins | Ties |
|---|---:|---:|---:|
| `anchor_count` | 0 | 2 | 1 |
| `source_like_score` | 1 | 1 | 1 |
| `score` | 1 | 2 | 0 |
| `rank_preference` | 1 | 2 | 0 |

The diagnostic verdict is `no_simple_runtime_visible_candidate_feature_separates_losses`.

## Row Notes

`100K_0_q16_summarization` is mixed. Lost expected `100K_0:4` beats added `100K_0:3` on rank preference, score, and source-like score, but loses on anchor count.

`100K_6_q16_summarization` is indistinguishable on the current source-pressure feature shape. Lost expected `100K_6:170` ties added `100K_6:126` on anchors and source-like score, while the added non-expected source wins on score and rank.

`100K_8_q17_summarization` is the hard negative. Added non-expected `100K_8:26` beats lost expected `100K_8:61` on every tested runtime-visible feature.

`100K_6_q17_summarization` remains a holdout control: no lost expected sources and no added non-expected source under `best_primary_once`.

## Implication

This blocks another candidate-feature tweak as the next runtime patch. The current evidence supports either:

1. a conservative preservation guard that refuses to spend top-10 budget unless a candidate is demonstrably complementary at the plan level, or
2. deeper instrumentation/spec work for plan-level complementarity features.

It does not support promoting `best_primary_once`, and it does not support a single-feature replacement ranking rule.

## Verification

Commands run:

```bash
PYTHONPATH=/Users/pith/Desktop/_session_worktrees/memory-benchmarks/beam-exact-source-feature-discovery-20260511 \
  /Users/pith/Documents/New project/memory-benchmarks/.venv/bin/python \
  -m pytest benchmarks/beam/test_protocol_integrity.py \
  -k 'feature_discovery or replay_candidate_surface or source_pressure_merge_runtime_sources_exclude_gold_fields' -q
```

Result: `5 passed, 193 deselected`.

```bash
PYTHONPATH=/Users/pith/Desktop/_session_worktrees/memory-benchmarks/beam-exact-source-feature-discovery-20260511 \
  /Users/pith/Documents/New project/memory-benchmarks/.venv/bin/python \
  -m benchmarks.beam.source_pressure_feature_discovery \
  --input /Users/pith/Documents/New\ project/test-outputs/bench143_pressure_followup_4ee7faf_8cc3519_focus_20260511_0038Z/results/beam_results_20260510_174820_predict_only_candidates.json \
  --output /Users/pith/Documents/New\ project/test-outputs/bench143_feature_discovery_20260511_1820Z/source_pressure_feature_discovery.json \
  --question-id 100K_0_q16_summarization \
  --question-id 100K_6_q16_summarization \
  --question-id 100K_6_q17_summarization \
  --question-id 100K_8_q17_summarization
```

Result: `delta_hits_total=-3`, `pairwise_loss_pair_count=3`, and no separating feature.
