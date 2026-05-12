# BENCH-143 Guarded Complete-Loss RCA

Status: bench-RCA complete; gauntlet complete.

## Phase 0 — Profile And Provenance Lock

Benchmark family: BEAM.

Resolved profile:
`/Users/pith/Desktop/pith-internal/benchmarks/profiles/beam.md`, version 1.2,
status ACTIVE.

Profile verdict: this run is a focused/saved-candidate diagnostic replay and is
`diagnostic_only_not_publishable`. It is valid for mechanism RCA, but not for
launch score certification.

Runtime/worktree:

- Repo: `/Users/pith/Desktop/_session_worktrees/memory-benchmarks/beam-exact-source-feature-discovery-20260511`
- Branch: `codex/beam-exact-source-feature-discovery-20260511`
- Head: `3dce333`
- Hygiene: resume PASS; worktree clean.
- Closeout caveat: `BLOCKED_UNMERGED` because `memory-benchmarks` upstream push is disabled.

Primary artifacts:

- Input candidate surface: `/Users/pith/Documents/New project/test-outputs/bench143_summarization_repair_75b9e92_8cc3519_screen_20260510_1516Z/results/beam_results_20260510_100627_predict_only_candidates.json`
- Replay output directory: `/Users/pith/Documents/New project/test-outputs/bench143_guarded_plan_broad_replay_20260511_1842Z`
- Row delta summary: `/Users/pith/Documents/New project/test-outputs/bench143_guarded_plan_broad_replay_20260511_1842Z/row_delta_summary.json`
- Complete-loss trace: `/Users/pith/Documents/New project/test-outputs/bench143_guarded_plan_broad_replay_20260511_1842Z/complete_loss_rca_trace.json`

Preflight evidence:

- Candidate surface has 400 rows in `predict_only_candidates` mode.
- Selector has `selected_count=400`, `missing_ids=[]`, and `extra_ids=[]`.
- Integrity gate passed.
- Seed manifest passed with zero concepts, zero fatal floor-breach events, zero
  verbatim fragments, and zero FTS verbatim rows.

## Phase 0A — Observability Readiness

The artifact is analyzable for this mechanism question. It exposes the saved
candidate surface, per-row source-hit/complete outcomes, selected top-10 ranks,
accepted source-pressure swaps, guarded decision reasons, runtime-visible metric
comparisons, and expected source ranks from the original candidate artifact.

Limit: causal claims are bounded to same-candidate replay behavior. This RCA does
not prove a fresh-run score movement.

## Aggregate Context

The broader saved-candidate replay produced:

| Mode | Hits | Complete | Partial | Fallbacks |
|---|---:|---:|---:|---:|
| `first_accepted` | 381/1109 | 138 | 106 | 0 |
| `best_primary_once` | 378/1109 | 143 | 103 | 0 |
| `best_primary_once_guarded` | 383/1109 | 139 | 105 | 0 |

Guarded mode improves hit preservation: versus `first_accepted`, it has 2 hit
wins and 0 hit losses. The residual problem is narrower: it blocks 13 complete
question wins that `best_primary_once` would have taken.

## Phase 1 — Row-Level Trace

All 13 rows have the same high-level shape: `best_primary_once` selects at least
one expected source that guarded mode does not select. Guarded mode preserves
`first_accepted` because the best plan regresses one or more global
source-preservation metrics.

| Row | Type | Best-only expected source | Guard reason |
|---|---|---|---|
| `100K_0_q15_preference_following` | preference | `rank 32 / 100K_0:178` | `best_plan_metric_regression` |
| `100K_10_q15_preference_following` | preference | `rank 31 / 100K_10:214` | `best_plan_metric_regression` |
| `100K_12_q11_knowledge_update` | knowledge update | `rank 29 / 100K_12:204` | `best_plan_final_source_like_regression` |
| `100K_15_q18_temporal_reasoning` | temporal | `rank 31 / 100K_15:72` | `best_plan_metric_regression` |
| `100K_16_q15_preference_following` | preference | `rank 18 / 100K_16:124` | `best_plan_metric_regression` |
| `100K_1_q8_instruction_following` | instruction | `rank 33 / 100K_1:130` | `best_plan_metric_regression` |
| `100K_2_q8_instruction_following` | instruction | `rank 25 / 100K_2:54` | `best_plan_metric_regression` |
| `100K_2_q9_instruction_following` | instruction | `rank 12 / 100K_2:54` | `best_plan_metric_regression` |
| `100K_3_q18_temporal_reasoning` | temporal | `rank 33 / 100K_3:156` | `best_plan_metric_regression` |
| `100K_5_q10_knowledge_update` | knowledge update | `rank 22 / 100K_5:92` | `best_plan_metric_regression` |
| `100K_7_q14_preference_following` | preference | `rank 12 / 100K_7:34` | `best_plan_metric_regression` |
| `100K_7_q19_temporal_reasoning` | temporal | `rank 32 / 100K_7:106` | `best_plan_displaces_more_high_confidence` |
| `100K_9_q14_preference_following` | preference | `rank 23 / 100K_9:50` | `best_plan_metric_regression` |

Guard reasons:

- `best_plan_metric_regression`: 11 rows.
- `best_plan_final_source_like_regression`: 1 row.
- `best_plan_displaces_more_high_confidence`: 1 row.

Question types:

- preference following: 5 rows.
- temporal reasoning: 3 rows.
- instruction following: 3 rows.
- knowledge update: 2 rows.

Source-total shape:

- 8 rows have one expected source.
- 5 rows have two expected sources.

This matters because the residual loss is not a broad source-recall failure. It
is a low-source-total rescue failure: when one late source is withheld, the row
often has no spare source evidence left to absorb that choice.

## Phase 1C — Mechanism-Trade Ledger

Comparability verdict: comparable diagnostic-only same-candidate replay. The three
modes run against the same saved 400-row candidate surface with the same answer
window and source-set assembly path.

Constrained resource: top-10 answer context slots.

Gained mechanism under guarded mode: source-hit preservation and protection
against broad best-plan regressions. Guarded recovers all 29 rows where
`best_primary_once` loses hits versus `first_accepted`.

Lost mechanism under guarded mode: singleton/low-source-total completion rescue.
The guard blocks 13 best-plan swaps that happen to select the only remaining
expected source needed for completion.

Attribution confidence: `strong_artifact_inference`. Same-candidate counterfactuals
exist and the selected-rank deltas identify the displaced/added expected source.
However, runtime does not know expected source labels, so the RCA cannot directly
translate the observed completion wins into a gold-free rule.

## Phase 2 — Categorization

Primary category: `BEAM_SOURCE_BELOW_ANSWER_CUTOFF`.

The expected source is present in the candidate surface and can enter the answer
window under `best_primary_once`, but remains outside the guarded answer window.

Secondary category: `BEAM_SOURCE_SET_DISPLACEMENT`.

The guard prevents a completion-improving displacement because it treats aggregate
identity, marker, anchor, bundle, source-like, or high-confidence regressions as
hard non-regression constraints.

## Root Cause

The guarded arbitration fixes the prior mechanism trade by making source-hit
regression impossible versus `first_accepted`, but it overfits the control surface
to aggregate source-preservation metrics. In the 13 complete-loss rows, the best
plan spends some aggregate preservation budget to admit a high-signal expected
source. Because the guard is blind to completion state and does not have a
gold-free singleton-rescue proxy, it rejects those swaps and preserves
`first_accepted`.

Plain-language conclusion: the guard is correctly conservative for hit safety, but
too coarse for rows where one late source is the difference between incomplete and
complete.

## Phase 3 — Minimal Next Experiment

Do not make `best_primary_once` default. It still loses 29 hit rows versus
`first_accepted` in the broad replay.

The next minimal experiment is not direct implementation yet. It is a bounded
rescue-discriminator prototype:

1. Start from `best_primary_once_guarded`.
2. Consider only rows whose best plan is rejected by a bounded metric regression.
3. Build a positive/control feature matrix before adding runtime behavior:
   - positives: the 13 complete-loss rows in this RCA;
   - controls A: the 29 rows where guarded recovers `best_primary_once` hit
     losses versus `first_accepted`;
   - controls B: the 25 rows where guarded blocks `best_primary_once` hit wins
     versus `first_accepted`.
4. Partition the rejected best plans by rejection reason:
   - `best_plan_metric_regression`;
   - `best_plan_final_source_like_regression`;
   - `best_plan_displaces_more_high_confidence`.
5. Only after the matrix separates positives from controls, allow promotion when
   the best-added candidate has strong source evidence visible at runtime, such as
   source identity, source marker, high source-like score, and no required-slot
   regression.
6. Lock hard controls from this replay before implementation:
   - no new hit losses versus `first_accepted` on the 400-row saved-candidate replay;
   - preserve the 29 rows where guarded recovers best-plan hit losses;
   - improve some subset of the 13 complete-loss rows;
   - no fallback count increase.

Owner route: benchmark-private design/spec and implementation in
`memory-benchmarks`, not a shared bench-RCA core change. The lesson for the shared
RCA method is already captured: mechanism-trade RCA must separate hit preservation
from complete-question rescue.

## Phase 4 — Validation Plan

Validation must be staged:

1. Same-candidate 13-row focused replay for the complete-loss rows.
2. Same-candidate 400-row replay comparing `first_accepted`,
   `best_primary_once`, guarded, and rescue-exception modes.
3. Fresh diagnostic replay only if saved-candidate replay holds.
4. Score-bearing claims only after post-merge full protocol; current evidence is
   diagnostic-only.

## Evidence Preservation

Evidence is preserved in:

- `summary.json`
- `row_delta_summary.json`
- `complete_loss_rca_trace.json`
- this report

The active worktree is clean before this RCA report write, but the branch remains
unmerged upstream because public push is disabled.
