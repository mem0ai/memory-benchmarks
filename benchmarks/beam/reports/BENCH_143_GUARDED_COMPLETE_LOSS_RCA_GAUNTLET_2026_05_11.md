# BENCH-143 Guarded Complete-Loss RCA Gauntlet

Status: complete.

Subject: `benchmarks/beam/reports/BENCH_143_GUARDED_COMPLETE_LOSS_RCA_2026_05_11.md`

Verdict: AMEND, then PASS for diagnosis. Do not proceed directly to implementation
without the positive/control discriminator matrix.

Score: 8.7/10 after amendment. Original score before amendment: 8.2/10.

## Premises Table

| Premise | Verification | Result |
|---|---|---|
| Run is BEAM diagnostic-only saved-candidate replay, not publishable launch score. | Profile resolved to `/Users/pith/Desktop/pith-internal/benchmarks/profiles/beam.md` v1.2; candidate replay artifacts are saved-candidate diagnostics. | GREEN |
| Candidate surface contains 400 selected rows and passed integrity. | Selector metadata reports `selected_count=400`, `missing_ids=[]`, `extra_ids=[]`; integrity gate passed. | GREEN |
| Seed manifest did not show fatal floor-breach residue. | `pith_seed_manifest.json` summary recorded zero concepts, zero fatal floor breaches, zero verbatim fragments, and zero FTS verbatim rows. | GREEN |
| Guarded mode has 383/1109 hits, 139 complete, 105 partial, and 0 fallbacks. | Re-read `summary.json` from `/Users/pith/Documents/New project/test-outputs/bench143_guarded_plan_broad_replay_20260511_1842Z`. | GREEN |
| `first_accepted` has 381/1109 hits, 138 complete, 106 partial, and 0 fallbacks. | Re-read `summary.json` from the same replay output. | GREEN |
| `best_primary_once` has 378/1109 hits, 143 complete, 103 partial, and 0 fallbacks. | Re-read `summary.json` from the same replay output. | GREEN |
| Guarded has 2 hit wins and 0 hit losses versus `first_accepted`. | Re-read `row_delta_summary.json`; `guard_vs_first_hits={win:2, tie:398}`. | GREEN |
| Guarded recovers 29 rows where `best_primary_once` loses hits versus `first_accepted`. | Re-read `row_delta_summary.json`; `guard_recovers_best_hit_losses_vs_first_count=29`. | GREEN |
| Guarded loses 13 complete wins versus `best_primary_once`. | Re-read `row_delta_summary.json`; `guard_complete_losses_vs_best_count=13`. | GREEN |
| All 13 complete-loss rows have best-only expected source evidence. | Re-read `complete_loss_rca_trace.json`; `expected_rank_outcomes` is `(True, False): 13`. | GREEN |
| Complete-loss source-total shape is 8 singleton-source rows and 5 two-source rows. | Recomputed from `complete_loss_rca_trace.json`. | GREEN |

No RED premises. No unresolved YELLOW premise blocks diagnosis.

## Finding Table

| Severity | Finding | Evidence | Required Action |
|---|---|---|---|
| HIGH | The original next experiment risked reopening the prior mechanism trade because it named a rescue exception before proving its runtime-visible features separate positives from controls. | The 13 positives must be distinguished from 29 guarded recoveries and 25 best-wins-blocked control rows. | Add a positive/control feature matrix before runtime behavior changes. |
| MEDIUM | The RCA category `BEAM_SOURCE_BELOW_ANSWER_CUTOFF` is true but too broad unless paired with arbitration-displacement framing. | The expected sources exist in the candidate surface and can enter under `best_primary_once`; guarded rejects them by policy reasons. | Keep primary category, but route ownership to source-set arbitration rather than retrieval/ranking. |
| MEDIUM | The complete-loss population needs source-total shape because singleton/two-source rows imply different rescue risk. | 8 rows have one expected source; 5 have two. | Add source-total distribution to the RCA. |
| MEDIUM | A single exception may not fit all rejection reasons. | 11 rows are `best_plan_metric_regression`; 1 is `best_plan_final_source_like_regression`; 1 is `best_plan_displaces_more_high_confidence`. | Partition by reject reason before spec or implementation. |
| LOW | The report correctly avoids launch-score claims. | It labels the replay diagnostic-only and preserves the full-protocol boundary. | Keep this caveat in downstream docs. |

## Required Passes

Pass 0, Premises Audit: PASS. Quantitative premises were re-read from the locked
artifacts and no premise contradicted the RCA.

Pass 1, Build-vs-Extend: PASS. The implied owner is existing BEAM source-set
arbitration, not a new benchmark runner or shared RCA core.

Pass 2, 6-Attack Framework: AMEND. The framing is correct after changing the next
experiment from "rescue exception prototype" to "bounded rescue-discriminator
prototype." The main attack is mechanism substitution: recovering complete rows
can spend the same top-10 source budget that guarded currently uses to protect hit
safety.

Pass 3.1, Extended Cognitive Lenses: PASS WITH CAUTION. The strongest lens is
second-order effect: a rule that rescues singleton rows can silently degrade
multi-source rows unless the control set is explicit. Counterfactual evidence is
good enough for diagnosis, but not enough for implementation without the matrix.

Pass 3.2, Failure Mode And Effects: PASS WITH BLOCKER. The blocker is not in the
RCA conclusion; it is in the implementation readiness. A rescue rule must prove it
does not degrade the 29 recovery controls or the 25 best-wins-blocked controls.

Pass 8, Cross-Gate Verification: PASS. The report names concrete artifacts,
records diagnostic-only status, and keeps launch-score claims out of scope.

Pass 11, Performance Regression: PASS. No runtime code change is authorized by
this RCA. The proposed next step is offline same-candidate analysis.

Pass 12, Post-Score Self-Audit: PASS. The gauntlet's own highest-risk conclusion
is conservative: diagnosis passes; implementation is blocked pending discriminator
evidence.

## Variant Matrix

| Dimension | RCA Status |
|---|---|
| Artifact provenance | Locked and reportable for diagnostic RCA only. |
| Observability readiness | Sufficient for same-candidate mechanism attribution. |
| Causal attribution | Strong artifact inference, not fresh-run causality. |
| Root-cause specificity | Specific to guarded source-set arbitration. |
| Fix readiness | Not implementation-ready until positive/control matrix passes. |
| Boundary hygiene | Launch score and merge/push boundaries are explicit. |

## Amendment Log

Applied to the RCA:

- Changed status from gauntlet pending to gauntlet complete.
- Added source-total distribution for the 13 complete-loss rows.
- Reframed the next move as a bounded rescue-discriminator prototype.
- Added required positive/control matrix before any implementation.
- Added rejection-reason partitioning as a design prerequisite.

## Blocker List

Implementation blocker: no runtime rescue rule should be added until a same-candidate
positive/control feature matrix shows a gold-free discriminator that improves at
least one of the 13 complete-loss rows while preserving both hard controls:

- the 29 rows where guarded recovers `best_primary_once` hit losses;
- the 25 rows where guarded blocks `best_primary_once` hit wins versus
  `first_accepted`.

## Uncovered Passes

Passes not deeply exercised: deployment environment, consumer surface, data
migration, and security. They are not material because this gauntlet reviews an
offline benchmark RCA document and authorizes no deployable runtime change.

## Recommended Next Move

Run a same-candidate discriminator analysis over the 13 positives, 29 recovery
controls, and 25 blocked-best-win controls. If the matrix finds a clean runtime
proxy, proceed to design/spec/dev-pipeline for a bounded rescue rule. If it does
not, keep guarded arbitration as-is and move to a different BEAM residual lane.
