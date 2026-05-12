# BENCH-143 Feature Discovery Retro

**Date:** 2026-05-11  
**Status:** PARTIAL - local branch preserved, upstream push disabled  
**Branch:** `codex/beam-exact-source-feature-discovery-20260511`  
**Commit reviewed:** `84ed9cd`

## Live Verification

Live server verification was not applicable. This change adds an offline benchmark diagnostic module and focused tests; it does not change runtime serving behavior.

## Code Review

`benchmarks/beam/source_pressure_feature_discovery.py` adds a bounded diagnostic that reconstructs pre-pack candidate surfaces, replays `first_accepted` and `best_primary_once`, labels losses offline, and compares runtime-visible candidate features. The code keeps expected source labels out of selector inputs. Verdict: clean.

`benchmarks/beam/test_protocol_integrity.py` adds focused summary tests for both no-separator and universal-separator outcomes. Verdict: clean.

`benchmarks/beam/reports/BENCH_143_FEATURE_DISCOVERY_PROTOTYPE_2026_05_11.md` records the run, output artifact, and stop-rule conclusion. Verdict: clean.

## Value Assessment

| Item | Value hypothesis | Evidence | Status |
|---|---|---|---|
| Feature discovery diagnostic | Determine whether a simple runtime-visible candidate feature separates exact-source losses before another runtime selector patch. | Prototype output reports `no_simple_runtime_visible_candidate_feature_separates_losses`; tests passed. | DELIVERING |

The diagnostic prevents a likely bad next move: a single-feature ranking tweak.

## Breakability

Boundary attack: no loss pairs. The summary handles zero pairwise comparisons without claiming a separator. Held by construction in `summarize`.

Silent-corruption attack: expected-source labels leaking into feature scores. Held for the implemented diagnostic scope; labels are used in output/evaluation fields, while feature comparisons only use rank, score, source-pressure features, and source key identity metadata already visible in candidates.

## Coverage Gaps

The CLI path is covered by the real diagnostic execution rather than a pytest wrapper. That is acceptable for this prototype but should be formalized if the tool becomes a reusable benchmark command.

The analysis currently tests simple single-feature separation only. It does not yet evaluate plan-level complementarity or conservative displacement guards. That is the next lane, not an untested implementation path.

## Revert Simulation

If `84ed9cd` is reverted, the focused pytest selectors lose `feature_discovery`, and the diagnostic module/report disappear. The benchmark replay behavior does not change because this is an offline tool.

## Learning

The q8/q17 loss is the decisive hard negative: the non-expected added source beats the lost expected source on every simple tested runtime-visible feature. This means exact-source preservation needs plan-level complementarity or preservation constraints, not another single candidate feature.

## Closeout

The memory-benchmarks remote has push disabled (`origin` push URL is `DISABLED`). The branch is preserved locally with the implementation commit and cannot be reported as shipped upstream from this machine.
