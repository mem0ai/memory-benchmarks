# BENCH-143 Guarded Plan Arbitration Retro

Status: closed for focused prototype; broader replay still recommended before
making the mode default.

## Implementation Review

Changed files:

- `benchmarks/beam/source_set_assembly.py`: adds
  `best_primary_once_guarded`, which compares `first_accepted` and
  `best_primary_once` using only runtime-visible source-pressure metrics.
- `benchmarks/beam/replay_source_context_pack.py`: exposes the guarded mode on
  the replay CLI.
- `benchmarks/beam/source_pressure_feature_discovery.py`: records guarded-mode
  deltas beside the existing first-vs-best feature-discovery rows.
- `benchmarks/beam/test_protocol_integrity.py`: adds guard decision tests and
  keeps the runtime-source gold-field exclusion test covering the new helper.
- `benchmarks/beam/reports/BENCH_143_GUARDED_PLAN_ARBITRATION_2026_05_11.md`:
  records focused evidence and replay commands.

No blocking code-review issues were found in the changed files. The notable
tradeoff is that guarded mode currently runs both arbitration paths, so it is a
diagnostic/prototype mode rather than a default serving path until broader replay
proves the extra compute is worth it.

## Value Assessment

Hypothesis: a plan-level guard can preserve the q16/q6/q17 exact-source wins from
`first_accepted` while still allowing `best_primary_once` when it is strictly
better on runtime-visible metrics.

Focused diagnostic result:

| Metric | Result |
|---|---:|
| Rows checked | 4 |
| `best_primary_once` hit delta vs first | -3 |
| Guarded hit delta vs first | 0 |
| Fallback count in focused replay | 0 |
| Focused replay after hits | 11/37 |

Classification: delivering on the focused mechanism-trade slice, but not yet
eligible as a default without a broader replay.

## Breakability

Boundary attack: if `best_primary_once` has no accepted swaps, the guard keeps
`first_accepted` and records `best_plan_no_swaps`. Held.

Silent-corruption attack: if best improves anchor count while losing source
marker support or final source-like strength, the guard rejects promotion. This
covers the q0/q16 trade that initially slipped through the first guard draft.
Held on the focused artifact.

Dependency-shape attack: guard logic reads only existing debug metrics and swap
details. If those fields are missing, empty defaults bias toward preserving
`first_accepted`, not promoting best. Held conservatively.

## Coverage Gaps

The focused tests cover metric regression rejection, strict improvement
promotion, runtime-source gold exclusion, source-pressure paths, and the guarded
focused replay. Remaining gaps:

- No full benchmark replay yet with guarded mode.
- No performance measurement for the doubled arbitration work.
- No synthetic test exercises the full `merge_beam_late_source_pressure(...,
  primary_arbitration="best_primary_once_guarded")` path end-to-end; current
  unit tests cover the guard helper and replay artifact covers the integrated path.

## Verification

Passed:

- `py_compile` on changed Python files.
- `pytest benchmarks/beam/test_protocol_integrity.py -k source_pressure -q`:
  `43 passed, 3 skipped, 154 deselected`.
- Focused replay with `best_primary_once_guarded`: acceptance passed with
  `after_hits=11`, `fallback_count=0`.

Known unrelated failure:

- Full `test_protocol_integrity.py` has one BENCH-139 local-artifact-sensitive
  ranked-below diagnostic mismatch. It is outside this source-pressure slice.

## Next Move

Run a broader guarded-mode replay against the established BENCH-143 diagnostic
pool. If it holds score and runtime cost is acceptable, the next implementation
step is to either make guarded mode the score-bearing candidate or compress the
double-pass logic into a single-pass plan comparator.
