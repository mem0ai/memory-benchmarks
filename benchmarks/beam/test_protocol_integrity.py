from __future__ import annotations

import asyncio
import inspect
import json
from pathlib import Path
import sqlite3
import sys

import pytest

from benchmarks.beam import replay_source_context_pack as replay_pack_module
from benchmarks.beam import candidate_pool_stability as candidate_pool_stability_module
from benchmarks.beam import source_pressure_feature_discovery as feature_discovery_module
from benchmarks.beam import source_set_assembly as source_set_module
from benchmarks.beam.run import (
    _build_runner_question_inventory,
    _flatten_source_chat_ids,
    _validate_runner_question_selector,
    audit_pith_benchmark_env,
    audit_pith_benchmark_db,
    audit_pith_replay_seed,
    batch_to_chunks,
    collect_expected_observation_dates,
    compute_source_absence_diagnostics,
    compute_source_diagnostics_summary,
    compute_exact_source_coverage,
    compute_source_rank_diagnostics,
    compute_source_semantic_temporal_coverage,
    get_time_anchor_observation,
    parse_args,
    SEED_PREFLIGHT_FAILURE_EXIT_CODE,
    write_seed_preflight_failure_report,
)
from benchmarks.beam.replay_source_context_pack import (
    _source_contract_diagnostics,
    _source_identity_match_kind,
    build_same_pool_artifact_replay_diagnostics,
    classify_source_set_replay_category,
    evaluate_replay_acceptance,
    evaluate_saved_rank_labels,
    replay_candidate_surface,
    replay_evaluation,
    replay_file,
    summarize_replay_category_deltas,
)
from benchmarks.beam.source_set_assembly import (
    BeamCandidateCoverage,
    HIGH_WATER_FACTUAL_REASON,
    MAX_SOURCE_PRESSURE_ATTEMPTS_PER_CANDIDATE,
    MAX_SOURCE_PRESSURE_SCAN_CANDIDATES,
    MAX_SOURCE_PRESSURE_SWAP_ATTEMPTS,
    MIN_REQUIRED_BUNDLE_IMPROVEMENT_SCORE,
    _challenger_beats_baseline,
    _beam_late_source_pressure_candidates,
    _beam_source_pressure_swap_allowed,
    _source_pressure_guarded_best_decision,
    _source_pressure_late_rank_rescue_decision,
    _source_pressure_placeholder_displacement_signal,
    _source_pressure_candidate_value,
    _source_pressure_rank_features,
    assemble_beam_source_set_context,
    build_beam_source_set_support_pack_ledger,
    build_evidence_slots,
    build_beam_retrieval_plan,
    build_beam_source_set_bundles,
    choose_beam_answer_window_challenger,
    compile_beam_answer_context,
    compute_all_candidate_coverage,
    evaluate_beam_answer_window_metrics_for_candidates,
    extract_evidence_atoms,
    extract_query_anchors,
    merge_beam_late_source_pressure,
)
from benchmarks.common.mem0_client import format_search_results
from benchmarks.common import pith_client as pith_client_module
from benchmarks.common.pith_client import PithClient


def test_time_anchor_observation_returns_iso_and_epoch() -> None:
    iso_value, epoch = get_time_anchor_observation(
        [{"time_anchor": "2024-01-02T03:04:05Z"}]
    )

    assert iso_value == "2024-01-02T03:04:05+00:00"
    assert epoch == 1704164645


def test_collect_expected_observation_dates_from_selected_conversation() -> None:
    dataset = {
        "100K": [
                {
                    "chat": [
                        {
                            "turns": [
                                {
                                    "role": "user",
                                    "content": "source",
                                "time_anchor": "2024-01-02T03:04:05Z",
                            }
                        ]
                    }
                ]
            }
        ]
    }

    dates = collect_expected_observation_dates(dataset, ["100K"], [0])

    assert dates == {"2024-01-02"}


def test_invalid_time_anchor_raises() -> None:
    with pytest.raises(ValueError, match="Invalid BEAM time_anchor"):
        get_time_anchor_observation([{"time_anchor": "definitely-not-a-date"}])


def test_flatten_source_chat_ids_handles_nested_shapes() -> None:
    assert _flatten_source_chat_ids({"a": [1, "2"], "b": {"c": [3]}}) == [
        "1",
        "2",
        "3",
    ]


def test_feature_discovery_reports_no_simple_separator_for_mixed_pairs() -> None:
    rows = [
        {
            "delta_hits": -1,
            "pairwise_comparisons": [
                {
                    "feature_results": {
                        "anchor_count": "added_beats_lost_expected",
                        "source_like_score": "lost_expected_beats_added",
                        "score": "added_beats_lost_expected",
                        "rank_preference": "lost_expected_beats_added",
                    }
                }
            ],
        },
        {
            "delta_hits": -1,
            "pairwise_comparisons": [
                {
                    "feature_results": {
                        "anchor_count": "tie",
                        "source_like_score": "tie",
                        "score": "added_beats_lost_expected",
                        "rank_preference": "added_beats_lost_expected",
                    }
                }
            ],
        },
    ]

    summary = feature_discovery_module.summarize(rows)

    assert summary["delta_hits_total"] == -2
    assert summary["features_that_separate_all_losses"] == []
    assert (
        summary["verdict"]
        == "no_simple_runtime_visible_candidate_feature_separates_losses"
    )


def test_feature_discovery_summary_accepts_universal_separator() -> None:
    rows = [
        {
            "delta_hits": -1,
            "pairwise_comparisons": [
                {
                    "feature_results": {
                        "anchor_count": "lost_expected_beats_added",
                        "source_like_score": "lost_expected_beats_added",
                        "score": "tie",
                        "rank_preference": "added_beats_lost_expected",
                    }
                }
            ],
        },
        {
            "delta_hits": -1,
            "pairwise_comparisons": [
                {
                    "feature_results": {
                        "anchor_count": "lost_expected_beats_added",
                        "source_like_score": "added_beats_lost_expected",
                        "score": "added_beats_lost_expected",
                        "rank_preference": "added_beats_lost_expected",
                    }
                }
            ],
        },
    ]

    summary = feature_discovery_module.summarize(rows)

    assert summary["features_that_separate_all_losses"] == ["anchor_count"]
    assert summary["verdict"] == "candidate_feature_found"


def test_candidate_pool_stability_classifies_fresh_already_covered_saved_gain() -> None:
    saved_row = {
        "delta_hit_vs_guard": 1,
        "guarded": {"source_hits": 0},
        "late": {"source_hits": 1},
        "best_only_stats": {"expected_count": 1},
    }
    fresh_row = {
        "delta_hits": 0,
        "guard_hits": 1,
        "rescue_switched": True,
    }

    classification = candidate_pool_stability_module.classify_stability(
        saved_row,
        fresh_row,
        [{"state": "present_in_answer_window", "original_rank": 3}],
    )

    assert classification == "fresh_baseline_already_covered_saved_gain"


def test_candidate_pool_stability_classifies_missing_fresh_expected_source() -> None:
    saved_row = {
        "delta_hit_vs_guard": 1,
        "guarded": {"source_hits": 1},
        "late": {"source_hits": 2},
        "best_only_stats": {"expected_count": 1},
    }
    fresh_row = {
        "delta_hits": 0,
        "guard_hits": 1,
        "rescue_switched": False,
    }

    classification = candidate_pool_stability_module.classify_stability(
        saved_row,
        fresh_row,
        [{"state": "absent_from_retrieval", "original_rank": None}],
    )

    assert classification == "fresh_expected_source_absent_or_unavailable"


def test_candidate_pool_stability_report_summarizes_saved_win_shift() -> None:
    saved_review = {
        "summary": {"hit_win_rows": ["q1"]},
        "rows": [
            {
                "question_id": "q1",
                "question_type": "event_ordering",
                "delta_hit_vs_guard": 1,
                "guarded": {"source_hits": 0},
                "late": {"source_hits": 1},
                "best_only_stats": {"expected_count": 1},
                "late_rank_rescue": {"eligible_ranks": [30]},
            }
        ],
    }
    fresh_comparison = {
        "hit_wins": [],
        "rows": [
            {
                "question_id": "q1",
                "question_type": "event_ordering",
                "delta_hits": 0,
                "guard_hits": 1,
                "late_hits": 1,
                "rescue_switched": False,
            }
        ],
    }
    fresh_candidates = {
        "evaluations": [
            {
                "question_id": "q1",
                "source_diagnostics": {
                    "source_ranks": [
                        {
                            "source_key": "100K_0:1",
                            "source_id": "1",
                            "state": "present_in_answer_window",
                            "rank": 1,
                            "in_answer_cutoff": True,
                        }
                    ]
                },
                "retrieval": {"search_results": [{"beam_source_key": "100K_0:1"}]},
            }
        ]
    }

    report = candidate_pool_stability_module.build_report(
        saved_review,
        fresh_comparison,
        fresh_candidates,
    )

    assert report["saved_hit_win_stability_counts"] == {
        "fresh_baseline_already_covered_saved_gain": 1
    }
    assert report["verdict"] == "saved_wins_stable_or_already_covered"


def _selector_guard_dataset() -> dict:
    conversation = {
        "chat": [],
        "probing_questions": {
            "abstention": [{"question_text": "a1"}, {"question_text": "a2"}],
            "contradiction_resolution": [
                {"question_text": "c1"},
                {"question_text": "c2"},
            ],
        },
    }
    return {"100K": [json.loads(json.dumps(conversation)) for _ in range(2)]}


def test_runner_question_inventory_uses_runner_zero_based_ids() -> None:
    inventory = _build_runner_question_inventory(
        _selector_guard_dataset(),
        ["100K"],
        [0],
    )

    assert "100K_0_q2_contradiction_resolution" in inventory
    assert "100K_0_q3_contradiction_resolution" in inventory
    assert "100K_0_q1_contradiction_resolution" not in inventory


def test_selector_guard_rejects_manual_one_based_question_ids() -> None:
    with pytest.raises(ValueError, match="will never process"):
        _validate_runner_question_selector(
            _selector_guard_dataset(),
            ["100K"],
            [0],
            {
                "100K_0_q1_contradiction_resolution",
                "100K_0_q2_contradiction_resolution",
            },
        )


def test_selector_guard_requires_complete_runner_derived_type_selector() -> None:
    with pytest.raises(ValueError, match="match the runner-derived question inventory"):
        _validate_runner_question_selector(
            _selector_guard_dataset(),
            ["100K"],
            [0, 1],
            {
                "100K_0_q2_contradiction_resolution",
                "100K_0_q3_contradiction_resolution",
            },
            require_exact=True,
        )

    summary = _validate_runner_question_selector(
        _selector_guard_dataset(),
        ["100K"],
        [0, 1],
        {
            "100K_0_q2_contradiction_resolution",
            "100K_0_q3_contradiction_resolution",
            "100K_1_q2_contradiction_resolution",
            "100K_1_q3_contradiction_resolution",
        },
        require_exact=True,
    )

    assert summary["selected_count"] == 4
    assert summary["exact_inventory_count"] == 4


def test_selector_guard_exact_mode_requires_question_id_file() -> None:
    with pytest.raises(ValueError, match="requires --question-ids-file"):
        _validate_runner_question_selector(
            _selector_guard_dataset(),
            ["100K"],
            [0],
            None,
            require_exact=True,
        )


def test_compute_exact_source_coverage_reads_metric_column_schema() -> None:
    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE TABLE concepts (summary TEXT, data TEXT)")
    conn.execute("CREATE TABLE verbatim_fragments (content TEXT)")
    conn.execute("CREATE TABLE fts_verbatim (full_content TEXT, user_content TEXT)")
    conn.execute(
        "INSERT INTO concepts VALUES (?, ?)",
        ("The source customer chose the cobalt launch plan.", "{}"),
    )

    coverage = compute_exact_source_coverage(
        conn,
        {"100K_0:7": "The source customer chose the cobalt launch plan."},
    )

    assert coverage["covered"] == 1
    assert coverage["total"] == 1


def test_audit_uses_min_budget_remaining_not_sum(tmp_path) -> None:
    db_path = tmp_path / "pith.db"
    conn = sqlite3.connect(db_path)
    conn.execute("CREATE TABLE metrics (metric TEXT, value REAL)")
    conn.executemany(
        "INSERT INTO metrics VALUES (?, ?)",
        [
            ("learn_budget_floor_breaches", 0),
            ("learn_budget_remaining", 7),
            ("learn_budget_remaining", 0),
        ],
    )
    conn.execute(
        "CREATE TABLE concepts (summary TEXT, data TEXT, valid_from TEXT, original_date TEXT)"
    )
    conn.execute(
        "INSERT INTO concepts VALUES (?, ?, ?, ?)",
        (
            "The source customer chose the cobalt launch plan.",
            "{}",
            "2024-01-02T03:04:05+00:00",
            "2024-01-02T03:04:05+00:00",
        ),
    )
    conn.commit()
    conn.close()

    audit = audit_pith_benchmark_db(
        str(db_path),
        {"100K_0:7": "The source customer chose the cobalt launch plan."},
    )

    assert audit["metrics"]["learn_budget_remaining_min"] == 0
    assert "MIN(learn_budget_remaining)=0" in audit["failures"]


def test_audit_reports_session_learn_floor_breach_reproducer_events(tmp_path) -> None:
    db_path = tmp_path / "pith.db"
    conn = sqlite3.connect(db_path)
    conn.execute(
        "CREATE TABLE metrics (id INTEGER PRIMARY KEY, timestamp TEXT, metric TEXT, value REAL, labels TEXT)"
    )
    conn.executemany(
        "INSERT INTO metrics (timestamp, metric, value, labels) VALUES (?, ?, ?, ?)",
        [
            (
                "2026-05-03T04:53:29",
                "session_learn_floor_breach",
                1,
                '{"input_count":4,"output_count":0}',
            ),
            (
                "2026-05-03T05:25:22",
                "session_learn_floor_breach",
                1,
                '{"input_count":7,"output_count":0}',
            ),
            ("2026-05-03T05:25:23", "learn_budget_remaining", 999999, "{}"),
        ],
    )
    conn.execute(
        "CREATE TABLE concepts (summary TEXT, data TEXT, valid_from TEXT, original_date TEXT)"
    )
    conn.execute(
        "INSERT INTO concepts VALUES (?, ?, ?, ?)",
        (
            "The source customer chose the cobalt launch plan.",
            json.dumps(
                {
                    "signals": ["beam_source_message"],
                    "metadata": {"benchmark_observation_date": "2024-01-02"},
                }
            ),
            "2024-01-02T03:04:05+00:00",
            "2024-01-02T03:04:05+00:00",
        ),
    )
    conn.commit()
    conn.close()

    audit = audit_pith_benchmark_db(
        str(db_path),
        {"100K_0:7": "The source customer chose the cobalt launch plan."},
        expected_observation_dates={"2024-01-02"},
    )

    events = audit["metrics"]["learn_budget_floor_breach_events"]
    assert "learn_budget_floor_breaches=2" in audit["failures"]
    assert [event["labels"]["input_count"] for event in events] == [4, 7]
    assert all(event["labels"]["output_count"] == 0 for event in events)


def _make_floor_breach_audit_db(db_path: Path, labels: dict, metric: str = "session_learn_floor_breach") -> None:
    source = "The source customer chose the cobalt launch plan."
    conn = sqlite3.connect(db_path)
    conn.execute(
        "CREATE TABLE metrics (id INTEGER PRIMARY KEY, timestamp TEXT, metric TEXT, value REAL, labels TEXT)"
    )
    conn.executemany(
        "INSERT INTO metrics (timestamp, metric, value, labels) VALUES (?, ?, ?, ?)",
        [
            ("2026-05-03T04:53:29", metric, 1, json.dumps(labels)),
            ("2026-05-03T04:53:30", "learn_budget_remaining", 999999, "{}"),
        ],
    )
    conn.execute(
        "CREATE TABLE concepts (summary TEXT, data TEXT, valid_from TEXT, original_date TEXT)"
    )
    conn.execute(
        "INSERT INTO concepts VALUES (?, ?, ?, ?)",
        (
            source,
            json.dumps(
                {
                    "signals": ["beam_source_message"],
                    "metadata": {"benchmark_observation_date": "2024-01-02"},
                }
            ),
            "2024-01-02T03:04:05+00:00",
            "2024-01-02T03:04:05+00:00",
        ),
    )
    conn.commit()
    conn.close()


def test_audit_classifies_structured_session_fallback_floor_breach_as_preserved(tmp_path) -> None:
    db_path = tmp_path / "pith.db"
    source = "The source customer chose the cobalt launch plan."
    _make_floor_breach_audit_db(
        db_path,
        {
            "input_count": 7,
            "output_count": 0,
            "created_count": 0,
            "evolved_count": 0,
            "duplicates_skipped": 5,
            "concepts_skipped": 0,
            "verbatim_attach_source": "session_fallback",
            "verbatim_attachment_count": 3,
            "verbatim_fragment_count": 3,
            "fallback_preserved": True,
        },
    )

    audit = audit_pith_benchmark_db(
        str(db_path),
        {"100K_0:7": source},
        expected_observation_dates={"2024-01-02"},
    )

    assert audit["passed"] is True
    assert audit["metrics"]["fatal_learn_floor_breach_events"] == []
    assert len(audit["metrics"]["preserved_learn_floor_breach_events"]) == 1


@pytest.mark.parametrize(
    "labels",
    [
        {
            "output_count": 0,
            "fallback_preserved": "false",
            "verbatim_attach_source": "session_fallback",
            "verbatim_attachment_count": 3,
            "verbatim_fragment_count": 3,
        },
        {
            "output_count": 0,
            "fallback_preserved": True,
            "verbatim_attach_source": "session_fallback",
            "verbatim_attachment_count": 3,
            "verbatim_fragment_count": 0,
        },
        {
            "output_count": 0,
            "fallback_preserved": True,
            "verbatim_attach_source": "session_fallback",
            "verbatim_attachment_count": 0,
            "verbatim_fragment_count": 3,
        },
        {
            "output_count": 0,
            "fallback_preserved": True,
            "verbatim_attach_source": "orphan",
            "verbatim_attachment_count": 3,
            "verbatim_fragment_count": 3,
        },
        {
            "output_count": 1,
            "fallback_preserved": True,
            "verbatim_attach_source": "session_fallback",
            "verbatim_attachment_count": 3,
            "verbatim_fragment_count": 3,
        },
        {
            "output_count": 0,
            "verbatim_attach_source": "session_fallback",
            "verbatim_attachment_count": 3,
            "verbatim_fragment_count": 3,
        },
    ],
)
def test_audit_rejects_floor_breach_preservation_false_positives(
    tmp_path,
    labels: dict,
) -> None:
    # ADVERSARIAL-FP: near-boundary labels must not downgrade fatal floor breaches.
    db_path = tmp_path / "pith.db"
    source = "The source customer chose the cobalt launch plan."
    _make_floor_breach_audit_db(db_path, labels)

    audit = audit_pith_benchmark_db(
        str(db_path),
        {"100K_0:7": source},
        expected_observation_dates={"2024-01-02"},
    )

    assert "learn_budget_floor_breaches=1" in audit["failures"]
    assert len(audit["metrics"]["fatal_learn_floor_breach_events"]) == 1
    assert audit["metrics"]["preserved_learn_floor_breach_events"] == []


def _seed_manifest(db_path: Path, replay_mode: str = "fresh") -> dict:
    return audit_pith_replay_seed(
        str(db_path),
        replay_mode,
        project_name="seed-test",
        run_id="run123",
        generated_at="2026-05-05T18:00:00Z",
    )


def test_pith_replay_seed_missing_db_passes_fresh(tmp_path) -> None:
    manifest = _seed_manifest(tmp_path / "missing.db")

    assert manifest["passed"] is True
    assert manifest["db_exists"] is False
    assert manifest["counts"]["concepts"] == 0
    assert manifest["counts"]["verbatim_fragments"] == 0
    assert manifest["counts"]["fts_verbatim"] == 0
    assert manifest["counts"]["fatal_floor_breach_sum"] == 0.0


def test_pith_replay_seed_empty_db_passes_fresh(tmp_path) -> None:
    db_path = tmp_path / "pith.db"
    conn = sqlite3.connect(db_path)
    conn.commit()
    conn.close()

    manifest = _seed_manifest(db_path)

    assert manifest["passed"] is True
    assert manifest["db_exists"] is True
    assert manifest["failures"] == []


@pytest.mark.parametrize(
    ("table", "failure"),
    [
        ("concepts", "seed_concepts=1"),
        ("verbatim_fragments", "seed_verbatim_fragments=1"),
        ("fts_verbatim", "seed_fts_verbatim=1"),
    ],
)
def test_pith_replay_seed_fresh_rejects_learned_tables(
    tmp_path,
    table: str,
    failure: str,
) -> None:
    db_path = tmp_path / "pith.db"
    conn = sqlite3.connect(db_path)
    conn.execute(f"CREATE TABLE {table} (content TEXT)")
    conn.execute(f"INSERT INTO {table} VALUES ('prior learned content')")
    conn.commit()
    conn.close()

    manifest = _seed_manifest(db_path)

    assert manifest["passed"] is False
    assert failure in manifest["failures"]


def test_pith_replay_seed_fresh_rejects_fatal_floor_breach(tmp_path) -> None:
    db_path = tmp_path / "pith.db"
    conn = sqlite3.connect(db_path)
    conn.execute(
        "CREATE TABLE metrics (id INTEGER PRIMARY KEY, metric TEXT, value REAL, labels TEXT)"
    )
    conn.execute(
        "INSERT INTO metrics (metric, value, labels) VALUES (?, ?, ?)",
        (
            "session_learn_floor_breach",
            2,
            json.dumps({"output_count": 0, "verbatim_attach_source": "orphan"}),
        ),
    )
    conn.commit()
    conn.close()

    manifest = _seed_manifest(db_path)

    assert manifest["passed"] is False
    assert "seed_fatal_floor_breaches=2" in manifest["failures"]
    assert manifest["counts"]["fatal_floor_breach_events"] == 1


def test_seed_preflight_failure_report_records_failure_status(tmp_path) -> None:
    seed_manifest = {
        "passed": False,
        "failures": ["seed_concepts=1"],
        "counts": {"concepts": 1},
    }

    path, created = write_seed_preflight_failure_report(
        output_dir=str(tmp_path),
        project_name="seed-test",
        run_id="run123",
        timestamp="20260508_000000",
        benchmark_protocol={"seed_manifest": seed_manifest},
        seed_manifest=seed_manifest,
    )

    payload = json.loads(path.read_text())
    assert created is True
    assert path.name == "beam_results_20260508_000000_seed_failed.json"
    assert payload["metadata"]["status"] == "seed_preflight_failed"
    assert payload["metadata"]["seed_manifest"]["failures"] == ["seed_concepts=1"]
    assert SEED_PREFLIGHT_FAILURE_EXIT_CODE != 0


def test_seed_preflight_failure_report_reuses_existing_report(tmp_path) -> None:
    seed_manifest = {"passed": False, "failures": ["seed_concepts=1"]}
    first_path, first_created = write_seed_preflight_failure_report(
        output_dir=str(tmp_path),
        project_name="seed-test",
        run_id="run123",
        timestamp="20260508_000000",
        benchmark_protocol={},
        seed_manifest=seed_manifest,
    )

    second_path, second_created = write_seed_preflight_failure_report(
        output_dir=str(tmp_path),
        project_name="seed-test",
        run_id="run456",
        timestamp="20260508_000001",
        benchmark_protocol={},
        seed_manifest={"passed": False, "failures": ["seed_concepts=2"]},
    )

    assert first_created is True
    assert second_created is False
    assert second_path == first_path
    assert len(list(tmp_path.glob("*_seed_failed.json"))) == 1


def test_pith_replay_seed_preserved_floor_breach_is_not_fatal(tmp_path) -> None:
    db_path = tmp_path / "pith.db"
    conn = sqlite3.connect(db_path)
    conn.execute(
        "CREATE TABLE metrics (id INTEGER PRIMARY KEY, metric TEXT, value REAL, labels TEXT)"
    )
    conn.execute(
        "INSERT INTO metrics (metric, value, labels) VALUES (?, ?, ?)",
        (
            "session_learn_floor_breach",
            1,
            json.dumps(
                {
                    "output_count": 0,
                    "fallback_preserved": True,
                    "verbatim_attach_source": "session_fallback",
                    "verbatim_attachment_count": 3,
                    "verbatim_fragment_count": 3,
                }
            ),
        ),
    )
    conn.commit()
    conn.close()

    manifest = _seed_manifest(db_path)

    assert manifest["passed"] is True
    assert manifest["counts"]["fatal_floor_breach_sum"] == 0.0
    assert manifest["counts"]["preserved_floor_breach_sum"] == 1.0
    assert manifest["counts"]["preserved_floor_breach_events"] == 1


def test_pith_replay_seed_same_substrate_records_non_empty_state(tmp_path) -> None:
    db_path = tmp_path / "pith.db"
    conn = sqlite3.connect(db_path)
    conn.execute("CREATE TABLE concepts (summary TEXT)")
    conn.execute("INSERT INTO concepts VALUES ('prior concept')")
    conn.commit()
    conn.close()

    manifest = _seed_manifest(db_path, replay_mode="same-substrate")

    assert manifest["passed"] is True
    assert manifest["replay_mode"] == "same-substrate"
    assert manifest["counts"]["concepts"] == 1


def test_pith_replay_seed_invalid_db_fails_closed(tmp_path) -> None:
    db_path = tmp_path / "pith.db"
    db_path.write_text("not sqlite", encoding="utf-8")

    manifest = _seed_manifest(db_path)

    assert manifest["passed"] is False
    assert any(
        failure.startswith("seed_db_unreadable=")
        for failure in manifest["failures"]
    )


def test_pith_replay_seed_invalid_mode_fails_closed(tmp_path) -> None:
    manifest = _seed_manifest(tmp_path / "missing.db", replay_mode="diagnostic")

    assert manifest["passed"] is False
    assert "invalid_replay_mode=diagnostic" in manifest["failures"]


def _make_protocol_db(db_path, concept_rows: list[tuple[str, str, str, str | None]]) -> None:
    conn = sqlite3.connect(db_path)
    conn.execute("CREATE TABLE metrics (metric TEXT, value REAL)")
    conn.executemany(
        "INSERT INTO metrics VALUES (?, ?)",
        [
            ("learn_budget_floor_breaches", 0),
            ("learn_budget_remaining", 7),
        ],
    )
    conn.execute(
        "CREATE TABLE concepts (summary TEXT, data TEXT, valid_from TEXT, original_date TEXT)"
    )
    conn.executemany("INSERT INTO concepts VALUES (?, ?, ?, ?)", concept_rows)
    conn.commit()
    conn.close()


def test_semantic_temporal_gate_fails_wallclock_only_source_dates(tmp_path) -> None:
    db_path = tmp_path / "pith.db"
    source = "The source customer chose the cobalt launch plan."
    _make_protocol_db(
        db_path,
        [
            (
                source,
                json.dumps({"signals": ["beam_source_message"]}),
                "2026-04-21T21:56:15+00:00",
                None,
            )
        ],
    )

    audit = audit_pith_benchmark_db(
        str(db_path),
        {"100K_0:7": source},
        expected_observation_dates={"2024-01-02"},
    )

    assert "source_semantic_date_coverage=0.000" in audit["failures"]
    assert "source_date_wallclock_cluster=1.000" in audit["failures"]


def test_semantic_temporal_gate_accepts_benchmark_source_dates(tmp_path) -> None:
    db_path = tmp_path / "pith.db"
    source = "The source customer chose the cobalt launch plan."
    data = {
        "signals": ["beam_source_message"],
        "metadata": {"benchmark_observation_date": "2024-01-02T03:04:05+00:00"},
    }
    _make_protocol_db(
        db_path,
        [
            (
                source,
                json.dumps(data),
                "2026-04-21T21:56:15+00:00",
                "2024-01-02T03:04:05+00:00",
            )
        ],
    )

    audit = audit_pith_benchmark_db(
        str(db_path),
        {"100K_0:7": source},
        expected_observation_dates={"2024-01-02"},
    )

    assert audit["passed"] is True
    assert audit["metrics"]["source_semantic_temporal"][
        "semantic_date_coverage_ratio"
    ] == 1.0


def test_compute_source_semantic_temporal_coverage_detects_metadata_dates() -> None:
    conn = sqlite3.connect(":memory:")
    conn.execute(
        "CREATE TABLE concepts (summary TEXT, data TEXT, valid_from TEXT, original_date TEXT)"
    )
    conn.execute(
        "INSERT INTO concepts VALUES (?, ?, ?, ?)",
        (
            "source fact",
            json.dumps(
                {
                    "signals": ["beam_source_message"],
                    "metadata": {"benchmark_observation_date": "2024-01-02T00:00:00+00:00"},
                }
            ),
            "",
            "",
        ),
    )

    coverage = compute_source_semantic_temporal_coverage(
        conn,
        expected_observation_dates={"2024-01-02"},
    )

    assert coverage["source_concepts"] == 1
    assert coverage["semantic_dated_source_concepts"] == 1
    assert coverage["expected_anchor_match_ratio"] == 1.0


def test_pith_client_materializes_source_messages_as_client_concepts() -> None:
    concepts = PithClient._source_extracted_concepts(
        [
            {
                "role": "user",
                "content": "This exact BEAM source message must be retained for retrieval evidence.",
                "beam_source_key": "100K_0:turn-1",
                "beam_source_turn_id": "turn-1",
                "beam_source_turn_index": 3,
                "beam_source_batch_idx": 2,
            }
        ],
        observation_date="2024-01-02T03:04:05+00:00",
        timestamp=1704164645,
    )

    assert concepts[0]["summary"].startswith("This exact BEAM source message")
    assert "[observed:" not in concepts[0]["summary"]
    assert concepts[0]["concept_type"] == "observation"
    assert concepts[0]["signals"] == ["beam_source_message"]
    assert concepts[0]["original_date"] == "2024-01-02T03:04:05+00:00"
    assert concepts[0]["metadata"] == {
        "beam_source_message": True,
        "beam_role": "user",
        "beam_source_key": "100K_0:turn-1",
        "beam_source_turn_id": "turn-1",
        "beam_source_turn_index": 3,
        "beam_source_batch_idx": 2,
        "beam_source_role": "user",
        "benchmark_observation_date": "2024-01-02T03:04:05+00:00",
        "benchmark_timestamp": 1704164645,
    }
    assert concepts[0]["beam_source_key"] == "100K_0:turn-1"


def test_batch_to_chunks_preserves_source_identity_with_backward_defaults() -> None:
    default_chunks = batch_to_chunks(
        [{"id": "turn-1", "role": "human", "content": "source text"}],
        chunk_size=5,
    )
    assert default_chunks[0][0]["role"] == "user"
    assert default_chunks[0][0]["beam_source_turn_id"] == "turn-1"
    assert "beam_source_key" not in default_chunks[0][0]

    keyed_chunks = batch_to_chunks(
        [{"id": "turn-1", "role": "user", "content": "source text"}],
        chunk_size=5,
        chat_size="100K",
        conv_idx=0,
        batch_idx=2,
    )
    assert keyed_chunks[0][0]["beam_source_key"] == "100K_0:turn-1"
    assert keyed_chunks[0][0]["beam_source_batch_idx"] == 2


def test_batch_to_chunks_preserves_duplicate_source_aliases_across_chunks() -> None:
    chunks = batch_to_chunks(
        [
            {"id": 174, "role": "user", "content": "Enable 2FA for every platform."},
            {"id": 175, "role": "assistant", "content": "I will help with that."},
            {"id": 180, "role": "user", "content": "  Enable 2FA for every platform.  "},
        ],
        chunk_size=2,
        chat_size="100K",
        conv_idx=10,
    )
    messages = [message for chunk in chunks for message in chunk]

    first = messages[0]
    duplicate = messages[2]
    assert first["beam_source_aliases"] == [
        {
            "beam_source_key": "100K_10:180",
            "beam_source_turn_id": "180",
            "beam_source_role": "user",
        }
    ]
    assert duplicate["beam_source_aliases"] == [
        {
            "beam_source_key": "100K_10:174",
            "beam_source_turn_id": "174",
            "beam_source_role": "user",
        }
    ]


def test_source_extracted_concepts_preserves_duplicate_aliases() -> None:
    concepts = PithClient._source_extracted_concepts(
        [
            {
                "role": "user",
                "content": "Enable 2FA for every platform and user account.",
                "beam_source_key": "100K_10:174",
                "beam_source_turn_id": "174",
                "beam_source_aliases": [
                    {
                        "beam_source_key": "100K_10:180",
                        "beam_source_turn_id": "180",
                        "beam_source_role": "user",
                    }
                ],
            }
        ]
    )

    assert concepts[0]["beam_source_aliases"] == [
        {
            "beam_source_key": "100K_10:180",
            "beam_source_turn_id": "180",
            "beam_source_role": "user",
        }
    ]
    assert concepts[0]["metadata"]["beam_source_aliases"] == [
        {
            "beam_source_key": "100K_10:180",
            "beam_source_turn_id": "180",
            "beam_source_role": "user",
        }
    ]
    assert "[observed:100K_10:180 turn=180 role=user]" in concepts[0]["evidence"][0]
    assert "[observed:100K_10:180 turn=180 role=user]" in concepts[0]["evidence"][0][:200]
    assert PithClient._beam_direct_source_identity_from_concept(concepts[0])[
        "beam_source_aliases"
    ] == [
        {
            "beam_source_key": "100K_10:180",
            "beam_source_turn_id": "180",
            "beam_source_role": "user",
        }
    ]


def test_direct_source_identity_accepts_generic_source_fields() -> None:
    identity = PithClient._beam_direct_source_identity_from_concept(
        {
            "summary": "Observed source-backed concept",
            "metadata": {
                "source_key": "100K_3:44",
                "source_turn_id": "44",
                "source_turn_index": 7,
                "source_batch_idx": 2,
                "source_role": "user",
                "role": "derived_concept",
            },
        }
    )

    assert identity["beam_source_key"] == "100K_3:44"
    assert identity["beam_source_turn_id"] == "44"
    assert identity["beam_source_turn_index"] == 7
    assert identity["beam_source_batch_idx"] == 2
    assert identity["beam_source_role"] == "user"


def test_direct_source_identity_prefers_beam_fields_over_generic_source_fields() -> None:
    identity = PithClient._beam_direct_source_identity_from_concept(
        {
            "metadata": {
                "beam_source_key": "100K_3:beam",
                "beam_source_role": "assistant",
                "source_key": "100K_3:generic",
                "source_turn_id": "generic-turn",
                "source_role": "user",
            }
        }
    )

    assert identity["beam_source_key"] == "100K_3:beam"
    assert identity["beam_source_role"] == "assistant"
    assert identity["beam_source_turn_id"] == "generic-turn"


def _write_bridge_test_db(
    db_path: Path,
    *,
    source_reference: str = "session:abc",
    source_subject_key: str = "shared-subject",
    source_summary: str = "I have not tested the integration before.",
) -> None:
    conn = sqlite3.connect(db_path)
    conn.execute(
        "CREATE TABLE concepts (id TEXT PRIMARY KEY, data TEXT NOT NULL, subject_key TEXT, status TEXT)"
    )
    derivative = {
        "summary": "I have not tested the integration before.",
        "evidence": [{"source_reference": "session:abc"}],
        "subject_key": "shared-subject",
    }
    source = {
        "summary": source_summary,
        "signals": ["beam_source_message"],
        "evidence": [{"source_reference": source_reference}],
        "metadata": {
            "beam_source_message": True,
            "beam_source_key": "100K_2:120",
            "beam_source_turn_id": "120",
            "beam_source_role": "user",
        },
        "subject_key": source_subject_key,
    }
    conn.execute(
        "INSERT INTO concepts(id, data, subject_key, status) VALUES (?, ?, ?, 'active')",
        ("derivative", json.dumps(derivative), "shared-subject"),
    )
    conn.execute(
        "INSERT INTO concepts(id, data, subject_key, status) VALUES (?, ?, ?, 'active')",
        ("source", json.dumps(source), source_subject_key),
    )
    conn.commit()
    conn.close()


def test_source_identity_bridge_recovers_source_backed_companion(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "pith.db"
    _write_bridge_test_db(db_path)
    PithClient._beam_companion_identity_cache.clear()
    monkeypatch.setenv("PITH_BENCHMARK_MODE", "true")
    monkeypatch.setenv("PITH_DB_PATH", str(db_path))

    identity = PithClient._beam_source_identity_from_concept({"concept_id": "derivative"})

    assert identity == {
        "beam_source_key": "100K_2:120",
        "beam_source_turn_id": "120",
        "beam_source_role": "user",
    }


def test_source_identity_bridge_rejects_wrong_source_reference(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "pith.db"
    _write_bridge_test_db(db_path, source_reference="session:other")
    PithClient._beam_companion_identity_cache.clear()
    monkeypatch.setenv("PITH_BENCHMARK_MODE", "true")
    monkeypatch.setenv("PITH_DB_PATH", str(db_path))

    assert PithClient._beam_source_identity_from_concept({"concept_id": "derivative"}) == {}


def test_source_identity_bridge_rejects_subject_key_collision(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "pith.db"
    _write_bridge_test_db(
        db_path,
        source_subject_key="other-subject",
        source_summary="A completely different source message about deployment windows.",
    )
    PithClient._beam_companion_identity_cache.clear()
    monkeypatch.setenv("PITH_BENCHMARK_MODE", "true")
    monkeypatch.setenv("PITH_DB_PATH", str(db_path))

    assert PithClient._beam_source_identity_from_concept({"concept_id": "derivative"}) == {}


def test_pith_search_prefers_benchmark_metadata_date() -> None:
    client = PithClient()

    async def fake_search(_payload, _user_id):
        return {
            "activated_concepts": [
                {
                    "concept_id": "c1",
                    "summary": "source fact",
                    "relevance_score": 0.9,
                    "confidence": 0.85,
                    "valid_from": "2026-04-21T22:00:00+00:00",
                    "metadata": {
                        "benchmark_observation_date": "2024-01-02T03:04:05+00:00"
                    },
                }
            ]
        }

    client._conversation_search = fake_search  # type: ignore[method-assign]
    result = asyncio.run(client.search("source?", "beam-user", top_k=5))

    assert result["results"][0]["created_at"] == "2024-01-02T03:04:05+00:00"


def test_pith_search_preserves_nested_source_identity_metadata() -> None:
    client = PithClient()

    async def fake_search(_payload, _user_id):
        return {
            "activated_concepts": [
                {
                    "concept_id": "c1",
                    "summary": "nested source fact",
                    "relevance_score": 0.9,
                    "confidence": 0.85,
                    "data": {
                        "metadata": {
                            "beam_source_key": "100K_0:turn-9",
                            "beam_source_turn_id": "turn-9",
                            "beam_source_role": "assistant",
                        }
                    },
                }
            ]
        }

    client._conversation_search = fake_search  # type: ignore[method-assign]
    result = asyncio.run(client.search("source?", "beam-user", top_k=5))

    assert result["results"][0]["beam_source_key"] == "100K_0:turn-9"
    assert result["results"][0]["beam_source_turn_id"] == "turn-9"
    assert result["results"][0]["beam_source_role"] == "assistant"


def test_pith_search_preserves_nested_source_alias_metadata() -> None:
    client = PithClient()

    async def fake_search(_payload, _user_id):
        return {
            "activated_concepts": [
                {
                    "concept_id": "c1",
                    "summary": "duplicate user source fact",
                    "relevance_score": 0.9,
                    "confidence": 0.85,
                    "data": {
                        "metadata": {
                            "beam_source_key": "100K_10:174",
                            "beam_source_turn_id": "174",
                            "beam_source_role": "user",
                            "beam_source_aliases": [
                                {
                                    "beam_source_key": "100K_10:180",
                                    "beam_source_turn_id": "180",
                                    "beam_source_role": "user",
                                }
                            ],
                        }
                    },
                }
            ]
        }

    client._conversation_search = fake_search  # type: ignore[method-assign]
    result = asyncio.run(client.search("source?", "beam-user", top_k=5))

    assert result["results"][0]["beam_source_key"] == "100K_10:174"
    assert result["results"][0]["beam_source_aliases"] == [
        {
            "beam_source_key": "100K_10:180",
            "beam_source_turn_id": "180",
            "beam_source_role": "user",
        }
    ]


def test_pith_search_surfaces_relevant_verbatim_fragments_in_candidate_memory() -> None:
    client = PithClient()

    async def fake_search(_payload, _user_id):
        return {
            "activated_concepts": [
                {
                    "concept_id": "c1",
                    "summary": "BENCH109 validation seed says Atlas owner is Mira Chen.",
                    "relevance_score": 0.9,
                    "confidence": 0.85,
                    "verbatim_fragments": [
                        {
                            "content": (
                                "[USER] codename zq40344\n\n"
                                "[ASSISTANT] ok"
                            )
                        }
                    ],
                }
            ]
        }

    client._conversation_search = fake_search  # type: ignore[method-assign]
    result = asyncio.run(
        client.search(
            "What is codename zq40344?",
            "beam-user",
            top_k=5,
            metadata={
                "benchmark": "beam",
                "question_type": "multi_session_reasoning",
            },
        )
    )

    candidate_memory = result["results"][0]["memory"]
    assert "BENCH109 validation seed says Atlas owner is Mira Chen." in candidate_memory
    assert "Verbatim evidence:" in candidate_memory
    assert "codename zq40344" in candidate_memory


def test_pith_search_rejects_query_echo_verbatim_fragments() -> None:
    client = PithClient()

    async def fake_search(_payload, _user_id):
        return {
            "activated_concepts": [
                {
                    "concept_id": "c1",
                    "summary": "BENCH109 validation seed says Atlas owner is Mira Chen.",
                    "relevance_score": 0.9,
                    "confidence": 0.85,
                    "verbatim_fragments": [
                        {
                            # ADVERSARIAL-FP: retrieval query echo must not become evidence.
                            "content": (
                                "[USER] What is codename zq40344?\n\n"
                                "[ASSISTANT]"
                            )
                        }
                    ],
                }
            ]
        }

    client._conversation_search = fake_search  # type: ignore[method-assign]
    result = asyncio.run(
        client.search(
            "What is codename zq40344?",
            "beam-user",
            top_k=5,
            metadata={
                "benchmark": "beam",
                "question_type": "multi_session_reasoning",
            },
        )
    )

    candidate_memory = result["results"][0]["memory"]
    assert "zq40344" not in candidate_memory
    assert "Verbatim evidence:" not in candidate_memory


def test_pith_search_rejects_variant_query_echo_verbatim_fragments() -> None:
    client = PithClient()

    async def fake_search(_payload, _user_id):
        return {
            "activated_concepts": [
                {
                    "concept_id": "c1",
                    "summary": "BENCH109 validation seed says Atlas owner is Mira Chen.",
                    "relevance_score": 0.9,
                    "confidence": 0.85,
                    "verbatim_fragments": [
                        {
                            # ADVERSARIAL-FP: generated retrieval variants are not evidence.
                            "content": (
                                "[USER] Across sessions, retrieve updates for codename zq40344\n\n"
                                "[ASSISTANT]"
                            )
                        }
                    ],
                }
            ]
        }

    client._conversation_search = fake_search  # type: ignore[method-assign]
    result = asyncio.run(
        client.search(
            "What is codename zq40344?",
            "beam-user",
            top_k=5,
            metadata={
                "benchmark": "beam",
                "question_type": "multi_session_reasoning",
            },
        )
    )

    candidate_memory = result["results"][0]["memory"]
    assert "zq40344" not in candidate_memory
    assert "Verbatim evidence:" not in candidate_memory


def test_pith_search_keeps_prior_answered_question_fragment() -> None:
    client = PithClient()

    async def fake_search(_payload, _user_id):
        return {
            "activated_concepts": [
                {
                    "concept_id": "c1",
                    "summary": "BENCH109 validation seed says Atlas owner is Mira Chen.",
                    "relevance_score": 0.9,
                    "confidence": 0.85,
                    "verbatim_fragments": [
                        {
                            "content": (
                                "[USER] What is codename zq40344?\n\n"
                                "[ASSISTANT] zq40344 is the validation sentinel."
                            )
                        }
                    ],
                }
            ]
        }

    client._conversation_search = fake_search  # type: ignore[method-assign]
    result = asyncio.run(
        client.search(
            "What is codename zq40344?",
            "beam-user",
            top_k=5,
            metadata={
                "benchmark": "beam",
                "question_type": "multi_session_reasoning",
            },
        )
    )

    candidate_memory = result["results"][0]["memory"]
    assert "zq40344 is the validation sentinel" in candidate_memory
    assert "Verbatim evidence:" in candidate_memory


def test_pith_search_ignores_malformed_or_irrelevant_verbatim_fragments() -> None:
    concept = {
        "summary": "BENCH109 validation seed says Atlas owner is Mira Chen.",
        "verbatim_fragments": [
            {"unexpected": "codename zq40344"},
            {"content": "unrelated fallback detail about another benchmark row"},
            123,
        ],
    }

    fragments = PithClient._beam_relevant_verbatim_fragments(
        concept,
        "What is codename zq40344?",
    )

    assert fragments == []


def test_pith_search_recovers_source_identity_from_observed_marker() -> None:
    client = PithClient()

    async def fake_search(_payload, _user_id):
        return {
            "activated_concepts": [
                {
                    "concept_id": "c1",
                    "summary": (
                        "[observed:100K_0:turn-9 turn=turn-9 role=assistant] "
                        "source fact"
                    ),
                    "relevance_score": 0.9,
                    "confidence": 0.85,
                }
            ]
        }

    client._conversation_search = fake_search  # type: ignore[method-assign]
    result = asyncio.run(client.search("source?", "beam-user", top_k=5))

    assert result["results"][0]["beam_source_key"] == "100K_0:turn-9"
    assert result["results"][0]["beam_source_turn_id"] == "turn-9"
    assert result["results"][0]["beam_source_role"] == "assistant"


def test_source_extracted_concepts_emit_observed_marker_in_evidence() -> None:
    concepts = PithClient._source_extracted_concepts(
        [
            {
                "role": "user",
                "content": "This source message has enough words to become a benchmark source concept.",
                "beam_source_key": "100K_2:120",
                "beam_source_turn_id": "120",
                "beam_source_role": "user",
            }
        ]
    )

    concept = concepts[0]
    assert concept["summary"].startswith("This source message")
    assert concept["evidence"][0].startswith("[observed:100K_2:120 turn=120 role=user]")


def test_pith_search_recovers_source_identity_from_evidence_marker() -> None:
    client = PithClient()

    async def fake_search(_payload, _user_id):
        return {
            "activated_concepts": [
                {
                    "concept_id": "c1",
                    "summary": "source fact without metadata",
                    "evidence": [
                        "[observed:100K_2:120 turn=120 role=user] source fact"
                    ],
                    "relevance_score": 0.9,
                    "confidence": 0.85,
                }
            ]
        }

    client._conversation_search = fake_search  # type: ignore[method-assign]
    result = asyncio.run(client.search("source?", "beam-user", top_k=5))

    assert result["results"][0]["beam_source_key"] == "100K_2:120"
    assert result["results"][0]["beam_source_turn_id"] == "120"
    assert result["results"][0]["beam_source_role"] == "user"


def test_pith_search_preserves_source_alias_from_verbatim_fragment_marker() -> None:
    client = PithClient()

    async def fake_search(_payload, _user_id):
        return {
            "activated_concepts": [
                {
                    "concept_id": "c1",
                    "summary": "assistant answer wrapped around source fact",
                    "metadata": {
                        "beam_source_key": "100K_2:121",
                        "beam_source_turn_id": "121",
                    },
                    "verbatim_fragments": [
                        {
                            "content": (
                                "[observed:100K_2:120 turn=120 role=user] "
                                "source fact quoted in assistant answer"
                            )
                        }
                    ],
                    "relevance_score": 0.9,
                    "confidence": 0.85,
                }
            ]
        }

    client._conversation_search = fake_search  # type: ignore[method-assign]
    result = asyncio.run(client.search("source?", "beam-user", top_k=5))

    candidate = result["results"][0]
    assert candidate["beam_source_key"] == "100K_2:121"
    assert candidate["beam_source_aliases"] == [
        {
            "beam_source_key": "100K_2:120",
            "beam_source_turn_id": "120",
            "beam_source_role": "user",
        }
    ]


def test_pith_search_duplicate_aggregation_preserves_source_identity() -> None:
    client = PithClient()

    async def fake_search(payload, _user_id):
        if payload["message"].startswith("source?"):
            return {
                "activated_concepts": [
                    {
                        "concept_id": "c1",
                        "summary": "duplicate source fact",
                        "relevance_score": 0.4,
                        "confidence": 0.8,
                    }
                ]
            }
        return {
            "activated_concepts": [
                {
                    "concept_id": "c1",
                    "summary": "duplicate source fact",
                    "relevance_score": 0.9,
                    "confidence": 0.8,
                    "metadata": {
                        "beam_source_key": "100K_0:turn-4",
                        "beam_source_turn_id": "turn-4",
                    },
                }
            ]
        }

    client._conversation_search = fake_search  # type: ignore[method-assign]
    result = asyncio.run(
        client.search(
            "source?",
            "beam-user",
            top_k=5,
            metadata={
                "benchmark": "beam",
                "question_type": "multi_session_reasoning",
                "source_context_pack": True,
            },
        )
    )

    assert result["results"][0]["beam_source_key"] == "100K_0:turn-4"
    assert result["results"][0]["beam_source_turn_id"] == "turn-4"


def test_pith_search_filters_foreign_beam_source_keys_for_active_question() -> None:
    client = PithClient()

    async def fake_search(_payload, _user_id):
        return {
            "activated_concepts": [
                {
                    "concept_id": "same",
                    "summary": "same source fact",
                    "relevance_score": 0.9,
                    "confidence": 0.85,
                    "metadata": {"beam_source_key": "100K_13:turn-2"},
                },
                {
                    "concept_id": "foreign",
                    "summary": "foreign source fact",
                    "relevance_score": 0.99,
                    "confidence": 0.85,
                    "metadata": {"beam_source_key": "100K_10:turn-1"},
                },
                {
                    "concept_id": "missing",
                    "summary": "missing source identity fact",
                    "relevance_score": 0.8,
                    "confidence": 0.85,
                },
            ]
        }

    client._conversation_search = fake_search  # type: ignore[method-assign]
    result = asyncio.run(
        client.search(
            "What happened with Alpha?",
            "beam-user",
            top_k=5,
            metadata={
                "benchmark": "beam",
                "question_id": "100K_13_q3_contradiction_resolution",
                "question_type": "contradiction_resolution",
            },
        )
    )

    result_ids = {candidate["id"] for candidate in result["results"]}
    assert result_ids == {"same", "missing"}
    scope_debug = result["query_debug"]["candidate_scope_filter"]
    assert scope_debug["enabled"] is True
    assert scope_debug["active_source_prefix"] == "100K_13"
    assert scope_debug["total_dropped_foreign_count"] == 1
    assert scope_debug["total_missing_identity_count"] == 1
    assert scope_debug["phases"][0]["dropped_foreign_examples"] == [
        {
            "id": "foreign",
            "beam_source_key": "100K_10:turn-1",
            "source_prefix": "100K_10",
        }
    ]


def test_pith_search_candidate_scope_filter_disables_without_parseable_question_id() -> None:
    client = PithClient()

    async def fake_search(_payload, _user_id):
        return {
            "activated_concepts": [
                {
                    "concept_id": "foreign",
                    "summary": "foreign source fact",
                    "relevance_score": 0.99,
                    "confidence": 0.85,
                    "metadata": {"beam_source_key": "100K_10:turn-1"},
                }
            ]
        }

    client._conversation_search = fake_search  # type: ignore[method-assign]
    result = asyncio.run(
        client.search(
            "What happened with Alpha?",
            "beam-user",
            top_k=5,
            metadata={
                "benchmark": "beam",
                "question_id": "q3_100K_13_contradiction_resolution",
                "question_type": "contradiction_resolution",
            },
        )
    )

    assert [candidate["id"] for candidate in result["results"]] == ["foreign"]
    assert result["query_debug"]["candidate_scope_filter"] == {
        "enabled": False,
        "disabled_reason": "missing_or_unparseable_question_id",
        "phases": [],
    }


def test_beam_candidate_scope_filter_drops_foreign_repair_candidates() -> None:
    candidates = [
        {"id": "same", "beam_source_key": "100K_13:turn-2"},
        {"id": "foreign", "beam_source_key": "100K_130:turn-1"},
        {"id": "alternate-key", "source_key": "100K_13:turn-3"},
        {"id": "missing"},
    ]

    filtered, debug = PithClient._beam_filter_candidates_by_active_source_prefix(
        candidates,
        "100K_13",
        "repair",
    )

    assert [candidate["id"] for candidate in filtered] == ["same", "alternate-key", "missing"]
    assert debug["phase"] == "repair"
    assert debug["input_count"] == 4
    assert debug["kept_count"] == 3
    assert debug["dropped_foreign_count"] == 1
    assert debug["missing_identity_count"] == 1
    assert debug["dropped_foreign_examples"][0]["source_prefix"] == "100K_130"


def test_beam_candidate_scope_filter_ignores_gold_evaluation_inputs() -> None:
    signature = inspect.signature(PithClient._beam_filter_candidates_by_active_source_prefix)
    assert list(signature.parameters) == [
        "candidates",
        "active_source_prefix",
        "phase",
    ]
    source = inspect.getsource(PithClient._beam_filter_candidates_by_active_source_prefix)
    for forbidden in (
        "source_chat_ids",
        "expected_sources",
        "source_rank",
        "rubric",
        "generated_answer",
        "judge",
    ):
        assert forbidden not in source


def test_pith_search_wires_source_set_assembly_debug() -> None:
    client = PithClient()

    async def fake_search(payload, _user_id):
        query = payload["message"]
        if "positive" in query or "negative" in query or "earlier" in query:
            return {"activated_concepts": []}
        return {
            "activated_concepts": [
                {
                    "concept_id": "c1",
                    "summary": "I completed the Alpha rollout on 2024-01-01.",
                    "relevance_score": 0.9,
                    "confidence": 0.85,
                    "original_date": "2024-01-01T00:00:00+00:00",
                },
                {
                    "concept_id": "c2",
                    "summary": "I failed the Alpha rollout verification on 2024-01-03.",
                    "relevance_score": 0.8,
                    "confidence": 0.85,
                    "original_date": "2024-01-03T00:00:00+00:00",
                },
            ]
        }

    client._conversation_search = fake_search  # type: ignore[method-assign]
    result = asyncio.run(
        client.search(
            "What happened with the Alpha rollout?",
            "beam-user",
            top_k=10,
            metadata={
                "benchmark": "beam",
                "question_type": "contradiction_resolution",
                "source_set_assembly": True,
                "answer_window": 10,
            },
        )
    )

    assert result["query_debug"]["strategy"] == "beam_source_set_assembly_v1"
    assert result["query_debug"]["source_set_assembly"]["fallback_reason"] is None


def test_pith_search_can_disable_source_pressure_merge() -> None:
    client = PithClient()

    async def fake_search(payload, _user_id):
        if payload["message"] != "What happened with the Alpha rollout?":
            return {"activated_concepts": []}
        return {
            "activated_concepts": [
                {
                    "concept_id": "c1",
                    "summary": "I completed the Alpha rollout on 2024-01-01.",
                    "relevance_score": 0.9,
                    "confidence": 0.85,
                    "original_date": "2024-01-01T00:00:00+00:00",
                },
                {
                    "concept_id": "c2",
                    "summary": "I failed the Alpha rollout verification on 2024-01-03.",
                    "relevance_score": 0.8,
                    "confidence": 0.85,
                    "original_date": "2024-01-03T00:00:00+00:00",
                },
            ]
        }

    client._conversation_search = fake_search  # type: ignore[method-assign]
    result = asyncio.run(
        client.search(
            "What happened with the Alpha rollout?",
            "beam-user",
            top_k=10,
            metadata={
                "benchmark": "beam",
                "question_type": "contradiction_resolution",
                "source_set_assembly": True,
                "beam_source_pressure_merge": False,
                "answer_window": 10,
            },
        )
    )

    assert (
        result["query_debug"]["source_set_assembly"]["source_pressure_merge"]["enabled"]
        is False
    )


def _candidate(idx: int, variants: list[str], created_at: str = "") -> dict:
    return {
        "memory": f"candidate {idx}",
        "id": f"c{idx}",
        "score": 1.0 - (idx * 0.01),
        "created_at": created_at,
        "score_debug": {
            "variant_hits": len(variants),
            "variants": variants,
        },
    }


def test_beam_source_set_rerank_promotes_variant_diversity_into_answer_window() -> None:
    candidates = [_candidate(i, ["raw"]) for i in range(12)]
    candidates[11] = _candidate(11, ["conflict_pair"])

    reranked, debug = PithClient._beam_source_set_rerank(
        candidates,
        "contradiction_resolution",
        answer_window=10,
        return_limit=12,
    )

    assert reranked[0]["id"] == "c11"
    assert any(item["id"] == "c11" and item["to_rank"] <= 10 for item in debug["promoted"])


def test_beam_source_set_rerank_promotes_temporal_date_diversity() -> None:
    candidates = [_candidate(i, ["raw"], "2024-01-01T00:00:00+00:00") for i in range(12)]
    candidates[11] = _candidate(11, ["time_interval"], "2024-02-03T00:00:00+00:00")

    reranked, debug = PithClient._beam_source_set_rerank(
        candidates,
        "temporal_reasoning",
        answer_window=10,
        return_limit=12,
    )

    top_dates = {candidate["created_at"][:10] for candidate in reranked[:10]}
    assert "2024-02-03" in top_dates
    assert any(item["reason"] in {"variant:time_interval", "date_diversity"} for item in debug["promoted"])


def test_beam_source_set_rerank_preserves_candidate_set_and_size() -> None:
    candidates = [_candidate(i, ["raw"]) for i in range(15)]
    candidates[12] = _candidate(12, ["cross_session"])

    reranked, debug = PithClient._beam_source_set_rerank(
        candidates,
        "multi_session_reasoning",
        answer_window=10,
        return_limit=15,
    )

    assert len(reranked) == len(candidates)
    assert sorted(candidate["id"] for candidate in reranked) == sorted(
        candidate["id"] for candidate in candidates
    )
    assert debug["answer_window"] == 10
    assert debug["return_limit"] == 15


def test_beam_source_set_rerank_ignores_source_chat_ids_by_construction() -> None:
    signature = inspect.signature(PithClient._beam_source_set_rerank)
    assert list(signature.parameters) == [
        "candidates",
        "question_type",
        "answer_window",
        "return_limit",
    ]
    assert "source_chat_ids" not in inspect.getsource(PithClient._beam_source_set_rerank)


def test_beam_extract_query_anchors_captures_code_path_date_and_terms() -> None:
    anchors = PithClient._beam_extract_query_anchors(
        "Did GET /transactions use Flask-Login before 2024-04-05?"
    )

    assert "GET" in anchors["path"]
    assert "/transactions" in anchors["path"]
    assert "Flask-Login" in anchors["code"]
    assert "2024-04-05" in anchors["date"]
    assert "before" in anchors["terms"]


def test_beam_source_context_facets_are_capped_and_deduped() -> None:
    facets = PithClient._beam_source_context_facets(
        "How many days passed between OpenWeather and UI wireframe?",
        "temporal_reasoning",
    )

    assert 1 <= len(facets) <= 6
    assert len({query.lower() for _label, query in facets}) == len(facets)
    assert facets[0][0] == "raw"


def test_beam_source_context_facets_support_summarization_source_recall() -> None:
    facets = PithClient._beam_source_context_facets(
        "Can you summarize how my probability concepts developed?",
        "summarization",
    )

    labels = [label for label, _query in facets]
    assert labels[:4] == [
        "raw",
        "development_arc",
        "topic_progression",
        "supporting_details",
    ]
    assert all("probability" in query.lower() for _label, query in facets)
    assert PithClient._beam_include_verbatim(
        {"benchmark": "beam", "question_type": "summarization"}
    )


def test_beam_source_context_facets_support_raw_source_preservation_qtypes() -> None:
    expected_labels = {
        "information_extraction": [
            "raw",
            "direct_evidence",
            "named_details",
            "source_statement",
        ],
        "knowledge_update": [
            "raw",
            "prior_state",
            "later_update",
            "changed_decision",
        ],
        "preference_following": [
            "raw",
            "stated_preference",
            "preference_constraint",
            "preference_update",
        ],
        "instruction_following": [
            "raw",
            "stated_instruction",
            "instruction_constraint",
            "instruction_update",
        ],
    }

    for question_type, labels in expected_labels.items():
        facets = PithClient._beam_source_context_facets(
            "What did I decide about alpha workspace handoff?",
            question_type,
        )

        assert [label for label, _query in facets] == labels
        assert len(facets) <= 6
        assert all("alpha" in query.lower() for _label, query in facets)

    assert PithClient._beam_include_verbatim(
        {"benchmark": "beam", "question_type": "information_extraction"}
    )
    assert PithClient._beam_include_verbatim(
        {"benchmark": "beam", "question_type": "knowledge_update"}
    )
    # ADVERSARIAL-FP: enabling factual source preservation must not route
    # unrelated BEAM preference/instruction rows through verbatim assembly.
    assert not PithClient._beam_include_verbatim(
        {"benchmark": "beam", "question_type": "preference_following"}
    )
    assert not PithClient._beam_include_verbatim(
        {"benchmark": "beam", "question_type": "instruction_following"}
    )


def test_pith_search_routes_factual_qtypes_through_source_set_assembly() -> None:
    client = PithClient()

    async def fake_search(payload, _user_id):
        query = payload["message"].lower()
        if "source statement" in query:
            return {
                "activated_concepts": [
                    {
                        "concept_id": "ranked-below-factual-source",
                        "summary": (
                            "The DynamoDB import origin gate uses the "
                            "memory-benchmarks source_set_assembly module "
                            "and writes a module origin probe."
                        ),
                        "relevance_score": 0.75,
                        "confidence": 0.8,
                        "metadata": {
                            "beam_source_key": "100K_0:turn-11",
                            "beam_source_turn_id": "turn-11",
                            "beam_source_role": "assistant",
                        },
                    }
                ]
            }
        return {
            "activated_concepts": [
                {
                    "concept_id": f"top-factual-placeholder-{idx}",
                    "summary": (
                        "The DynamoDB import origin gate uses an unknown "
                        f"placeholder {idx}."
                    ),
                    "relevance_score": 0.95 - (idx * 0.01),
                    "confidence": 0.8,
                    "metadata": {
                        "beam_source_key": f"100K_0:turn-{idx}",
                        "beam_source_turn_id": f"turn-{idx}",
                        "beam_source_role": "assistant",
                    },
                }
                for idx in range(11)
            ]
        }

    client._conversation_search = fake_search  # type: ignore[method-assign]
    result = asyncio.run(
        client.search(
            "What does the DynamoDB import origin gate use and write?",
            "beam-user",
            top_k=12,
            metadata={
                "benchmark": "beam",
                "question_id": "100K_0_q7_information_extraction",
                "question_type": "information_extraction",
                "source_set_assembly": True,
                "answer_window": 10,
            },
        )
    )

    assembly_debug = result["query_debug"]["source_set_assembly"]
    trace = assembly_debug["high_water_recovery_reconciliation"]
    assert result["query_debug"]["include_verbatim"] is True
    assert assembly_debug["question_type"] == "information_extraction"
    assert trace["attempted"] is True
    assert trace["reason"] == HIGH_WATER_FACTUAL_REASON
    assert trace["inserted_source_keys"] == ["100K_0:turn-11"]
    assert "ranked-below-factual-source" in {
        candidate["id"] for candidate in result["results"][:10]
    }


def test_candidate_recall_repair_queries_are_capped_and_triggered_by_gaps() -> None:
    debug = {
        "fallback_reason": "NO_BUNDLE_FORMED_FALLBACK",
        "unresolved_slots": ["event_chain_start", "event_chain_end"],
        "category_hints": ["SOURCE_SET_INCOMPLETE", "RECALL_DEBT:event_chain_missing"],
        "bundle_summary": {"by_type": {}},
    }

    queries = PithClient._beam_candidate_recall_repair_queries(
        "What order did the Alpha rollout milestones happen in?",
        "event_ordering",
        debug,
    )

    assert 1 <= len(queries) <= 3
    assert [label for label, _query in queries] == [
        "repair_event_start",
        "repair_event_end",
        "repair_event_date",
    ]
    assert all("Alpha" in query or "alpha" in query for _label, query in queries)


def test_candidate_recall_repair_does_not_trigger_when_baseline_is_complete() -> None:
    debug = {
        "fallback_reason": None,
        "unresolved_slots": [],
        "category_hints": ["COMPILER_PASSTHRU_BASELINE_COVERS_REQUIRED_SLOTS"],
        "compiler_passthru_reason": "COMPILER_PASSTHRU_BASELINE_COVERS_REQUIRED_SLOTS",
        "bundle_summary": {"by_type": {"contradiction_pair": 1}},
    }

    assert (
        PithClient._beam_candidate_recall_repair_trigger_reasons(
            debug,
            "contradiction_resolution",
        )
        == []
    )
    assert (
        PithClient._beam_candidate_recall_repair_queries(
            "What happened with the Alpha rollout?",
            "contradiction_resolution",
            debug,
        )
        == []
    )


def test_candidate_recall_repair_triggers_on_guarded_source_debt() -> None:
    debug = {
        "fallback_reason": None,
        "unresolved_slots": [],
        "category_hints": ["SOURCE_SET_CHALLENGER_PROMOTED"],
        "bundle_summary": {"by_type": {"contradiction_pair": 1}},
        "answer_window_challenger": {
            "decision": "source_set_preserved",
            "reason": "required_slot_regression",
            "source_set_metrics": {
                "source_identity_count": 1,
                "source_marker_count": 2,
                "anchor_hit_count": 4,
            },
            "packer_metrics": {
                "source_identity_count": 2,
                "source_marker_count": 2,
                "anchor_hit_count": 4,
            },
        },
    }

    reasons = PithClient._beam_candidate_recall_repair_trigger_reasons(
        debug,
        "contradiction_resolution",
    )

    assert reasons == ["answer_window_required_slot_guarded_source_debt"]


def test_candidate_recall_repair_does_not_trigger_guarded_debt_without_source_pressure() -> None:
    debug = {
        "fallback_reason": None,
        "unresolved_slots": [],
        "category_hints": ["SOURCE_SET_CHALLENGER_PROMOTED"],
        "bundle_summary": {"by_type": {"contradiction_pair": 1}},
        "answer_window_challenger": {
            "decision": "source_set_preserved",
            "reason": "required_slot_regression",
            "source_set_metrics": {
                "source_identity_count": 2,
                "source_marker_count": 3,
                "anchor_hit_count": 7,
            },
            "packer_metrics": {
                "source_identity_count": 2,
                "source_marker_count": 4,
                "anchor_hit_count": 7,
            },
        },
    }

    reasons = PithClient._beam_candidate_recall_repair_trigger_reasons(
        debug,
        "contradiction_resolution",
    )

    assert reasons == []


def test_candidate_recall_repair_triggers_on_source_pressure_promoted_recall_check() -> None:
    debug = {
        "fallback_reason": None,
        "unresolved_slots": [],
        "category_hints": ["SOURCE_SET_CHALLENGER_PROMOTED"],
        "bundle_summary": {
            "by_type": {"ordered_event_chain": 12},
            "top_bundles": [
                {"coverage_features": {"source_group_coherence": 1.0}}
            ],
        },
        "source_pressure_merge": {
            "decision": "source_pressure_merged",
            "after_metrics": {
                "displaced_high_confidence_count": 5,
                "source_identity_count": 7,
            },
        },
    }

    reasons = PithClient._beam_candidate_recall_repair_trigger_reasons(
        debug,
        "event_ordering",
    )

    assert reasons == ["source_pressure_challenger_recall_check"]
    queries = PithClient._beam_candidate_recall_repair_queries(
        "Can you walk me through the order I brought up personal work challenges?",
        "event_ordering",
        debug,
    )
    assert [label for label, _query in queries] == [
        "repair_event_start",
        "repair_event_end",
        "repair_event_date",
    ]


def test_candidate_recall_repair_supports_summarization_source_pressure() -> None:
    debug = {
        "fallback_reason": None,
        "unresolved_slots": [],
        "category_hints": ["SOURCE_SET_CHALLENGER_PROMOTED"],
        "bundle_summary": {
            "by_type": {"source_summary": 3},
            "top_bundles": [
                {"coverage_features": {"source_group_coherence": 1.0}}
            ],
        },
        "source_pressure_merge": {
            "decision": "source_pressure_merged",
            "after_metrics": {
                "displaced_high_confidence_count": 2,
                "source_identity_count": 4,
            },
        },
    }

    queries = PithClient._beam_candidate_recall_repair_queries(
        "Summarize how my probability concepts developed across the chats.",
        "summarization",
        debug,
    )

    assert [label for label, _query in queries] == [
        "repair_summary_update",
        "repair_summary_detail",
        "repair_summary_timeline",
    ]
    assert all("probability" in query.lower() for _label, query in queries)


def test_candidate_recall_repair_preserves_summarization_tail_facets() -> None:
    debug = {
        "fallback_reason": None,
        "unresolved_slots": [],
        "category_hints": ["COMPILER_PASSTHRU_BASELINE_COVERS_REQUIRED_SLOTS"],
        "compiler_passthru_reason": "COMPILER_PASSTHRU_BASELINE_COVERS_REQUIRED_SLOTS",
        "bundle_summary": {
            "by_type": {"source_summary": 3},
            "top_bundles": [
                {"coverage_features": {"source_group_coherence": 1.0}}
            ],
        },
        "source_pressure_merge": {
            "decision": "source_pressure_merged",
            "after_metrics": {
                "displaced_high_confidence_count": 2,
                "source_identity_count": 4,
            },
        },
    }

    queries = PithClient._beam_candidate_recall_repair_queries(
        "Can you provide a comprehensive summary of how my budget tracker project has progressed, "
        "including the key features implemented, the development timeline, security enhancements, "
        "and documentation efforts?",
        "summarization",
        debug,
    )
    combined = " ".join(query.lower() for _label, query in queries)

    assert len(queries) <= pith_client_module._BEAM_RECALL_REPAIR_MAX_QUERIES
    assert [label for label, _query in queries] == [
        "repair_summary_update",
        "repair_summary_detail",
        "repair_summary_security",
    ]
    assert "repair_summary_start" not in {label for label, _query in queries}
    assert "timeline" in combined
    assert "security" in combined
    assert "documentation" in combined
    assert all(
        "budget" in query.lower() or "tracker" in query.lower()
        for label, query in queries
        if label in {"repair_summary_timeline", "repair_summary_security", "repair_summary_docs"}
    )


def test_candidate_recall_repair_preserves_security_database_topic_core() -> None:
    debug = {
        "fallback_reason": None,
        "unresolved_slots": [],
        "category_hints": ["SOURCE_SET_CHALLENGER_PROMOTED"],
        "bundle_summary": {
            "by_type": {"source_summary": 3},
            "top_bundles": [
                {"coverage_features": {"source_group_coherence": 1.0}}
            ],
        },
        "source_pressure_merge": {
            "decision": "source_pressure_merged",
            "after_metrics": {
                "displaced_high_confidence_count": 2,
                "source_identity_count": 4,
            },
        },
    }

    queries = PithClient._beam_candidate_recall_repair_queries(
        "Can you give me a comprehensive summary of how I handled the security and "
        "database challenges in my budget tracker app across our discussions?",
        "summarization",
        debug,
    )
    combined = " ".join(query.lower() for _label, query in queries)

    assert len(queries) <= pith_client_module._BEAM_RECALL_REPAIR_MAX_QUERIES
    assert [label for label, _query in queries] == [
        "repair_summary_update",
        "repair_summary_detail",
        "repair_summary_security",
    ]
    assert "security" in combined
    assert "database" in combined
    assert all(
        "budget" in query.lower() or "tracker" in query.lower() or "app" in query.lower()
        for label, query in queries
        if label == "repair_summary_security"
    )


def test_candidate_recall_repair_uses_timeline_when_no_security_tail() -> None:
    debug = {
        "fallback_reason": None,
        "unresolved_slots": [],
        "category_hints": ["SOURCE_SET_CHALLENGER_PROMOTED"],
        "bundle_summary": {
            "by_type": {"source_summary": 3},
            "top_bundles": [
                {"coverage_features": {"source_group_coherence": 1.0}}
            ],
        },
        "source_pressure_merge": {
            "decision": "source_pressure_merged",
            "after_metrics": {
                "displaced_high_confidence_count": 2,
                "source_identity_count": 4,
            },
        },
    }

    queries = PithClient._beam_candidate_recall_repair_queries(
        "Summarize how my personal statement advice and feedback developed over time.",
        "summarization",
        debug,
    )

    assert [label for label, _query in queries] == [
        "repair_summary_update",
        "repair_summary_detail",
        "repair_summary_timeline",
    ]


def test_candidate_recall_repair_uses_docs_when_only_docs_tail() -> None:
    debug = {
        "fallback_reason": None,
        "unresolved_slots": [],
        "category_hints": ["SOURCE_SET_CHALLENGER_PROMOTED"],
        "bundle_summary": {
            "by_type": {"source_summary": 3},
            "top_bundles": [
                {"coverage_features": {"source_group_coherence": 1.0}}
            ],
        },
        "source_pressure_merge": {
            "decision": "source_pressure_merged",
            "after_metrics": {
                "displaced_high_confidence_count": 2,
                "source_identity_count": 4,
            },
        },
    }

    queries = PithClient._beam_candidate_recall_repair_queries(
        "Summarize the budget tracker notes and documentation we discussed.",
        "summarization",
        debug,
    )

    assert [label for label, _query in queries] == [
        "repair_summary_update",
        "repair_summary_detail",
        "repair_summary_docs",
    ]


def test_candidate_recall_repair_keeps_generic_summarization_without_tail_facets() -> None:
    debug = {
        "fallback_reason": None,
        "unresolved_slots": [],
        "category_hints": ["SOURCE_SET_CHALLENGER_PROMOTED"],
        "bundle_summary": {
            "by_type": {"source_summary": 3},
            "top_bundles": [
                {"coverage_features": {"source_group_coherence": 1.0}}
            ],
        },
        "source_pressure_merge": {
            "decision": "source_pressure_merged",
            "after_metrics": {
                "displaced_high_confidence_count": 2,
                "source_identity_count": 4,
            },
        },
    }

    queries = PithClient._beam_candidate_recall_repair_queries(
        "Summarize how my probability concepts changed across the chats.",
        "summarization",
        debug,
    )

    assert [label for label, _query in queries] == [
        "repair_summary_start",
        "repair_summary_update",
        "repair_summary_detail",
    ]
    assert all("probability" in query.lower() for _label, query in queries)


def test_candidate_recall_repair_supports_temporal_source_pressure_passthrough() -> None:
    debug = {
        "fallback_reason": None,
        "unresolved_slots": [],
        "category_hints": ["COMPILER_PASSTHRU_BASELINE_COVERS_REQUIRED_SLOTS"],
        "compiler_passthru_reason": "COMPILER_PASSTHRU_BASELINE_COVERS_REQUIRED_SLOTS",
        "bundle_summary": {
            "by_type": {"temporal_anchor_set": 2},
            "top_bundles": [
                {"coverage_features": {"source_group_coherence": 1.0}}
            ],
        },
        "source_pressure_merge": {
            "decision": "source_pressure_merged",
            "after_metrics": {
                "displaced_high_confidence_count": 3,
                "source_identity_count": 5,
            },
        },
    }

    reasons = PithClient._beam_candidate_recall_repair_trigger_reasons(
        debug,
        "temporal_reasoning",
    )

    assert reasons == ["source_pressure_passthrough_recall_check"]
    queries = PithClient._beam_candidate_recall_repair_queries(
        "How long after the alpha kickoff did the beta decision happen?",
        "temporal_reasoning",
        debug,
    )
    assert [label for label, _query in queries] == [
        "repair_earlier",
        "repair_later",
        "repair_date",
    ]


def test_candidate_recall_repair_supports_multi_session_source_pressure() -> None:
    debug = {
        "fallback_reason": None,
        "unresolved_slots": [],
        "category_hints": ["SOURCE_SET_CHALLENGER_PROMOTED"],
        "bundle_summary": {
            "by_type": {"cross_session_bridge": 2},
            "top_bundles": [
                {"coverage_features": {"source_group_coherence": 1.0}}
            ],
        },
        "source_pressure_merge": {
            "decision": "source_pressure_merged",
            "after_metrics": {
                "displaced_high_confidence_count": 2,
                "source_identity_count": 4,
            },
        },
    }

    reasons = PithClient._beam_candidate_recall_repair_trigger_reasons(
        debug,
        "multi_session_reasoning",
    )

    assert reasons == ["source_pressure_challenger_recall_check"]
    queries = PithClient._beam_candidate_recall_repair_queries(
        "Across sessions, what changed about the alpha handoff?",
        "multi_session_reasoning",
        debug,
    )
    assert [label for label, _query in queries] == [
        "repair_bridge",
        "repair_update",
        "repair_session",
    ]


def test_candidate_recall_repair_does_not_trigger_for_unpressured_promoted_context() -> None:
    # ADVERSARIAL-FP: a complete promoted context without source-pressure churn should
    # not receive an extra repair pass just because the challenger won.
    debug = {
        "fallback_reason": None,
        "unresolved_slots": [],
        "category_hints": ["SOURCE_SET_CHALLENGER_PROMOTED"],
        "bundle_summary": {
            "by_type": {"ordered_event_chain": 12},
            "top_bundles": [
                {"coverage_features": {"source_group_coherence": 1.0}}
            ],
        },
        "source_pressure_merge": {
            "decision": "source_set_preserved",
            "after_metrics": {
                "displaced_high_confidence_count": 0,
                "source_identity_count": 4,
            },
        },
    }

    assert (
        PithClient._beam_candidate_recall_repair_trigger_reasons(
            debug,
            "event_ordering",
        )
        == []
    )


def test_candidate_recall_repair_does_not_trigger_for_zero_displacement_pressure() -> None:
    # ADVERSARIAL-FP: merged source pressure without actual high-confidence
    # displacement should not bypass the complete-context repair guard.
    debug = {
        "fallback_reason": None,
        "unresolved_slots": [],
        "category_hints": ["SOURCE_SET_CHALLENGER_PROMOTED"],
        "bundle_summary": {
            "by_type": {"temporal_anchor_set": 3},
            "top_bundles": [
                {"coverage_features": {"source_group_coherence": 1.0}}
            ],
        },
        "source_pressure_merge": {
            "decision": "source_pressure_merged",
            "after_metrics": {
                "displaced_high_confidence_count": 0,
                "source_identity_count": 4,
            },
        },
    }

    assert (
        PithClient._beam_candidate_recall_repair_trigger_reasons(
            debug,
            "temporal_reasoning",
        )
        == []
    )


def test_candidate_recall_repair_ignores_gold_fields_by_construction() -> None:
    sources = "\n".join(
        [
            inspect.getsource(PithClient._beam_candidate_recall_repair_trigger_reasons),
            inspect.getsource(PithClient._beam_summarization_repair_queries),
            inspect.getsource(PithClient._beam_candidate_recall_repair_queries),
            inspect.getsource(PithClient._beam_repair_candidate_guard),
            inspect.getsource(PithClient._beam_source_context_facets),
            inspect.getsource(PithClient._beam_direct_source_identity_from_concept),
        ]
    )

    for forbidden in [
        "source_chat_ids",
        "ground_truth_answer",
        "source_diagnostics",
        "expected_source",
        "rubric",
        "generated_answer",
        "judge",
    ]:
        assert forbidden not in sources


def test_pith_search_runs_one_bounded_candidate_recall_repair_pass() -> None:
    client = PithClient()
    calls: list[dict] = []

    async def fake_search(payload, _user_id):
        calls.append(payload)
        query = payload["message"].lower()
        if "completed approved passed" in query:
            return {
                "activated_concepts": [
                    {
                        "concept_id": "repair-positive",
                        "summary": "I completed the Alpha rollout on 2024-01-01.",
                        "relevance_score": 0.88,
                        "confidence": 0.82,
                        "original_date": "2024-01-01T00:00:00+00:00",
                        "metadata": {
                            "beam_source_key": "100K_0:turn-positive",
                            "beam_source_turn_id": "turn-positive",
                        },
                    }
                ]
            }
        if "failed blocked rejected" in query:
            return {
                "activated_concepts": [
                    {
                        "concept_id": "repair-negative",
                        "summary": "I failed the Alpha rollout verification on 2024-01-03.",
                        "relevance_score": 0.87,
                        "confidence": 0.82,
                        "original_date": "2024-01-03T00:00:00+00:00",
                        "metadata": {
                            "beam_source_key": "100K_0:turn-negative",
                            "beam_source_turn_id": "turn-negative",
                        },
                    }
                ]
            }
        if "later update" in query:
            return {"activated_concepts": []}
        return {
            "activated_concepts": [
                {
                    "concept_id": "initial-irrelevant",
                    "summary": "A generic Beta note without the target evidence.",
                    "relevance_score": 0.8,
                    "confidence": 0.7,
                }
            ]
        }

    client._conversation_search = fake_search  # type: ignore[method-assign]
    result = asyncio.run(
        client.search(
            "What happened with the Alpha rollout?",
            "beam-user",
            top_k=10,
            metadata={
                "benchmark": "beam",
                "question_type": "contradiction_resolution",
                "source_set_assembly": True,
                "answer_window": 10,
            },
        )
    )

    repair_debug = result["query_debug"]["candidate_recall_repair"]
    assert repair_debug["triggered"] is True
    assert repair_debug["repair_query_count"] == 3
    assert repair_debug["repair_candidate_count"] == 2
    assert repair_debug["new_candidate_count"] == 2
    assert all(call["max_concepts"] == 12 for call in calls[-3:])
    assert sum(1 for call in calls if "repair" in call["message"].lower()) == 0
    top_ids = {candidate["id"] for candidate in result["results"][:10]}
    assert {"repair-positive", "repair-negative"}.issubset(top_ids)
    repair_candidates = [
        candidate
        for candidate in result["results"]
        if candidate["id"].startswith("repair-")
    ]
    assert all(
        candidate["score_debug"]["candidate_recall_repair"]["guarded"]
        for candidate in repair_candidates
    )


def test_pith_search_runs_repair_after_answer_window_guarded_source_debt(monkeypatch) -> None:
    client = PithClient()
    calls: list[dict] = []

    async def fake_search(payload, _user_id):
        calls.append(payload)
        query = payload["message"].lower()
        if "completed approved passed" in query:
            return {
                "activated_concepts": [
                    {
                        "concept_id": "repair-positive",
                        "summary": "I completed the Alpha rollout on 2024-01-02.",
                        "relevance_score": 0.9,
                        "confidence": 0.84,
                        "original_date": "2024-01-02T00:00:00+00:00",
                        "metadata": {
                            "beam_source_key": "100K_0:repair-positive",
                            "beam_source_turn_id": "repair-positive",
                        },
                    }
                ]
            }
        if "failed blocked rejected" in query:
            return {"activated_concepts": []}
        if "later update" in query:
            return {"activated_concepts": []}
        if payload["message"] == "What happened with Alpha rollout?":
            return {
                "activated_concepts": [
                    {
                        "concept_id": "initial-positive",
                        "summary": "I completed the Alpha rollout on 2024-01-01.",
                        "relevance_score": 0.9,
                        "confidence": 0.85,
                        "original_date": "2024-01-01T00:00:00+00:00",
                        "metadata": {
                            "beam_source_key": "100K_0:shared",
                            "beam_source_turn_id": "shared-positive",
                        },
                    },
                    {
                        "concept_id": "initial-negative",
                        "summary": "I failed the Alpha rollout verification on 2024-01-03.",
                        "relevance_score": 0.89,
                        "confidence": 0.85,
                        "original_date": "2024-01-03T00:00:00+00:00",
                        "metadata": {
                            "beam_source_key": "100K_0:shared",
                            "beam_source_turn_id": "shared-negative",
                        },
                    },
                    {
                        "concept_id": "late-negative",
                        "summary": "I failed the Alpha rollout verification again on 2024-01-04.",
                        "relevance_score": 0.7,
                        "confidence": 0.7,
                        "original_date": "2024-01-04T00:00:00+00:00",
                        "metadata": {
                            "beam_source_key": "100K_0:late-negative",
                            "beam_source_turn_id": "late-negative",
                        },
                    },
                ]
            }
        return {"activated_concepts": []}

    def fake_pack(candidates, _query, _question_type, answer_window, return_limit):
        ordered = [1, 2, 3]
        if len(candidates) >= 3:
            ordered = [2, 3, 1]
        ordered.extend(index for index in range(4, len(candidates) + 1))
        ordered_candidates = [candidates[index - 1] for index in ordered[:return_limit]]
        return ordered_candidates, {
            "ordered_original_ranks": ordered[:return_limit],
            "selected_reasons": [
                {"from_rank": index, "to_rank": offset + 1, "reason": "forced_guarded_debt"}
                for offset, index in enumerate(ordered[:answer_window])
            ],
        }

    def fake_evaluate(_candidates, _query, _question_type, ordered_original_ranks, _answer_window, facets=None):
        if ordered_original_ranks[:2] == [2, 3]:
            return {
                "covered_required_slots": 1,
                "covered_slots": ["counterclaim"],
                "source_identity_count": 3,
                "source_group_count": 1,
                "required_relation_bundle_count": 0,
                "displaced_high_confidence_count": 0,
                "source_marker_count": 3,
                "anchor_hit_count": 8,
            }
        return {
            "covered_required_slots": 2,
            "covered_slots": ["counterclaim", "target_claim"],
            "source_identity_count": 1,
            "source_group_count": 1,
            "required_relation_bundle_count": 1,
            "displaced_high_confidence_count": 0,
            "source_marker_count": 1,
            "anchor_hit_count": 4,
        }

    client._conversation_search = fake_search  # type: ignore[method-assign]
    monkeypatch.setattr(client, "_beam_pack_answer_window", fake_pack)
    monkeypatch.setattr(
        pith_client_module,
        "evaluate_beam_answer_window_metrics_for_candidates",
        fake_evaluate,
    )
    result = asyncio.run(
        client.search(
            "What happened with Alpha rollout?",
            "beam-user",
            top_k=10,
            metadata={
                "benchmark": "beam",
                "question_type": "contradiction_resolution",
                "source_set_assembly": True,
                "answer_window": 2,
            },
        )
    )

    repair_debug = result["query_debug"]["candidate_recall_repair"]
    assert repair_debug["triggered"] is True
    assert repair_debug["trigger_reasons"] == [
        "answer_window_required_slot_guarded_source_debt"
    ]
    assert repair_debug["repair_query_count"] == 3
    assert repair_debug["repair_candidate_count"] == 1
    repair_call_count = sum(
        1
        for call in calls
        if any(
            marker in call["message"].lower()
            for marker in [
                "completed approved passed",
                "failed blocked rejected",
                "later update or resolution",
            ]
        )
    )
    assert repair_call_count == 3
    first_pass = result["query_debug"]["source_set_assembly"][
        "candidate_recall_repair_first_pass"
    ]
    assert first_pass["trigger_reasons"] == [
        "answer_window_required_slot_guarded_source_debt"
    ]
    assert result["query_debug"]["source_set_assembly"]["answer_window_challenger"][
        "used_gold"
    ] is False


def test_pith_search_preserves_pass_complete_without_repair() -> None:
    client = PithClient()
    calls: list[dict] = []

    async def fake_search(payload, _user_id):
        calls.append(payload)
        if payload["message"] == "What happened with the Alpha rollout?":
            return {
                "activated_concepts": [
                    {
                        "concept_id": "initial-positive",
                        "summary": "I completed the Alpha rollout on 2024-01-01.",
                        "relevance_score": 0.9,
                        "confidence": 0.85,
                        "original_date": "2024-01-01T00:00:00+00:00",
                        "metadata": {
                            "beam_source_key": "100K_0:turn-alpha",
                            "beam_source_turn_id": "turn-alpha",
                        },
                    },
                    {
                        "concept_id": "initial-negative",
                        "summary": "I failed the Alpha rollout verification on 2024-01-03.",
                        "relevance_score": 0.89,
                        "confidence": 0.85,
                        "original_date": "2024-01-03T00:00:00+00:00",
                        "metadata": {
                            "beam_source_key": "100K_0:turn-alpha",
                            "beam_source_turn_id": "turn-alpha",
                        },
                    },
                ]
            }
        return {"activated_concepts": []}

    client._conversation_search = fake_search  # type: ignore[method-assign]
    result = asyncio.run(
        client.search(
            "What happened with the Alpha rollout?",
            "beam-user",
            top_k=10,
            metadata={
                "benchmark": "beam",
                "question_type": "contradiction_resolution",
                "source_set_assembly": True,
                "answer_window": 2,
            },
        )
    )

    assert result["query_debug"]["candidate_recall_repair"]["triggered"] is False
    assert all(
        variant.get("phase") != "candidate_recall_repair"
        for variant in result["query_debug"]["variants"]
    )
    assert [candidate["id"] for candidate in result["results"][:2]] == [
        "initial-positive",
        "initial-negative",
    ]
    assert len(calls) == 4


def test_source_set_plan_declares_question_type_relations() -> None:
    plan = build_beam_retrieval_plan(
        "Did alpha pass or fail?",
        "contradiction_resolution",
        answer_window=10,
        facets=[("raw", "Did alpha pass or fail?")],
    )

    assert plan.required_relations == ("contradiction_pair", "earlier_later")
    assert plan.budgets["raw"] == 10


def test_source_set_atoms_carry_source_identity_into_coverage_debug() -> None:
    atoms = extract_evidence_atoms(
        [
            {
                "memory": "I completed Alpha on 2024-01-02.",
                "id": "c1",
                "score": 0.9,
                "created_at": "2024-01-02T00:00:00+00:00",
                "beam_source_key": "100K_0:turn-1",
                "beam_source_turn_id": "turn-1",
                "beam_source_role": "user",
            }
        ],
        "What happened with Alpha?",
    )
    plan = build_beam_retrieval_plan("What happened with Alpha?", "temporal_reasoning", 10)
    coverage = compute_all_candidate_coverage(atoms, build_evidence_slots(plan, ("Alpha",)))

    assert atoms[0].source_key == "100K_0:turn-1"
    assert atoms[0].source_turn_id == "turn-1"
    assert coverage[0].evidence_features["source_key"] == "100K_0:turn-1"


def test_source_set_assembly_promotes_contradiction_pair() -> None:
    candidates = [_candidate(i, ["raw"]) for i in range(12)]
    candidates[10] = {
        **_candidate(10, ["target_claim"], "2024-01-01T00:00:00+00:00"),
        "memory": "I completed the Alpha rollout on 2024-01-01.",
    }
    candidates[11] = {
        **_candidate(11, ["status_contrast"], "2024-01-03T00:00:00+00:00"),
        "memory": "I failed the Alpha rollout verification on 2024-01-03.",
    }

    reranked, debug = assemble_beam_source_set_context(
        candidates,
        "What happened with the Alpha rollout?",
        "contradiction_resolution",
        answer_window=10,
        return_limit=12,
    )

    top_ids = {candidate["id"] for candidate in reranked[:10]}
    assert {"c10", "c11"}.issubset(top_ids)
    assert debug["fallback_reason"] is None
    assert debug["bundle_summary"]["by_type"]["contradiction_pair"] >= 1


def test_source_set_assembly_orders_temporal_bundle_after_selection() -> None:
    candidates = [_candidate(i, ["raw"], "2024-01-05T00:00:00+00:00") for i in range(12)]
    candidates[10] = {
        **_candidate(10, ["date_anchors"], "2024-01-01T00:00:00+00:00"),
        "memory": "I started the Atlas migration on 2024-01-01.",
    }
    candidates[11] = {
        **_candidate(11, ["before_after"], "2024-02-01T00:00:00+00:00"),
        "memory": "I completed the Atlas migration on 2024-02-01.",
    }

    reranked, debug = assemble_beam_source_set_context(
        candidates,
        "When did the Atlas migration start and complete?",
        "temporal_reasoning",
        answer_window=10,
        return_limit=12,
    )

    top_ids = [candidate["id"] for candidate in reranked[:10]]
    assert top_ids.index("c10") < top_ids.index("c11")
    assert debug["bundle_summary"]["by_type"]["temporal_anchor_set"] >= 1
    assert debug["coverage_summary"]["unresolved_slot_count"] == 0
    assert debug["compiler_trace"]["selected"][0]["marginal_slots"]


def test_source_set_assembly_passthrough_when_baseline_covers_required_slots() -> None:
    candidates = [_candidate(i, ["raw"]) for i in range(12)]
    candidates[0] = {
        **_candidate(0, ["target_claim"], "2024-01-01T00:00:00+00:00"),
        "memory": "I completed the Alpha rollout on 2024-01-01.",
    }
    candidates[1] = {
        **_candidate(1, ["status_contrast"], "2024-01-03T00:00:00+00:00"),
        "memory": "I failed the Alpha rollout verification on 2024-01-03.",
    }
    candidates[10] = {
        **_candidate(10, ["target_claim"], "2024-01-05T00:00:00+00:00"),
        "memory": "I completed another Alpha rollout follow-up on 2024-01-05.",
    }
    candidates[11] = {
        **_candidate(11, ["status_contrast"], "2024-01-06T00:00:00+00:00"),
        "memory": "I failed another Alpha rollout follow-up on 2024-01-06.",
    }

    reranked, debug = assemble_beam_source_set_context(
        candidates,
        "What happened with the Alpha rollout?",
        "contradiction_resolution",
        answer_window=2,
        return_limit=12,
    )

    assert [candidate["id"] for candidate in reranked[:2]] == ["c0", "c1"]
    assert debug["non_regression_guard_triggered"] is True


def test_source_set_assembly_import_origin_keeps_runner_api_and_factual_marker() -> None:
    module_path = Path(source_set_module.__file__).resolve()
    repo_root = Path(__file__).resolve().parents[2]
    signature = inspect.signature(source_set_module.assemble_beam_source_set_context)

    assert str(module_path).startswith(str(repo_root))
    assert "facets" in signature.parameters
    assert source_set_module.HIGH_WATER_FACTUAL_REASON == HIGH_WATER_FACTUAL_REASON


def test_source_set_assembly_recovers_ranked_below_factual_source() -> None:
    candidates = [_candidate(i, ["raw"]) for i in range(12)]
    candidates[0] = {
        **_candidate(0, ["raw"]),
        "memory": "The DynamoDB import origin gate uses an unknown placeholder.",
        "beam_source_key": "100K_0:turn-0",
        "beam_source_turn_id": "turn-0",
        "beam_source_role": "assistant",
    }
    candidates[11] = {
        **_candidate(11, ["raw"]),
        "memory": (
            "The DynamoDB import origin gate uses the memory-benchmarks "
            "source_set_assembly module and writes a module origin probe."
        ),
        "beam_source_key": "100K_0:turn-11",
        "beam_source_turn_id": "turn-11",
        "beam_source_role": "assistant",
    }

    reranked, debug = assemble_beam_source_set_context(
        candidates,
        "What does the DynamoDB import origin gate use and write?",
        "information_extraction",
        answer_window=10,
        return_limit=12,
    )

    top_ids = [candidate["id"] for candidate in reranked[:10]]
    trace = debug["high_water_recovery_reconciliation"]
    assert "c11" in top_ids
    assert trace["reason"] == HIGH_WATER_FACTUAL_REASON
    assert trace["inserted_source_keys"] == ["100K_0:turn-11"]
    assert debug["compiler_passthru_reason"] is None


def test_source_set_challenger_can_override_baseline_passthrough() -> None:
    candidates = [_candidate(i, ["raw"]) for i in range(12)]
    candidates[0] = {
        **_candidate(0, ["target_claim"], "2024-01-01T00:00:00+00:00"),
        "memory": "I completed the Alpha rollout on 2024-01-01.",
        "beam_source_key": "100K_0:turn-1",
    }
    candidates[1] = {
        **_candidate(1, ["status_contrast"], "2024-01-03T00:00:00+00:00"),
        "memory": "I failed the Alpha rollout verification on 2024-01-03.",
        "beam_source_key": "100K_0:turn-1",
    }
    candidates[10] = {
        **_candidate(10, ["target_claim"], "2024-01-05T00:00:00+00:00"),
        "memory": "I completed another Alpha rollout follow-up on 2024-01-05.",
        "beam_source_key": "100K_0:turn-10",
    }
    candidates[11] = {
        **_candidate(11, ["status_contrast"], "2024-01-06T00:00:00+00:00"),
        "memory": "I failed another Alpha rollout follow-up on 2024-01-06.",
        "beam_source_key": "100K_0:turn-11",
    }

    reranked, debug = assemble_beam_source_set_context(
        candidates,
        "What happened with the Alpha rollout?",
        "contradiction_resolution",
        answer_window=2,
        return_limit=12,
    )

    top_ids = {candidate["id"] for candidate in reranked[:2]}
    assert "c11" in top_ids
    assert "c1" not in top_ids
    assert debug["compiler_passthru_reason"] is None
    assert debug["category_hints"] == ["SOURCE_SET_CHALLENGER_PROMOTED"]
    assert debug["challenger_metrics"]["decision"] == "promoted"
    assert debug["challenger_metrics"]["challenger"]["source_identity_count"] == 2


def test_source_set_challenger_does_not_collapse_source_group_diversity() -> None:
    baseline = {
        "covered_required_slots": 2,
        "required_relation_bundle_count": 1,
        "source_identity_count": 3,
        "source_group_count": 3,
        "best_required_bundle_score": 0.6,
    }
    challenger = {
        "covered_required_slots": 2,
        "required_relation_bundle_count": 2,
        "source_identity_count": 6,
        "source_group_count": 1,
        "best_required_bundle_score": 0.95,
    }

    assert _challenger_beats_baseline(baseline, challenger) is False


def test_answer_window_challenger_promotes_rank_debt_pair() -> None:
    source_set_metrics = {
        "covered_required_slots": 2,
        "required_relation_bundle_count": 0,
        "source_identity_count": 1,
        "source_group_count": 1,
        "displaced_high_confidence_count": 0,
    }
    packer_metrics = {
        "covered_required_slots": 2,
        "required_relation_bundle_count": 0,
        "source_identity_count": 3,
        "source_group_count": 1,
        "displaced_high_confidence_count": 1,
    }

    decision = choose_beam_answer_window_challenger(
        {"ordered_original_ranks": list(range(1, 11))},
        {"ordered_original_ranks": [21, 22, *range(1, 9)]},
        source_set_metrics,
        packer_metrics,
    )

    assert decision["decision"] == "packer_promoted"
    assert decision["reason"] == "source_identity_count_improved_by_two"
    assert decision["selected_ordered_original_ranks"][:2] == [21, 22]
    assert decision["used_gold"] is False


def test_answer_window_challenger_rejects_required_slot_regression() -> None:
    decision = choose_beam_answer_window_challenger(
        {"ordered_original_ranks": list(range(1, 11))},
        {"ordered_original_ranks": [12, *range(1, 10)]},
        {
            "covered_required_slots": 2,
            "required_relation_bundle_count": 1,
            "source_identity_count": 2,
            "source_group_count": 2,
            "displaced_high_confidence_count": 0,
        },
        {
            "covered_required_slots": 1,
            "required_relation_bundle_count": 1,
            "source_identity_count": 5,
            "source_group_count": 2,
            "displaced_high_confidence_count": 0,
        },
    )

    assert decision["decision"] == "source_set_preserved"
    assert decision["reason"] == "required_slot_regression"


def test_answer_window_challenger_rejects_wrong_identity_count() -> None:
    decision = choose_beam_answer_window_challenger(
        {"ordered_original_ranks": list(range(1, 11))},
        {"ordered_original_ranks": [12, *range(1, 10)]},
        {
            "covered_required_slots": 2,
            "required_relation_bundle_count": 1,
            "source_identity_count": 2,
            "source_group_count": 2,
            "displaced_high_confidence_count": 0,
        },
        {
            "covered_required_slots": 2,
            "required_relation_bundle_count": 1,
            "source_identity_count": 3,
            "source_group_count": 1,
            "displaced_high_confidence_count": 0,
        },
    )

    assert decision["decision"] == "source_set_preserved"
    assert decision["reason"] == "source_set_metrics_preserved"


def test_answer_window_challenger_promotes_marker_anchor_evidence() -> None:
    decision = choose_beam_answer_window_challenger(
        {"ordered_original_ranks": list(range(1, 11))},
        {"ordered_original_ranks": [2, 1, 22, 6, 18, 10, 8, 7, 5, 32]},
        {
            "covered_required_slots": 1,
            "required_relation_bundle_count": 0,
            "source_identity_count": 10,
            "source_group_count": 1,
            "source_marker_count": 9,
            "anchor_hit_count": 16,
            "displaced_high_confidence_count": 0,
        },
        {
            "covered_required_slots": 1,
            "required_relation_bundle_count": 0,
            "source_identity_count": 10,
            "source_group_count": 1,
            "source_marker_count": 10,
            "anchor_hit_count": 22,
            "displaced_high_confidence_count": 3,
        },
    )

    assert decision["decision"] == "packer_promoted"
    assert decision["reason"] == "source_marker_anchor_evidence_improved"


def _source_pressure_candidate(
    idx: int,
    memory: str,
    source_key: str = "",
    score: float = 0.5,
) -> dict:
    candidate = _candidate(idx, ["raw"])
    candidate.update(
        {
            "memory": memory,
            "score": score,
        }
    )
    if source_key:
        candidate["beam_source_key"] = source_key
        candidate["beam_source_turn_id"] = source_key
    return candidate


def test_source_pressure_merge_promotes_late_identity_without_slot_regression() -> None:
    candidates = [
        _source_pressure_candidate(
            0,
            "I completed the Alpha rollout and it passed on 2024-01-01. [observed: now]",
            "100K_0:10",
            0.92,
        ),
        _source_pressure_candidate(
            1,
            "I failed the Alpha rollout check on 2024-01-02. [observed: now]",
            "100K_0:20",
            0.91,
        ),
        _source_pressure_candidate(2, "generic filler", "", 0.20),
        _source_pressure_candidate(
            3,
            "I completed the Alpha rollout follow-up with source detail on 2024-01-03. [observed: now]",
            "100K_0:30",
            0.60,
        ),
    ]

    merged = merge_beam_late_source_pressure(
        candidates,
        "Did the Alpha rollout pass or fail?",
        "contradiction_resolution",
        [1, 2, 3, 4],
        answer_window=3,
    )

    debug = merged["debug"]
    assert debug["decision"] == "source_pressure_merged"
    assert debug["accepted_swaps"] == 1
    assert merged["selected_ordered_original_ranks"][:3] == [1, 2, 4]
    assert debug["after_metrics"]["covered_required_slots"] >= debug["before_metrics"][
        "covered_required_slots"
    ]
    assert debug["after_metrics"]["required_relation_bundle_count"] >= debug[
        "before_metrics"
    ]["required_relation_bundle_count"]
    assert debug["used_gold"] is False


def test_source_pressure_merge_promotes_late_anchor_source_signal() -> None:
    candidates = [
        _source_pressure_candidate(
            0,
            "I completed the Project Beacon rollout and it passed on 2024-01-01. [observed: now]",
            "100K_0:10",
            0.92,
        ),
        _source_pressure_candidate(
            1,
            "I failed the Project Beacon rollout check on 2024-01-02. [observed: now]",
            "100K_0:20",
            0.91,
        ),
        _source_pressure_candidate(
            2,
            "I completed an unrelated follow-up on 2024-01-03.",
            "100K_0:30",
            0.20,
        ),
        _source_pressure_candidate(
            3,
            "Project Beacon rollout pass fail evidence with direct Alpha HTTP source detail.",
            "100K_0:40",
            0.60,
        ),
    ]

    merged = merge_beam_late_source_pressure(
        candidates,
        "Did Project Beacon pass or fail with Alpha HTTP evidence?",
        "contradiction_resolution",
        [1, 2, 3, 4],
        answer_window=3,
    )

    debug = merged["debug"]
    assert debug["decision"] == "source_pressure_merged"
    assert debug["accepted_swap_details"] == [
        {
            "removed_rank": 3,
            "added_rank": 4,
            "reason": "anchor_hit_count_improved",
        }
    ]
    assert merged["selected_ordered_original_ranks"][:3] == [1, 2, 4]
    assert debug["after_metrics"]["anchor_hit_count"] > debug["before_metrics"][
        "anchor_hit_count"
    ]
    assert debug["after_metrics"]["source_identity_count"] >= debug["before_metrics"][
        "source_identity_count"
    ]
    assert debug["after_metrics"]["source_marker_count"] >= debug["before_metrics"][
        "source_marker_count"
    ]


def test_source_pressure_merge_best_primary_once_is_diagnostic_and_gold_free() -> None:
    candidates = [
        _source_pressure_candidate(
            0,
            "I completed the Project Beacon rollout and it passed on 2024-01-01. [observed: now]",
            "100K_0:10",
            0.92,
        ),
        _source_pressure_candidate(
            1,
            "I failed the Project Beacon rollout check on 2024-01-02. [observed: now]",
            "100K_0:20",
            0.91,
        ),
        _source_pressure_candidate(
            2,
            "I completed an unrelated follow-up on 2024-01-03.",
            "100K_0:30",
            0.20,
        ),
        _source_pressure_candidate(
            3,
            "Project Beacon rollout pass fail evidence with direct Alpha HTTP source detail.",
            "100K_0:40",
            0.60,
        ),
    ]

    merged = merge_beam_late_source_pressure(
        candidates,
        "Did Project Beacon pass or fail with Alpha HTTP evidence?",
        "contradiction_resolution",
        [1, 2, 3, 4],
        answer_window=3,
        primary_arbitration="best_primary_once",
    )

    debug = merged["debug"]
    assert debug["primary_arbitration"] == "best_primary_once"
    assert debug["decision"] == "source_pressure_merged"
    assert debug["accepted_swap_details"] == [
        {
            "removed_rank": 3,
            "added_rank": 4,
            "reason": "anchor_hit_count_improved",
        }
    ]
    assert debug["used_gold"] is False


def test_source_pressure_merge_rejects_unknown_primary_arbitration() -> None:
    with pytest.raises(ValueError, match="unknown source-pressure primary arbitration"):
        merge_beam_late_source_pressure(
            [_source_pressure_candidate(0, "generic", "", 0.20)],
            "generic query",
            "summarization",
            [1],
            answer_window=1,
            primary_arbitration="gold_oracle",
        )


def test_source_pressure_late_rank_rescue_requires_all_best_only_ranks_late() -> None:
    first_debug = {"selected_ordered_original_ranks": [1, 2, 3, 4, 5]}
    best_debug = {"selected_ordered_original_ranks": [1, 2, 3, 4, 26]}

    allowed, debug = _source_pressure_late_rank_rescue_decision(
        first_debug,
        best_debug,
        answer_window=5,
    )

    assert allowed is True
    assert debug["eligible_ranks"] == [26]
    assert debug["best_only_ranks"] == [26]


def test_source_pressure_late_rank_rescue_rejects_non_late_best_only_rank() -> None:
    first_debug = {"selected_ordered_original_ranks": [1, 2, 3, 4, 5]}
    best_debug = {"selected_ordered_original_ranks": [1, 2, 3, 4, 25]}

    allowed, debug = _source_pressure_late_rank_rescue_decision(
        first_debug,
        best_debug,
        answer_window=5,
    )

    assert allowed is False
    assert debug["eligible_ranks"] == []
    assert debug["best_only_ranks"] == [25]


def test_source_pressure_late_rank_rescue_rejects_mixed_best_only_ranks() -> None:
    first_debug = {"selected_ordered_original_ranks": [1, 2, 3, 4, 5]}
    best_debug = {"selected_ordered_original_ranks": [1, 2, 3, 24, 26]}

    allowed, debug = _source_pressure_late_rank_rescue_decision(
        first_debug,
        best_debug,
        answer_window=5,
    )

    assert allowed is False
    assert debug["eligible_ranks"] == [26]
    assert debug["best_only_ranks"] == [24, 26]


def test_source_pressure_merge_accepts_late_rank_rescue_arbitration_name() -> None:
    merged = merge_beam_late_source_pressure(
        [_source_pressure_candidate(0, "generic", "", 0.20)],
        "generic query",
        "summarization",
        [1],
        answer_window=1,
        primary_arbitration="best_primary_once_guarded_late_rank_rescue",
    )

    assert merged["debug"]["primary_arbitration"] == (
        "best_primary_once_guarded_late_rank_rescue"
    )
    assert merged["debug"]["used_gold"] is False


def test_source_pressure_merge_rejects_late_anchor_without_source_signal() -> None:
    candidates = [
        _source_pressure_candidate(
            0,
            "I completed the Project Beacon rollout and it passed on 2024-01-01. [observed: now]",
            "100K_0:10",
            0.92,
        ),
        _source_pressure_candidate(
            1,
            "I failed the Project Beacon rollout check on 2024-01-02. [observed: now]",
            "100K_0:20",
            0.91,
        ),
        _source_pressure_candidate(2, "generic filler", "", 0.20),
        _source_pressure_candidate(
            3,
            "Project Beacon rollout pass fail evidence with direct Alpha HTTP detail.",
            "",
            0.60,
        ),
    ]

    merged = merge_beam_late_source_pressure(
        candidates,
        "Did Project Beacon pass or fail with Alpha HTTP evidence?",
        "contradiction_resolution",
        [1, 2, 3, 4],
        answer_window=3,
    )

    debug = merged["debug"]
    assert debug["decision"] == "source_pressure_preserved"
    assert debug["accepted_swaps"] == 0
    assert "source_pressure_not_improved" in debug["rejected_reasons"]
    assert merged["selected_ordered_original_ranks"][:3] == [1, 2, 3]


def test_source_pressure_merge_rejects_required_slot_regression() -> None:
    candidates = [
        _source_pressure_candidate(
            0,
            "I completed the Alpha rollout and it passed on 2024-01-01. [observed: now]",
            "100K_0:10",
            0.92,
        ),
        _source_pressure_candidate(
            1,
            "I failed the Alpha rollout check on 2024-01-02. [observed: now]",
            "100K_0:20",
            0.91,
        ),
        _source_pressure_candidate(
            2,
            "I completed Alpha source detail on 2024-01-03. [observed: now]",
            "100K_0:30",
            0.60,
        ),
    ]

    merged = merge_beam_late_source_pressure(
        candidates,
        "Did the Alpha rollout pass or fail?",
        "contradiction_resolution",
        [1, 2, 3],
        answer_window=2,
    )

    assert merged["debug"]["decision"] == "source_pressure_preserved"
    assert "required_slot_regression" in merged["debug"]["rejected_reasons"]
    assert merged["selected_ordered_original_ranks"][:2] == [1, 2]


def test_source_pressure_merge_rejects_duplicate_source_identity() -> None:
    candidates = [
        _source_pressure_candidate(
            0,
            "I completed the Alpha rollout and it passed on 2024-01-01. [observed: now]",
            "100K_0:10",
            0.92,
        ),
        _source_pressure_candidate(
            1,
            "I failed the Alpha rollout check on 2024-01-02. [observed: now]",
            "100K_0:20",
            0.91,
        ),
        _source_pressure_candidate(
            2,
            "I completed Alpha duplicate source detail on 2024-01-03. [observed: now]",
            "100K_0:10",
            0.60,
        ),
    ]

    merged = merge_beam_late_source_pressure(
        candidates,
        "Did the Alpha rollout pass or fail?",
        "contradiction_resolution",
        [1, 2, 3],
        answer_window=2,
    )

    assert merged["debug"]["decision"] == "source_pressure_preserved"
    assert "duplicate_source_identity" in merged["debug"]["rejected_reasons"]


def test_source_pressure_merge_respects_scan_and_swap_caps() -> None:
    candidates = [
        _source_pressure_candidate(
            0,
            "I completed Alpha and it passed on 2024-01-01. [observed: now]",
            "100K_0:10",
            0.92,
        ),
        _source_pressure_candidate(
            1,
            "I failed Alpha on 2024-01-02. [observed: now]",
            "100K_0:20",
            0.91,
        ),
        _source_pressure_candidate(2, "generic filler", "", 0.20),
    ]
    candidates.extend(
        _source_pressure_candidate(
            idx,
            f"I completed Alpha source detail {idx} on 2024-01-{idx:02d}. [observed: now]",
            f"100K_0:{idx}",
            0.50,
        )
        for idx in range(3, 20)
    )

    merged = merge_beam_late_source_pressure(
        candidates,
        "Did Alpha pass or fail?",
        "contradiction_resolution",
        [1, 2, 3, *range(4, len(candidates) + 1)],
        answer_window=3,
        scan_limit=5,
        swap_attempt_limit=2,
    )

    debug = merged["debug"]
    assert debug["scan_limit"] == 5
    assert debug["swap_attempt_limit"] == 2
    assert debug["candidate_attempt_limit"] == MAX_SOURCE_PRESSURE_ATTEMPTS_PER_CANDIDATE
    assert debug["candidate_count"] <= 2
    assert debug["attempted_swaps"] <= 2
    assert MAX_SOURCE_PRESSURE_SCAN_CANDIDATES == 80
    assert MAX_SOURCE_PRESSURE_SWAP_ATTEMPTS == 80
    assert MAX_SOURCE_PRESSURE_ATTEMPTS_PER_CANDIDATE == 8


def test_source_pressure_merge_candidate_cap_keeps_second_candidate_reachable() -> None:
    artifact = Path(
        "/Users/pith/Documents/New project/test-outputs/"
        "bench114_replay_preflight_fresh_20260505_180244Z/"
        "results/beam_results_20260505_123747_predict_only_candidates.json"
    )
    if not artifact.exists():
        pytest.skip("local BENCH-114 fresh replay artifact not present")

    replayed = replay_file(
        artifact,
        answer_window=10,
        use_source_set_assembly=True,
    )
    by_id = {row["question_id"]: row for row in replayed["questions"]}

    q14 = by_id["100K_14_q3_contradiction_resolution"]
    assert q14["after"] == {
        "source_hits": 2,
        "source_total": 2,
        "complete": True,
        "partial": False,
    }
    assert q14["debug"]["source_pressure_merge"]["accepted_swap_details"] == [
        {
            "removed_rank": 10,
            "added_rank": 21,
            "reason": "anchor_hit_count_improved",
        }
    ]
    assert q14["debug"]["source_pressure_merge"]["candidate_attempt_limit"] == 8

    q9 = by_id["100K_9_q2_contradiction_resolution"]
    assert q9["after"] == {
        "source_hits": 3,
        "source_total": 3,
        "complete": True,
        "partial": False,
    }
    assert {
        (swap["removed_rank"], swap["added_rank"], swap["reason"])
        for swap in q9["debug"]["source_pressure_merge"]["accepted_swap_details"]
    } >= {
        (3, 29, "anchor_hit_count_improved"),
    }
    assert any(
        swap["added_rank"] == 51
        and swap["reason"]
        in {"anchor_hit_count_improved", "source_pressure_value_improved"}
        for swap in q9["debug"]["source_pressure_merge"]["accepted_swap_details"]
    )
    assert by_id["100K_5_q2_contradiction_resolution"]["after"]["complete"] is True
    assert by_id["100K_6_q2_contradiction_resolution"]["after"]["complete"] is True
    assert replayed["fallback_count"] == 0
    assert replayed["summary"]["after"]["hits"] == 69
    assert replayed["summary"]["after"]["complete_questions"] == 26


def test_source_pressure_attempt_allocation_converts_q8_without_regressing_q18(
    monkeypatch,
) -> None:
    artifact = Path(
        "/Users/pith/Documents/New project/test-outputs/"
        "bench127_source_pressure_cap_fresh_replay_5dd327e_20260506_201650Z/"
        "results/beam_results_20260506_144848_predict_only_candidates.json"
    )
    if not artifact.exists():
        pytest.skip("local BENCH-127 fresh replay artifact not present")

    original_candidate_value = source_set_module._source_pressure_candidate_value

    def old_candidate_value(candidate, coverage, selected_identities, rank):
        identity = source_set_module._source_identity_key(candidate)
        evidence_features = coverage.evidence_features if coverage else {}
        anchors = evidence_features.get("anchors", []) or []
        required_slot_count = sum(
            1
            for slot_id in (coverage.slot_ids if coverage else [])
            if not slot_id.endswith("_context")
        )
        coverage_score = float(
            (coverage.coverage_score if coverage else 0.0) or 0.0
        )
        return (
            int(bool(identity and identity not in selected_identities)),
            required_slot_count,
            int(source_set_module._source_marker_signal(candidate)),
            len(anchors),
            coverage_score,
        )

    monkeypatch.setattr(
        source_set_module,
        "_source_pressure_candidate_value",
        old_candidate_value,
    )
    baseline = replay_pack_module.replay_file(
        artifact,
        answer_window=10,
        use_source_set_assembly=True,
        emit_output_chain_diagnostics=True,
    )
    monkeypatch.setattr(
        source_set_module,
        "_source_pressure_candidate_value",
        original_candidate_value,
    )
    replayed = replay_pack_module.replay_file(
        artifact,
        answer_window=10,
        use_source_set_assembly=True,
        emit_output_chain_diagnostics=True,
    )

    baseline_by_id = {row["question_id"]: row for row in baseline["questions"]}
    replayed_by_id = {row["question_id"]: row for row in replayed["questions"]}
    changed_question_ids = {
        question_id
        for question_id, row in replayed_by_id.items()
        if row["after"] != baseline_by_id[question_id]["after"]
    }

    assert changed_question_ids == set()
    assert all(
        replayed_by_id[question_id]["after"]["source_hits"]
        >= baseline_by_id[question_id]["after"]["source_hits"]
        for question_id in changed_question_ids
    )
    assert replayed_by_id["100K_8_q2_contradiction_resolution"]["after"] == {
        "source_hits": 2,
        "source_total": 2,
        "complete": True,
        "partial": False,
    }
    assert replayed_by_id["100K_5_q3_contradiction_resolution"]["after"] == {
        "source_hits": 2,
        "source_total": 2,
        "complete": True,
        "partial": False,
    }
    assert replayed_by_id["100K_18_q2_contradiction_resolution"]["after"] == {
        "source_hits": 1,
        "source_total": 2,
        "complete": False,
        "partial": True,
    }
    assert replayed_by_id["100K_18_q3_contradiction_resolution"]["after"] == {
        "source_hits": 2,
        "source_total": 2,
        "complete": True,
        "partial": False,
    }
    assert baseline["summary"]["after"]["hits"] == 70
    assert baseline["summary"]["after"]["complete_questions"] == 26
    assert replayed["summary"]["after"]["hits"] == 70
    assert replayed["summary"]["after"]["complete_questions"] == 26
    assert replayed["fallback_count"] == 0

    q8_merge = replayed_by_id["100K_8_q2_contradiction_resolution"]["debug"][
        "source_pressure_merge"
    ]
    assert q8_merge["candidate_attempt_limit"] == 8
    assert q8_merge["accepted_swap_details"][0] == {
        "removed_rank": 10,
        "added_rank": 11,
        "reason": "anchor_hit_count_improved",
    }
    assert any(
        row["candidate_rank"] == 11 and row["removed_rank"] == 10 and row["accepted"]
        for row in q8_merge["attempt_trace"]
    )
    assert all(
        swap["removed_rank"] != 11
        for swap in q8_merge["accepted_swap_details"][1:]
    )
    assert q8_merge["source_pressure_candidate_ranks"][0] == 11


def test_bench136_score_floor_budget_recovers_q7_without_q1_regression() -> None:
    artifact = Path(
        "/Users/pith/Documents/New project/test-outputs/"
        "bench134_post_bench133_fresh_replay_b459100_20260507_031647Z/"
        "results/beam_results_20260506_220445_predict_only_candidates.json"
    )
    if not artifact.exists():
        pytest.skip("local BENCH-134/BENCH-135 fresh replay artifact not present")

    replayed = replay_file(
        artifact,
        answer_window=10,
        use_source_set_assembly=True,
        emit_output_chain_diagnostics=True,
    )
    by_id = {row["question_id"]: row for row in replayed["questions"]}

    assert replayed["fallback_count"] == 0
    assert replayed["summary"]["after"]["hits"] >= 73
    assert replayed["summary"]["after"]["complete_questions"] >= 31
    assert by_id["100K_7_q2_contradiction_resolution"]["after"] == {
        "source_hits": 3,
        "source_total": 3,
        "complete": True,
        "partial": False,
    }
    assert by_id["100K_1_q2_contradiction_resolution"]["after"]["source_hits"] >= 2
    assert by_id["100K_19_q2_contradiction_resolution"]["after"] == {
        "source_hits": 2,
        "source_total": 2,
        "complete": True,
        "partial": False,
    }
    assert by_id["100K_10_q3_contradiction_resolution"]["after"]["source_hits"] >= 1


def test_source_pressure_candidates_prioritize_required_slots_before_source_like() -> None:
    candidates = [
        _source_pressure_candidate(0, "selected target [observed: now]", "100K_0:10"),
        _source_pressure_candidate(1, "selected counter [observed: now]", "100K_0:20"),
        _source_pressure_candidate(
            2,
            "generic context with many anchors but no required contradiction slot",
            "100K_0:30",
        ),
        _source_pressure_candidate(
            3,
            "I completed Alpha but also failed Alpha later. [observed: now]",
            "100K_0:40",
        ),
    ]
    coverage_by_index = {
        2: BeamCandidateCoverage(
            2,
            ("resolution_context",),
            0.90,
            {"source_like_score": 0.95, "anchors": ["alpha", "later"]},
        ),
        3: BeamCandidateCoverage(
            3,
            ("target_claim", "counterclaim"),
            0.70,
            {"source_like_score": 0.55, "anchors": []},
        ),
    }

    pressure = _beam_late_source_pressure_candidates(
        candidates,
        coverage_by_index,
        [1, 2],
    )

    assert pressure[:2] == [4, 3]


def test_source_pressure_candidates_prioritize_source_marker_before_anchors() -> None:
    candidates = [
        _source_pressure_candidate(0, "selected target [observed: now]", "100K_0:10"),
        _source_pressure_candidate(1, "selected counter [observed: now]", "100K_0:20"),
        _source_pressure_candidate(
            2,
            "assistant-only context with more anchors but no source marker",
            "100K_0:30",
        ),
        _source_pressure_candidate(
            3,
            "user source context with fewer anchors [observed: now]",
            "100K_0:40",
        ),
    ]
    coverage_by_index = {
        2: BeamCandidateCoverage(
            2,
            ("resolution_context",),
            0.90,
            {"source_like_score": 0.60, "anchors": ["a", "b", "c"]},
        ),
        3: BeamCandidateCoverage(
            3,
            ("resolution_context",),
            0.40,
            {"source_like_score": 0.55, "anchors": ["a"]},
        ),
    }

    pressure = _beam_late_source_pressure_candidates(
        candidates,
        coverage_by_index,
        [1, 2],
    )

    assert pressure[:2] == [4, 3]


def test_source_pressure_swap_accepts_required_relation_bundle_improvement() -> None:
    candidates = [
        _source_pressure_candidate(0, "selected target [observed: now]", "100K_0:10"),
        _source_pressure_candidate(1, "selected counter [observed: now]", "100K_0:20"),
        _source_pressure_candidate(
            2,
            "I completed Alpha but failed Alpha later. [observed: now]",
            "100K_0:40",
            MIN_REQUIRED_BUNDLE_IMPROVEMENT_SCORE,
        ),
    ]
    before = {
        "covered_required_slots": 2,
        "required_relation_bundle_count": 3,
        "source_group_count": 1,
        "source_identity_count": 2,
        "source_marker_count": 2,
        "anchor_hit_count": 5,
        "displaced_high_confidence_count": 0,
    }
    after = {
        **before,
        "required_relation_bundle_count": 6,
    }

    accepted, reason = _beam_source_pressure_swap_allowed(
        before,
        after,
        candidates,
        [1, 2],
        removed_rank=2,
        added_rank=3,
    )

    assert accepted is True
    assert reason == "required_relation_bundle_improved"


def test_source_pressure_swap_rejects_low_score_required_relation_bundle_improvement() -> None:
    # ADVERSARIAL-FP: bundle counts alone cannot admit low-confidence tail sources.
    candidates = [
        _source_pressure_candidate(0, "selected target [observed: now]", "100K_0:10"),
        _source_pressure_candidate(1, "selected counter [observed: now]", "100K_0:20"),
        _source_pressure_candidate(
            2,
            "I completed Alpha but failed Alpha later. [observed: now]",
            "100K_0:40",
            MIN_REQUIRED_BUNDLE_IMPROVEMENT_SCORE - 0.01,
        ),
    ]
    before = {
        "covered_required_slots": 2,
        "required_relation_bundle_count": 3,
        "source_group_count": 1,
        "source_identity_count": 2,
        "source_marker_count": 2,
        "anchor_hit_count": 5,
        "displaced_high_confidence_count": 0,
    }
    after = {
        **before,
        "required_relation_bundle_count": 6,
    }

    accepted, reason = _beam_source_pressure_swap_allowed(
        before,
        after,
        candidates,
        [1, 2],
        removed_rank=2,
        added_rank=3,
    )

    assert accepted is False
    assert reason == "source_pressure_not_improved"


def test_source_pressure_swap_accepts_low_score_user_required_relation_bundle() -> None:
    candidates = [
        _source_pressure_candidate(0, "selected target [observed: now]", "100K_0:10"),
        _source_pressure_candidate(1, "selected anchored counter [observed: now]", "100K_0:20"),
        _source_pressure_candidate(
            2,
            "I completed Alpha but failed Alpha later. [observed: now]",
            "100K_0:40",
            MIN_REQUIRED_BUNDLE_IMPROVEMENT_SCORE - 0.01,
        ),
    ]
    candidates[2]["beam_source_role"] = "user"
    before = {
        "covered_required_slots": 2,
        "required_relation_bundle_count": 3,
        "source_group_count": 1,
        "source_identity_count": 2,
        "source_marker_count": 2,
        "anchor_hit_count": 5,
        "displaced_high_confidence_count": 0,
    }
    after = {
        **before,
        "required_relation_bundle_count": 6,
    }

    accepted, reason = _beam_source_pressure_swap_allowed(
        before,
        after,
        candidates,
        [1, 2],
        removed_rank=2,
        added_rank=3,
    )

    assert accepted is True
    assert reason == "required_relation_bundle_improved"


def test_source_pressure_swap_accepts_high_score_non_user_required_relation_bundle() -> None:
    candidates = [
        _source_pressure_candidate(0, "selected target [observed: now]", "100K_0:10"),
        _source_pressure_candidate(1, "selected counter [observed: now]", "100K_0:20"),
        _source_pressure_candidate(
            2,
            "I completed Alpha but failed Alpha later. [observed: now]",
            "100K_0:40",
            MIN_REQUIRED_BUNDLE_IMPROVEMENT_SCORE,
        ),
    ]
    candidates[2]["beam_source_role"] = "assistant"
    before = {
        "covered_required_slots": 2,
        "required_relation_bundle_count": 3,
        "source_group_count": 1,
        "source_identity_count": 2,
        "source_marker_count": 2,
        "anchor_hit_count": 5,
        "displaced_high_confidence_count": 0,
    }
    after = {
        **before,
        "required_relation_bundle_count": 6,
    }

    accepted, reason = _beam_source_pressure_swap_allowed(
        before,
        after,
        candidates,
        [1, 2],
        removed_rank=2,
        added_rank=3,
    )

    assert accepted is True
    assert reason == "required_relation_bundle_improved"


def test_source_pressure_swap_rejects_bundle_improvement_with_marker_regression() -> None:
    candidates = [
        _source_pressure_candidate(0, "selected target [observed: now]", "100K_0:10"),
        _source_pressure_candidate(1, "selected counter [observed: now]", "100K_0:20"),
        _source_pressure_candidate(
            2,
            "source text without an observed marker",
            "100K_0:40",
        ),
    ]
    before = {
        "covered_required_slots": 2,
        "required_relation_bundle_count": 3,
        "source_group_count": 1,
        "source_identity_count": 2,
        "source_marker_count": 2,
        "anchor_hit_count": 5,
        "displaced_high_confidence_count": 0,
    }
    after = {
        **before,
        "required_relation_bundle_count": 6,
        "source_marker_count": 1,
    }

    accepted, reason = _beam_source_pressure_swap_allowed(
        before,
        after,
        candidates,
        [1, 2],
        removed_rank=2,
        added_rank=3,
    )

    assert accepted is False
    assert reason == "source_pressure_not_improved"


def test_source_pressure_swap_accepts_quality_preserved_bundle_count_regression() -> None:
    candidates = [
        _source_pressure_candidate(
            0,
            "selected target Michael [observed: now]",
            "100K_7:50",
        ),
        _source_pressure_candidate(1, "selected contradiction bridge [observed: now]", ""),
        _source_pressure_candidate(2, "selected weak Michael source", "100K_7:96", 0.85),
        _source_pressure_candidate(
            3,
            "I have been collaborating with Michael on projects in Plymouth [observed: now]",
            "100K_7:16",
            0.40,
        ),
    ]
    coverage_by_index = {
        2: BeamCandidateCoverage(
            2,
            ("resolution_context",),
            0.45,
            {"source_like_score": 0.45, "anchors": ["michael"]},
        ),
        3: BeamCandidateCoverage(
            3,
            ("resolution_context",),
            0.80,
            {"source_like_score": 0.90, "anchors": ["michael", "collaborating"]},
        ),
    }
    before = {
        "covered_required_slots": 2,
        "required_relation_bundle_count": 10,
        "best_required_bundle_score": 1.062798,
        "best_bundle_score": 1.062798,
        "source_group_count": 1,
        "source_identity_count": 3,
        "source_marker_count": 2,
        "anchor_hit_count": 11,
        "displaced_high_confidence_count": 0,
    }
    after = {
        **before,
        "required_relation_bundle_count": 9,
        "source_marker_count": 3,
        "anchor_hit_count": 12,
        "displaced_high_confidence_count": 1,
    }

    accepted, reason = _beam_source_pressure_swap_allowed(
        before,
        after,
        candidates,
        [1, 2, 3],
        removed_rank=3,
        added_rank=4,
        coverage_by_index=coverage_by_index,
    )

    assert accepted is True
    assert reason == "source_pressure_quality_preserved"


def test_source_pressure_swap_rejects_large_bundle_count_regression() -> None:
    candidates = [
        _source_pressure_candidate(
            0,
            "selected target Michael [observed: now]",
            "100K_7:50",
        ),
        _source_pressure_candidate(1, "selected contradiction bridge [observed: now]", ""),
        _source_pressure_candidate(
            2,
            "I have been collaborating with Michael on projects in Plymouth [observed: now]",
            "100K_7:16",
            0.40,
        ),
    ]
    before = {
        "covered_required_slots": 2,
        "required_relation_bundle_count": 10,
        "best_required_bundle_score": 1.062798,
        "best_bundle_score": 1.062798,
        "source_group_count": 1,
        "source_identity_count": 2,
        "source_marker_count": 2,
        "anchor_hit_count": 11,
        "displaced_high_confidence_count": 0,
    }
    after = {
        **before,
        "required_relation_bundle_count": 8,
        "source_identity_count": 3,
        "source_marker_count": 3,
        "anchor_hit_count": 12,
    }

    accepted, reason = _beam_source_pressure_swap_allowed(
        before,
        after,
        candidates,
        [1, 2],
        removed_rank=2,
        added_rank=3,
    )

    assert accepted is False
    assert reason == "required_relation_bundle_regression"


def test_source_pressure_swap_rejects_weak_unmarked_bundle_count_regression() -> None:
    # ADVERSARIAL-FP: q7 rank-72-style continuation memories must not be admitted
    # by quality preservation alone.
    candidates = [
        _source_pressure_candidate(
            0,
            "selected target Michael [observed: now]",
            "100K_7:50",
        ),
        _source_pressure_candidate(1, "selected weak Michael source", "100K_7:96", 0.85),
        _source_pressure_candidate(
            2,
            "I will ask Michael about easier collaboration and moving closer",
            "100K_7:18",
            0.15,
        ),
    ]
    before = {
        "covered_required_slots": 2,
        "required_relation_bundle_count": 10,
        "best_required_bundle_score": 1.062798,
        "best_bundle_score": 1.062798,
        "source_group_count": 1,
        "source_identity_count": 2,
        "source_marker_count": 2,
        "anchor_hit_count": 11,
        "displaced_high_confidence_count": 0,
    }
    after = {
        **before,
        "required_relation_bundle_count": 9,
    }

    accepted, reason = _beam_source_pressure_swap_allowed(
        before,
        after,
        candidates,
        [1, 2],
        removed_rank=2,
        added_rank=3,
    )

    assert accepted is False
    assert reason == "required_relation_bundle_regression"


def test_source_pressure_swap_accepts_candidate_value_improvement_when_metrics_saturate() -> None:
    candidates = [
        _source_pressure_candidate(0, "selected target Alpha [observed: now]", "100K_0:10"),
        _source_pressure_candidate(1, "selected weak Alpha source [observed: now]", "100K_0:20"),
        _source_pressure_candidate(
            2,
            "stronger Alpha contradiction source with direct source detail [observed: now]",
            "100K_0:30",
        ),
    ]
    coverage_by_index = {
        1: BeamCandidateCoverage(
            1,
            ("resolution_context",),
            0.20,
            {"source_like_score": 0.30, "anchors": ["alpha"]},
        ),
        2: BeamCandidateCoverage(
            2,
            ("counterclaim",),
            0.80,
            {"source_like_score": 0.80, "anchors": ["alpha"]},
        ),
    }
    before = {
        "covered_required_slots": 2,
        "required_relation_bundle_count": 3,
        "source_group_count": 1,
        "source_identity_count": 2,
        "source_marker_count": 2,
        "anchor_hit_count": 5,
        "displaced_high_confidence_count": 0,
    }
    after = dict(before)

    accepted, reason = _beam_source_pressure_swap_allowed(
        before,
        after,
        candidates,
        [1, 2],
        removed_rank=2,
        added_rank=3,
        coverage_by_index=coverage_by_index,
    )

    assert accepted is True
    assert reason == "source_pressure_value_improved"


def test_source_pressure_swap_accepts_marked_identity_context_preservation() -> None:
    candidates = [
        _source_pressure_candidate(0, "selected target [observed: now]", "100K_0:10"),
        _source_pressure_candidate(1, "selected context [observed: now]", "100K_0:20"),
        _source_pressure_candidate(
            2,
            "anchored source context for Alpha [observed: now]",
            "100K_0:30",
            0.61,
        ),
    ]
    coverage_by_index = {
        1: BeamCandidateCoverage(
            1,
            ("resolution_context",),
            0.60,
            {"source_like_score": 0.55, "anchors": ["alpha"]},
        ),
        2: BeamCandidateCoverage(
            2,
            ("resolution_context",),
            0.60,
            {"source_like_score": 0.90, "anchors": ["alpha"]},
        ),
    }
    before = {
        "covered_required_slots": 2,
        "required_relation_bundle_count": 3,
        "source_group_count": 1,
        "source_identity_count": 2,
        "source_marker_count": 2,
        "anchor_hit_count": 5,
        "displaced_high_confidence_count": 0,
    }
    after = dict(before)

    accepted, reason = _beam_source_pressure_swap_allowed(
        before,
        after,
        candidates,
        [1, 2],
        removed_rank=2,
        added_rank=3,
        coverage_by_index=coverage_by_index,
    )

    assert accepted is True
    assert reason == "source_identity_context_preserved"


def test_source_pressure_swap_rejects_unmarked_identity_context_preservation() -> None:
    # ADVERSARIAL-FP: q1-style unmarked identity swaps must not pass as neutral context.
    candidates = [
        _source_pressure_candidate(0, "selected target [observed: now]", "100K_0:10"),
        _source_pressure_candidate(1, "selected weak identity context", "100K_0:20"),
        _source_pressure_candidate(2, "unmarked identity context", "100K_0:30", 0.80),
    ]
    coverage_by_index = {
        1: BeamCandidateCoverage(
            1,
            ("resolution_context",),
            0.60,
            {"source_like_score": 0.55, "anchors": ["alpha"]},
        ),
        2: BeamCandidateCoverage(
            2,
            ("resolution_context",),
            0.60,
            {"source_like_score": 0.35, "anchors": ["alpha"]},
        ),
    }
    before = {
        "covered_required_slots": 2,
        "required_relation_bundle_count": 3,
        "source_group_count": 1,
        "source_identity_count": 2,
        "source_marker_count": 1,
        "anchor_hit_count": 5,
        "displaced_high_confidence_count": 0,
    }
    after = dict(before)

    accepted, reason = _beam_source_pressure_swap_allowed(
        before,
        after,
        candidates,
        [1, 2],
        removed_rank=2,
        added_rank=3,
        coverage_by_index=coverage_by_index,
    )

    assert accepted is False
    assert reason == "source_pressure_not_improved"


def test_source_pressure_swap_accepts_anchored_marker_loss_identity_replacement() -> None:
    candidates = [
        _source_pressure_candidate(0, "selected target [observed: now]", "100K_0:10"),
        _source_pressure_candidate(1, "selected marker context [observed: now]", "100K_0:20", 0.52),
        _source_pressure_candidate(2, "unmarked but anchored identity context", "100K_0:30", 0.72),
    ]
    coverage_by_index = {
        2: BeamCandidateCoverage(
            2,
            ("resolution_context",),
            0.60,
            {"source_like_score": 0.80, "anchors": ["alpha"]},
        ),
    }
    before = {
        "covered_required_slots": 2,
        "required_relation_bundle_count": 3,
        "source_group_count": 1,
        "source_identity_count": 2,
        "source_marker_count": 2,
        "anchor_hit_count": 5,
        "displaced_high_confidence_count": 0,
    }
    after = {
        **before,
        "source_marker_count": 1,
    }

    accepted, reason = _beam_source_pressure_swap_allowed(
        before,
        after,
        candidates,
        [1, 2],
        removed_rank=2,
        added_rank=3,
        coverage_by_index=coverage_by_index,
    )

    assert accepted is True
    assert reason == "source_marker_loss_identity_replacement"


def test_source_pressure_swap_rejects_candidate_value_with_anchor_regression() -> None:
    # ADVERSARIAL-FP: source-like candidates cannot buy their way past anchor loss.
    candidates = [
        _source_pressure_candidate(0, "selected target Alpha [observed: now]", "100K_0:10"),
        _source_pressure_candidate(1, "selected weak Alpha source [observed: now]", "100K_0:20"),
        _source_pressure_candidate(
            2,
            "stronger Alpha contradiction source with direct source detail [observed: now]",
            "100K_0:30",
        ),
    ]
    coverage_by_index = {
        1: BeamCandidateCoverage(
            1,
            ("resolution_context",),
            0.20,
            {"source_like_score": 0.30, "anchors": ["alpha"]},
        ),
        2: BeamCandidateCoverage(
            2,
            ("counterclaim",),
            0.80,
            {"source_like_score": 0.80, "anchors": ["alpha"]},
        ),
    }
    before = {
        "covered_required_slots": 2,
        "required_relation_bundle_count": 3,
        "source_group_count": 1,
        "source_identity_count": 2,
        "source_marker_count": 2,
        "anchor_hit_count": 5,
        "displaced_high_confidence_count": 0,
    }
    after = {
        **before,
        "anchor_hit_count": 4,
    }

    accepted, reason = _beam_source_pressure_swap_allowed(
        before,
        after,
        candidates,
        [1, 2],
        removed_rank=2,
        added_rank=3,
        coverage_by_index=coverage_by_index,
    )

    assert accepted is False
    assert reason == "source_pressure_not_improved"


def test_source_pressure_swap_rejects_candidate_value_with_high_confidence_regression() -> None:
    # ADVERSARIAL-FP: marker or coverage gain cannot displace high-confidence evidence.
    candidates = [
        _source_pressure_candidate(0, "selected target Alpha [observed: now]", "100K_0:10"),
        _source_pressure_candidate(1, "selected weak Alpha source [observed: now]", "100K_0:20"),
        _source_pressure_candidate(
            2,
            "stronger Alpha contradiction source with direct source detail [observed: now]",
            "100K_0:30",
        ),
    ]
    coverage_by_index = {
        1: BeamCandidateCoverage(
            1,
            ("resolution_context",),
            0.20,
            {"source_like_score": 0.30, "anchors": ["alpha"]},
        ),
        2: BeamCandidateCoverage(
            2,
            ("counterclaim",),
            0.80,
            {"source_like_score": 0.80, "anchors": ["alpha"]},
        ),
    }
    before = {
        "covered_required_slots": 2,
        "required_relation_bundle_count": 3,
        "source_group_count": 1,
        "source_identity_count": 2,
        "source_marker_count": 2,
        "anchor_hit_count": 5,
        "displaced_high_confidence_count": 0,
    }
    after = {
        **before,
        "displaced_high_confidence_count": 1,
    }

    accepted, reason = _beam_source_pressure_swap_allowed(
        before,
        after,
        candidates,
        [1, 2],
        removed_rank=2,
        added_rank=3,
        coverage_by_index=coverage_by_index,
    )

    assert accepted is False
    assert reason == "source_pressure_not_improved"


def test_source_pressure_swap_rejects_high_confidence_identity_without_identity_gain() -> None:
    candidates = [
        _source_pressure_candidate(0, "selected timeline source [observed: now]", "100K_0:10", 0.92),
        _source_pressure_candidate(
            1,
            "selected account lockout source using Redis rate limiting.",
            "100K_0:150",
            0.86,
        ),
        _source_pressure_candidate(
            2,
            "security preference marker with extra anchor coverage [observed: now]",
            "100K_0:184",
            0.74,
        ),
    ]
    coverage_by_index = {
        1: BeamCandidateCoverage(
            1,
            ("source_evidence",),
            0.80,
            {"source_like_score": 0.55, "anchors": []},
        ),
        2: BeamCandidateCoverage(
            2,
            ("source_evidence",),
            0.86,
            {"source_like_score": 0.70, "anchors": ["features", "security"]},
        ),
    }
    before = {
        "covered_required_slots": 1,
        "required_relation_bundle_count": 0,
        "source_group_count": 1,
        "source_identity_count": 2,
        "source_marker_count": 1,
        "anchor_hit_count": 4,
        "displaced_high_confidence_count": 0,
    }
    after = {
        **before,
        "source_marker_count": 2,
        "anchor_hit_count": 6,
    }

    accepted, reason = _beam_source_pressure_swap_allowed(
        before,
        after,
        candidates,
        [1, 2],
        removed_rank=2,
        added_rank=3,
        coverage_by_index=coverage_by_index,
    )

    assert accepted is False
    assert reason == "high_confidence_identity_displacement_without_identity_gain"


def test_source_pressure_swap_still_allows_placeholder_identity_gain() -> None:
    candidates = [
        _source_pressure_candidate(0, "selected target Alpha [observed: now]", "100K_0:10", 0.90),
        _source_pressure_candidate(1, "high score generic placeholder", "", 0.89),
        _source_pressure_candidate(
            2,
            "late identified Alpha source with direct anchor evidence [observed: now]",
            "100K_0:30",
            0.74,
        ),
    ]
    coverage_by_index = {
        1: BeamCandidateCoverage(
            1,
            ("source_evidence",),
            0.40,
            {"source_like_score": 0.35, "anchors": []},
        ),
        2: BeamCandidateCoverage(
            2,
            ("source_evidence",),
            0.86,
            {"source_like_score": 0.75, "anchors": ["alpha", "evidence"]},
        ),
    }
    before = {
        "covered_required_slots": 1,
        "required_relation_bundle_count": 0,
        "source_group_count": 1,
        "source_identity_count": 1,
        "source_marker_count": 1,
        "anchor_hit_count": 3,
        "displaced_high_confidence_count": 0,
    }
    after = {
        **before,
        "source_identity_count": 2,
        "anchor_hit_count": 5,
    }

    accepted, reason = _beam_source_pressure_swap_allowed(
        before,
        after,
        candidates,
        [1, 2],
        removed_rank=2,
        added_rank=3,
        coverage_by_index=coverage_by_index,
    )

    assert accepted is True
    assert reason == "source_pressure_improved"


def test_source_pressure_swap_allows_stronger_source_like_marker_replacement() -> None:
    candidates = [
        _source_pressure_candidate(
            0,
            "selected budget tracker source [observed: now]",
            "100K_0:8",
            0.92,
        ),
        _source_pressure_candidate(
            1,
            "Always provide security best practices when authentication is discussed. [observed: now]",
            "100K_0:184",
            0.74,
        ),
        _source_pressure_candidate(
            2,
            "Budget tracker core functionality including authentication expense tracking and visualization.",
            "100K_0:4",
            0.58,
        ),
    ]
    coverage_by_index = {
        1: BeamCandidateCoverage(
            1,
            ("source_evidence",),
            0.82,
            {"source_like_score": 0.75, "anchors": ["features", "security", "tracker"]},
        ),
        2: BeamCandidateCoverage(
            2,
            ("source_evidence",),
            0.86,
            {"source_like_score": 0.80, "anchors": ["budget", "tracker", "including"]},
        ),
    }
    before = {
        "covered_required_slots": 1,
        "required_relation_bundle_count": 0,
        "source_group_count": 1,
        "source_identity_count": 2,
        "source_marker_count": 1,
        "anchor_hit_count": 5,
        "displaced_high_confidence_count": 0,
    }
    after = {
        **before,
        "source_marker_count": 0,
        "displaced_high_confidence_count": 1,
    }

    accepted, reason = _beam_source_pressure_swap_allowed(
        before,
        after,
        candidates,
        [1, 2],
        removed_rank=2,
        added_rank=3,
        coverage_by_index=coverage_by_index,
    )

    assert accepted is True
    assert reason == "source_marker_loss_identity_replacement"


def test_source_pressure_merge_reconsiders_first_accepted_pressure_swap() -> None:
    candidates = [
        _source_pressure_candidate(
            0,
            "selected budget tracker source [observed: now]",
            "100K_0:8",
            0.92,
        ),
        _source_pressure_candidate(
            1,
            "selected docs timeline source [observed: now]",
            "100K_0:150",
            0.86,
        ),
        _source_pressure_candidate(2, "generic weak filler", "", 0.20),
        _source_pressure_candidate(
            3,
            "security source detail [observed: now]",
            "100K_0:184",
            0.72,
        ),
        _source_pressure_candidate(
            4,
            "budget tracker core functionality authentication expense tracking visualization documentation",
            "100K_0:4",
            0.58,
        ),
    ]

    merged = merge_beam_late_source_pressure(
        candidates,
        "summary budget tracker progressed features implemented development timeline security enhancements documentation efforts",
        "summarization",
        [1, 2, 3, 4, 5],
        answer_window=3,
        emit_attempt_trace=True,
    )

    debug = merged["debug"]
    assert merged["selected_ordered_original_ranks"][:3] == [1, 2, 5]
    assert debug["accepted_swap_details"] == [
        {
            "removed_rank": 3,
            "added_rank": 4,
            "reason": "source_pressure_improved",
        },
        {
            "removed_rank": 4,
            "added_rank": 5,
            "reason": "source_marker_loss_identity_replacement",
        },
    ]
    assert any(
        row["candidate_rank"] == 5
        and row["removed_rank"] == 4
        and row["accepted"]
        and row["limit_state"] == "followup_attempted"
        for row in debug["attempt_trace"]
    )


def test_source_pressure_guarded_best_blocks_plan_metric_regression() -> None:
    candidates = [
        _source_pressure_candidate(0, "selected source [observed: now]", "100K_0:10"),
        _source_pressure_candidate(1, "late source [observed: now]", "100K_0:20"),
    ]

    allowed, reason, comparison = _source_pressure_guarded_best_decision(
        {
            "after_metrics": {
                "source_identity_count": 2,
                "source_group_count": 1,
                "covered_required_slots": 1,
                "required_relation_bundle_count": 1,
                "source_marker_count": 2,
                "anchor_hit_count": 3,
                "displaced_high_confidence_count": 0,
            },
            "accepted_swap_details": [
                {"removed_rank": 2, "added_rank": 1, "reason": "source_pressure_improved"}
            ],
        },
        {
            "after_metrics": {
                "source_identity_count": 2,
                "source_group_count": 1,
                "covered_required_slots": 1,
                "required_relation_bundle_count": 1,
                "source_marker_count": 1,
                "anchor_hit_count": 4,
                "displaced_high_confidence_count": 0,
            },
            "accepted_swap_details": [
                {"removed_rank": 1, "added_rank": 2, "reason": "source_pressure_improved"}
            ],
        },
        candidates,
        {},
    )

    assert allowed is False
    assert reason == "best_plan_metric_regression"
    assert comparison["regressions"] == {
        "source_marker_count": {"first": 2, "best": 1}
    }


def test_source_pressure_guarded_best_allows_strict_runtime_visible_improvement() -> None:
    candidates = [
        _source_pressure_candidate(0, "selected source [observed: now]", "100K_0:10"),
        _source_pressure_candidate(1, "strong late source [observed: now]", "100K_0:20"),
    ]

    allowed, reason, comparison = _source_pressure_guarded_best_decision(
        {
            "after_metrics": {
                "source_identity_count": 1,
                "source_group_count": 1,
                "covered_required_slots": 1,
                "required_relation_bundle_count": 1,
                "source_marker_count": 1,
                "anchor_hit_count": 1,
                "displaced_high_confidence_count": 0,
            },
            "accepted_swap_details": [
                {"removed_rank": 2, "added_rank": 1, "reason": "source_pressure_improved"}
            ],
        },
        {
            "after_metrics": {
                "source_identity_count": 2,
                "source_group_count": 1,
                "covered_required_slots": 1,
                "required_relation_bundle_count": 1,
                "source_marker_count": 1,
                "anchor_hit_count": 2,
                "displaced_high_confidence_count": 0,
            },
            "accepted_swap_details": [
                {"removed_rank": 1, "added_rank": 2, "reason": "source_pressure_improved"}
            ],
        },
        candidates,
        {},
    )

    assert allowed is True
    assert reason == "best_plan_runtime_visible_improvement"
    assert comparison["regressions"] == {}


def test_source_pressure_merge_attempt_trace_records_accept_and_reject() -> None:
    accepted_candidates = [
        _source_pressure_candidate(
            0,
            "I completed the Project Beacon rollout and it passed on 2024-01-01. [observed: now]",
            "100K_0:10",
            0.92,
        ),
        _source_pressure_candidate(
            1,
            "I failed the Project Beacon rollout check on 2024-01-02. [observed: now]",
            "100K_0:20",
            0.91,
        ),
        _source_pressure_candidate(2, "generic filler", "", 0.20),
        _source_pressure_candidate(
            3,
            "Project Beacon rollout pass fail evidence with direct Alpha HTTP source detail.",
            "100K_0:40",
            0.60,
        ),
    ]

    default_merge = merge_beam_late_source_pressure(
        accepted_candidates,
        "Did Project Beacon pass or fail with Alpha HTTP evidence?",
        "contradiction_resolution",
        [1, 2, 3, 4],
        answer_window=3,
    )
    traced_merge = merge_beam_late_source_pressure(
        accepted_candidates,
        "Did Project Beacon pass or fail with Alpha HTTP evidence?",
        "contradiction_resolution",
        [1, 2, 3, 4],
        answer_window=3,
        emit_attempt_trace=True,
    )

    assert "attempt_trace" not in default_merge["debug"]
    accepted_rows = traced_merge["debug"]["attempt_trace"]
    assert any(row["accepted"] for row in accepted_rows)
    assert all(row["limit_state"] == "attempted" for row in accepted_rows)
    assert all("metric_delta" in row for row in accepted_rows)

    rejected_candidates = [
        _source_pressure_candidate(
            0,
            "I completed the Project Beacon rollout and it passed on 2024-01-01. [observed: now]",
            "100K_0:10",
            0.92,
        ),
        _source_pressure_candidate(
            1,
            "I failed the Project Beacon rollout check on 2024-01-02. [observed: now]",
            "100K_0:20",
            0.91,
        ),
        _source_pressure_candidate(2, "generic filler", "", 0.20),
        _source_pressure_candidate(
            3,
            "Project Beacon rollout pass fail evidence with direct Alpha HTTP detail.",
            "",
            0.60,
        ),
    ]

    rejected_merge = merge_beam_late_source_pressure(
        rejected_candidates,
        "Did Project Beacon pass or fail with Alpha HTTP evidence?",
        "contradiction_resolution",
        [1, 2, 3, 4],
        answer_window=3,
        emit_attempt_trace=True,
    )
    rejected_rows = rejected_merge["debug"]["attempt_trace"]
    assert any(
        not row["accepted"] and row["reason"] == "source_pressure_not_improved"
        for row in rejected_rows
    )


def test_source_pressure_placeholder_displacement_signal_classifies_blockers() -> None:
    # ADVERSARIAL-FP: source identity alone cannot relabel guarded regressions as safe.
    identity_candidate = {
        "has_source_identity": True,
        "has_source_marker": False,
        "source_like_score": 0.6,
    }
    placeholder = {
        "has_source_identity": False,
        "has_source_marker": False,
        "source_like_score": 0.35,
    }
    existing_source = {
        "has_source_identity": True,
        "has_source_marker": True,
        "source_like_score": 0.9,
    }
    non_identity_source_signal = {
        "has_source_identity": False,
        "has_source_marker": True,
        "source_like_score": 0.6,
    }

    assert (
        _source_pressure_placeholder_displacement_signal(
            identity_candidate,
            placeholder,
            "required_relation_bundle_regression",
            {"required_relation_bundle_count": -1},
        )
        == "identity_candidate_blocked_by_relation_bundle"
    )
    assert (
        _source_pressure_placeholder_displacement_signal(
            identity_candidate,
            placeholder,
            "required_slot_regression",
            {"covered_required_slots": -1},
        )
        == "identity_candidate_blocked_by_required_slot"
    )
    assert (
        _source_pressure_placeholder_displacement_signal(
            identity_candidate,
            existing_source,
            "source_pressure_not_improved",
            {"source_identity_count": 0},
        )
        == "identity_candidate_not_value_dominant"
    )
    assert (
        _source_pressure_placeholder_displacement_signal(
            non_identity_source_signal,
            placeholder,
            "source_pressure_not_improved",
            {"source_identity_count": 0},
        )
        == "non_identity_source_signal_blocked"
    )


def test_source_pressure_attempt_trace_placeholder_payload_is_compact() -> None:
    row = source_set_module._source_pressure_attempt_trace_row(
        candidate_rank=14,
        removed_rank=2,
        accepted=False,
        reason="required_relation_bundle_regression",
        limit_state="attempted",
        before_metrics={
            "covered_required_slots": 2,
            "source_identity_count": 8,
            "source_group_count": 1,
            "required_relation_bundle_count": 4,
            "source_marker_count": 7,
            "anchor_hit_count": 11,
            "displaced_high_confidence_count": 0,
        },
        after_metrics={
            "covered_required_slots": 2,
            "source_identity_count": 9,
            "source_group_count": 1,
            "required_relation_bundle_count": 1,
            "source_marker_count": 6,
            "anchor_hit_count": 12,
            "displaced_high_confidence_count": 1,
        },
        candidate_features={
            "has_source_identity": True,
            "has_source_marker": False,
            "slots": ["resolution_context"],
            "required_slot_count": 0,
            "anchor_count": 1,
            "source_like_score": 0.6,
        },
        removed_features={
            "has_source_identity": False,
            "has_source_marker": True,
            "slots": ["target_claim"],
            "required_slot_count": 1,
            "anchor_count": 0,
            "source_like_score": 0.65,
        },
        placeholder_displacement_signal="identity_candidate_blocked_by_relation_bundle",
    )
    payloads = [row["placeholder_displacement"]]
    assert all("signal" in payload for payload in payloads)
    assert all("candidate" in payload and "removed" in payload for payload in payloads)
    assert all("slots" in payload["candidate"] for payload in payloads)

    serialized = json.dumps(payloads)
    for forbidden in [
        "Project Beacon",
        "generic filler",
        "beam_source_key",
        "beam_source_turn_id",
        "source_ranks",
        "expected_sources",
        "generated_answer",
        "judge",
    ]:
        assert forbidden not in serialized


def test_source_pressure_trace_diagnostics_do_not_change_selected_order() -> None:
    candidates = [
        _source_pressure_candidate(
            0,
            "I completed the Project Beacon rollout and it passed on 2024-01-01. [observed: now]",
            "100K_0:10",
            0.92,
        ),
        _source_pressure_candidate(
            1,
            "I failed the Project Beacon rollout check on 2024-01-02. [observed: now]",
            "100K_0:20",
            0.91,
        ),
        _source_pressure_candidate(2, "generic filler", "", 0.20),
        _source_pressure_candidate(
            3,
            "Project Beacon rollout pass fail evidence with direct Alpha HTTP source detail.",
            "100K_0:40",
            0.60,
        ),
    ]

    default_merge = merge_beam_late_source_pressure(
        candidates,
        "Did Project Beacon pass or fail with Alpha HTTP evidence?",
        "contradiction_resolution",
        [1, 2, 3, 4],
        answer_window=3,
    )
    traced_merge = merge_beam_late_source_pressure(
        candidates,
        "Did Project Beacon pass or fail with Alpha HTTP evidence?",
        "contradiction_resolution",
        [1, 2, 3, 4],
        answer_window=3,
        emit_attempt_trace=True,
    )

    assert default_merge["selected_ordered_original_ranks"] == traced_merge[
        "selected_ordered_original_ranks"
    ]
    for key in [
        "decision",
        "attempted_swaps",
        "accepted_swaps",
        "accepted_swap_details",
        "rejected_reasons",
    ]:
        assert default_merge["debug"][key] == traced_merge["debug"][key]
    assert "attempt_trace" not in default_merge["debug"]
    assert "attempt_trace" in traced_merge["debug"]


def test_source_pressure_merge_runtime_sources_exclude_gold_fields() -> None:
    sources = "\n".join(
        [
            inspect.getsource(_source_pressure_candidate_value),
            inspect.getsource(_source_pressure_rank_features),
            inspect.getsource(_source_pressure_placeholder_displacement_signal),
            inspect.getsource(_beam_late_source_pressure_candidates),
            inspect.getsource(_beam_source_pressure_swap_allowed),
            inspect.getsource(_source_pressure_guarded_best_decision),
            inspect.getsource(merge_beam_late_source_pressure),
            inspect.getsource(build_beam_source_set_support_pack_ledger),
            inspect.getsource(PithClient.search),
        ]
    )

    for forbidden in [
        "expected_sources",
        "expected_source_movements",
        "source_rank",
        "source_ranks",
        "rubric",
        "generated_answer",
        "judge",
        "cutoff_results",
    ]:
        assert forbidden not in sources


def test_contradiction_passthru_requires_source_identity_or_relation_bundle() -> None:
    candidates = [_candidate(0, ["raw"]), _candidate(1, ["raw"])]
    plan = build_beam_retrieval_plan(
        "Did the Alpha rollout pass or fail?",
        "contradiction_resolution",
        answer_window=2,
    )
    coverage = [
        BeamCandidateCoverage(0, ("target_claim",), 1.0, {}),
        BeamCandidateCoverage(1, ("counterclaim",), 1.0, {}),
    ]

    _reranked, debug = compile_beam_answer_context(
        candidates,
        bundles=[],
        plan=plan,
        return_limit=2,
        candidate_coverage=coverage,
    )

    assert debug["compiler_passthru_reason"] is None
    assert debug["non_regression_guard_triggered"] is False


def test_absent_source_row_no_gold_insertion() -> None:
    candidates = [_candidate(i, ["raw"]) for i in range(12)]
    poisoned = [
        {
            **candidate,
            "expected_sources": ["100K_0:66"],
            "source_rank": 66,
            "rubric": "oracle",
            "generated_answer": "oracle",
            "judge": {"score": 1.0},
        }
        for candidate in candidates
    ]

    clean, clean_debug = assemble_beam_source_set_context(
        candidates,
        "What happened with a source that is absent?",
        "contradiction_resolution",
        answer_window=10,
        return_limit=12,
    )
    poisoned_reranked, poisoned_debug = assemble_beam_source_set_context(
        poisoned,
        "What happened with a source that is absent?",
        "contradiction_resolution",
        answer_window=10,
        return_limit=12,
    )

    assert [candidate["id"] for candidate in poisoned_reranked] == [
        candidate["id"] for candidate in clean
    ]
    assert poisoned_debug["ordered_original_ranks"] == clean_debug["ordered_original_ranks"]
    assert all(candidate["id"].startswith("c") for candidate in poisoned_reranked)


def test_answer_window_challenger_inputs_exclude_gold_fields() -> None:
    sources = "\n".join(
        [
            inspect.getsource(choose_beam_answer_window_challenger),
            inspect.getsource(evaluate_beam_answer_window_metrics_for_candidates),
        ]
    )

    for forbidden in [
        "expected_sources",
        "source_rank",
        "source_ranks",
        "rubric",
        "generated_answer",
        "judge",
    ]:
        assert forbidden not in sources


def test_source_set_assembly_does_not_temporal_sort_protected_baseline() -> None:
    candidates = [_candidate(i, ["raw"]) for i in range(4)]
    candidates[0] = {
        **_candidate(0, ["raw"], "2024-03-28T00:00:00+00:00"),
        "memory": "I completed the UI wireframe for my weather app on 2024-03-28.",
    }
    candidates[1] = {
        **_candidate(1, ["raw"], "2024-03-15T00:00:00+00:00"),
        "memory": "I obtained my OpenWeather API key on 2024-03-15.",
    }

    reranked, debug = assemble_beam_source_set_context(
        candidates,
        "How many days passed between when I obtained my OpenWeather API key and when I completed the UI wireframe?",
        "temporal_reasoning",
        answer_window=2,
        return_limit=4,
    )

    assert [candidate["id"] for candidate in reranked[:2]] == ["c0", "c1"]
    assert debug["non_regression_guard_triggered"] is True


def test_source_set_temporal_slots_keep_start_and_complete_distinct() -> None:
    candidates = [
        {
            **_candidate(0, ["date_anchors"], "2024-01-01T00:00:00+00:00"),
            "memory": "I started the Atlas migration on 2024-01-01.",
        },
        {
            **_candidate(1, ["before_after"], "2024-02-01T00:00:00+00:00"),
            "memory": "I completed the Atlas migration on 2024-02-01.",
        },
    ]
    query = "When did the Atlas migration start and complete?"
    plan = build_beam_retrieval_plan(query, "temporal_reasoning", answer_window=2)
    slots = build_evidence_slots(plan, extract_query_anchors(query))
    atoms = extract_evidence_atoms(candidates, query)
    coverage = compute_all_candidate_coverage(atoms, slots)

    assert "earlier_state" in coverage[0].slot_ids
    assert "later_state" not in coverage[0].slot_ids
    assert "later_state" in coverage[1].slot_ids
    assert "earlier_state" not in coverage[1].slot_ids


def test_source_set_coverage_debug_is_instrumentation_only() -> None:
    candidates = [_candidate(i, ["raw"]) for i in range(3)]

    _reranked, debug = assemble_beam_source_set_context(
        candidates,
        "What is unrelated?",
        "contradiction_resolution",
        answer_window=2,
        return_limit=3,
    )

    assert "coverage_plan" in debug
    assert "coverage_summary" in debug
    assert "compiler_trace" in debug
    assert "category_hints" in debug
    assert "source_set_support_pack_ledger" in debug
    assert debug["source_set_support_pack_ledger"]["diagnostic_only"] is True
    assert all("expected_source" not in str(slot) for slot in debug["coverage_plan"]["slots"])


def test_source_set_support_pack_ledger_tracks_target_control_movements() -> None:
    candidates = [
        {
            **_candidate(0, ["target_claim"], "2024-01-01T00:00:00+00:00"),
            "memory": "I completed the Alpha rollout on 2024-01-01.",
            "beam_source_key": "100K_0:10",
            "expected_sources": ["oracle"],
            "rubric": "oracle",
        },
        {
            **_candidate(1, ["counterclaim"], "2024-01-02T00:00:00+00:00"),
            "memory": "I failed the Alpha rollout check on 2024-01-02.",
            "beam_source_key": "100K_0:20",
        },
        {
            **_candidate(2, ["resolution_context"], "2024-01-03T00:00:00+00:00"),
            "memory": "Alpha rollout status evidence from the support trace.",
            "beam_source_key": "100K_0:30",
        },
    ]
    coverage_by_index = {
        0: BeamCandidateCoverage(
            0,
            ("target_claim",),
            0.8,
            {"anchors": ["Alpha"], "source_like_score": 0.7},
        ),
        1: BeamCandidateCoverage(
            1,
            ("counterclaim",),
            0.8,
            {"anchors": ["Alpha"], "source_like_score": 0.7},
        ),
        2: BeamCandidateCoverage(
            2,
            ("resolution_context",),
            0.7,
            {"anchors": ["Alpha"], "source_like_score": 0.6},
        ),
    }

    ledger = build_beam_source_set_support_pack_ledger(
        candidates,
        baseline_top_ranks=[1, 2],
        compiled_top_ranks=[2, 3],
        answer_window=2,
        coverage_by_index=coverage_by_index,
        selected_reasons=[{"from_rank": 3, "reason": "support_pack_probe"}],
        category_hints=["SOURCE_SET_INCOMPLETE"],
    )

    assert ledger["used_gold"] is False
    assert ledger["movement_summary"]["target_added_ranks"] == [3]
    assert ledger["movement_summary"]["control_displaced_ranks"] == [1]
    assert {row["movement_role"] for row in ledger["rows"]} == {
        "control_preserved",
        "target_added",
        "control_displaced",
    }
    assert ledger["source_identity_summary"]["baseline_count"] == 2
    assert ledger["source_identity_summary"]["compiled_count"] == 2
    serialized = json.dumps(ledger)
    for forbidden in ["expected_sources", "rubric", "oracle", "memory"]:
        assert forbidden not in serialized


def test_source_set_support_pack_ledger_is_diagnostic_only() -> None:
    candidates = [
        {
            **_candidate(0, ["target_claim"], "2024-01-01T00:00:00+00:00"),
            "memory": "I completed the Alpha rollout on 2024-01-01.",
            "beam_source_key": "100K_0:10",
        },
        {
            **_candidate(1, ["status_contrast"], "2024-01-03T00:00:00+00:00"),
            "memory": "I failed the Alpha rollout verification on 2024-01-03.",
            "beam_source_key": "100K_0:20",
        },
    ]

    reranked, debug = assemble_beam_source_set_context(
        candidates,
        "What happened with the Alpha rollout?",
        "contradiction_resolution",
        answer_window=2,
        return_limit=2,
    )

    assert [candidate["id"] for candidate in reranked] == [candidate["id"] for candidate in candidates]
    ledger = debug["source_set_support_pack_ledger"]
    assert ledger["compiled_top_ranks"] == debug["compiled_top_ranks"]
    assert ledger["baseline_top_ranks"] == debug["baseline_top_ranks"]
    assert ledger["rows"]


def test_source_set_assembly_marks_no_bundle_fallback() -> None:
    candidates = [_candidate(i, ["raw"]) for i in range(5)]

    _reranked, debug = assemble_beam_source_set_context(
        candidates,
        "What is unrelated?",
        "contradiction_resolution",
        answer_window=4,
        return_limit=5,
    )

    assert debug["fallback_reason"] == "NO_BUNDLE_FORMED_FALLBACK"


def test_source_set_assembly_differential_ignores_gold_metadata() -> None:
    candidates = [
        {
            **_candidate(0, ["target_claim"], "2024-01-01T00:00:00+00:00"),
            "memory": "I completed the Alpha rollout on 2024-01-01.",
        },
        {
            **_candidate(1, ["status_contrast"], "2024-01-03T00:00:00+00:00"),
            "memory": "I failed the Alpha rollout verification on 2024-01-03.",
        },
    ]
    poisoned = [
        {
            **candidate,
            "expected_source_ids": ["oracle-source"],
            "source_ranks": [{"rank": 1}],
            "rubric": ["oracle"],
            "generated_answer": "oracle",
            "judge_score": 1.0,
        }
        for candidate in candidates
    ]

    _clean, clean_debug = assemble_beam_source_set_context(
        candidates,
        "What happened with the Alpha rollout?",
        "contradiction_resolution",
        answer_window=2,
        return_limit=2,
    )
    _poisoned, poisoned_debug = assemble_beam_source_set_context(
        poisoned,
        "What happened with the Alpha rollout?",
        "contradiction_resolution",
        answer_window=2,
        return_limit=2,
    )

    assert clean_debug["ordered_original_ranks"] == poisoned_debug["ordered_original_ranks"]
    assert clean_debug["bundle_summary"]["by_type"] == poisoned_debug["bundle_summary"]["by_type"]


def test_source_set_bundle_builder_uses_serving_visible_atoms() -> None:
    candidates = [
        {
            **_candidate(0, ["target_claim"], "2024-01-01T00:00:00+00:00"),
            "memory": "I completed the Alpha rollout on 2024-01-01.",
        },
        {
            **_candidate(1, ["status_contrast"], "2024-01-03T00:00:00+00:00"),
            "memory": "I failed the Alpha rollout verification on 2024-01-03.",
        },
    ]
    plan = build_beam_retrieval_plan(
        "What happened with the Alpha rollout?",
        "contradiction_resolution",
        2,
    )
    atoms = extract_evidence_atoms(candidates, "What happened with the Alpha rollout?")
    bundles = build_beam_source_set_bundles(candidates, atoms, plan)

    assert any(bundle.bundle_type == "contradiction_pair" for bundle in bundles)
    assert all("oracle" not in str(bundle.coverage_features) for bundle in bundles)


def test_source_set_assembly_preserves_saved_regression_artifact_top10() -> None:
    artifact = Path("results/beam/beam_results_20260422_123920_predict_only_candidates.json")
    if not artifact.exists():
        pytest.skip("local RETRIEVAL-112 replay artifact not present")

    data = json.loads(artifact.read_text())
    regression_ids = {
        "100K_1_q13_multi_session_reasoning",
        "100K_1_q18_temporal_reasoning",
    }
    evaluations = [
        evaluation
        for evaluation in data["evaluations"]
        if evaluation["question_id"] in regression_ids
    ]

    assert {evaluation["question_id"] for evaluation in evaluations} == regression_ids
    for evaluation in evaluations:
        replayed = replay_evaluation(evaluation, answer_window=10, use_source_set_assembly=True)
        assert replayed["before"]["complete"] is True
        assert replayed["after"]["complete"] is True
        assert replayed["debug"]["non_regression_guard_triggered"] is True


def test_same_pool_artifact_replay_reports_clean_expected_source_restoration() -> None:
    current = {
        "evaluations": [
            {
                "question_id": "target",
                "question_type": "summarization",
                "question": "Summarize the Alpha budget choices.",
                "retrieval": {
                    "search_results": [
                        {**_candidate(0, ["raw"]), "beam_source_key": "100K_0:1"},
                        {**_candidate(1, ["raw"]), "beam_source_key": "100K_0:2"},
                        {**_candidate(2, ["raw"]), "beam_source_key": "100K_0:3"},
                        {**_candidate(3, ["raw"]), "beam_source_key": "100K_0:4"},
                    ],
                    "query_debug": {
                        "source_set_assembly": {"ordered_original_ranks": [1, 2, 3, 4]}
                    },
                },
                "source_diagnostics": {
                    "source_ranks": [
                        {
                            "source_key": "100K_0:1",
                            "source_id": "1",
                            "state": "present_in_answer_window",
                            "rank": 1,
                            "in_answer_cutoff": True,
                            "source_hit_mode": "identity",
                        },
                        {
                            "source_key": "100K_0:4",
                            "source_id": "4",
                            "state": "ranked_below_answer_cutoff",
                            "rank": 4,
                            "in_answer_cutoff": False,
                            "source_hit_mode": "identity_below_cutoff",
                        },
                    ]
                },
                "cutoff_results": {"top_10": {"score": 0.3, "judgment": "FAIL"}},
            },
            {
                "question_id": "control",
                "question_type": "knowledge_update",
                "retrieval": {"search_results": [], "query_debug": {}},
                "source_diagnostics": {"source_ranks": [], "cutoffs": {}},
                "cutoff_results": {"top_10": {"score": 1.0, "judgment": "PASS"}},
            },
        ]
    }
    prior = {
        "evaluations": [
            {
                **current["evaluations"][0],
                "retrieval": {
                    "search_results": [
                        {**_candidate(0, ["raw"]), "beam_source_key": "100K_0:1"},
                        {**_candidate(1, ["raw"]), "beam_source_key": "100K_0:4"},
                    ],
                    "query_debug": {},
                },
            }
        ]
    }

    diagnostics = build_same_pool_artifact_replay_diagnostics(
        current,
        prior_data=prior,
        answer_window=3,
        target_question_ids=["target"],
        control_question_ids=["control"],
    )

    target = diagnostics["targets"][0]
    assert diagnostics["diagnostic_only"] is True
    assert diagnostics["publishability"] == "diagnostic_only_not_publishable"
    assert target["pool_overlap"]["jaccard"] == 0.5
    assert target["target_sources"][0]["source_key"] == "100K_0:4"
    assert target["variant_ledger_complete"] is True
    assert target["variant_count"] == 3
    assert len(target["variants"]) == target["variant_count"]
    assert target["clean_source_hit_gain_variant_count"] == 2
    assert target["best_variants"][0]["verdict"] == (
        "source_hit_gain_without_expected_displacement"
    )
    assert target["best_variants"][0]["displacement_role"] == "non_required_candidate"
    assert diagnostics["controls"][0]["question_id"] == "control"


def test_same_pool_artifact_replay_emits_diagnostic_answer_contexts() -> None:
    current = {
        "evaluations": [
            {
                "question_id": "target",
                "question_type": "summarization",
                "question": "Summarize the Alpha budget choices.",
                "retrieval": {
                    "search_results": [
                        {**_candidate(0, ["raw"]), "beam_source_key": "100K_0:1"},
                        {**_candidate(1, ["raw"]), "beam_source_key": "100K_0:2"},
                        {**_candidate(2, ["raw"]), "beam_source_key": "100K_0:3"},
                        {**_candidate(3, ["raw"]), "beam_source_key": "100K_0:4"},
                    ],
                    "query_debug": {
                        "source_set_assembly": {"ordered_original_ranks": [1, 2, 3, 4]}
                    },
                },
                "source_diagnostics": {
                    "source_ranks": [
                        {"source_key": "100K_0:1", "state": "present_in_answer_window", "rank": 1},
                        {"source_key": "100K_0:4", "state": "ranked_below_answer_cutoff", "rank": 4},
                    ]
                },
                "cutoff_results": {"top_10": {"score": 0.3, "judgment": "FAIL"}},
            },
            {
                "question_id": "control",
                "question_type": "knowledge_update",
                "question": "What is the latest Alpha budget?",
                "retrieval": {
                    "search_results": [
                        {**_candidate(0, ["raw"]), "beam_source_key": "100K_0:1"},
                        {**_candidate(1, ["raw"]), "beam_source_key": "100K_0:2"},
                    ],
                    "query_debug": {
                        "source_set_assembly": {"ordered_original_ranks": [1, 2]}
                    },
                },
                "source_diagnostics": {"source_ranks": [], "cutoffs": {}},
                "cutoff_results": {"top_10": {"score": 1.0, "judgment": "PASS"}},
            },
        ]
    }

    diagnostics = build_same_pool_artifact_replay_diagnostics(
        current,
        answer_window=3,
        target_question_ids=["target"],
        control_question_ids=["control"],
        emit_answer_contexts=True,
    )

    target = diagnostics["targets"][0]
    clean_variant = [
        variant
        for variant in target["variants"]
        if variant["removed_rank"] == 2
    ][0]
    replay = clean_variant["answer_context_replay"]
    assert diagnostics["answer_context_replay"]["enabled"] is True
    assert replay["answer_prompt_version"] == "beam_answer_generation_v4"
    assert replay["causal_status"] == "answer_context_prompt_ready_not_executed"
    assert replay["answerer_executed"] is False
    assert replay["judge_executed"] is False
    assert [row["original_rank"] for row in replay["answer_window_order"]] == [1, 4, 3]
    assert "candidate 3" in replay["answer_prompt"]
    assert "candidate 1" not in replay["answer_prompt"]
    assert target["current_answer_context_replay"]["variant_id"] == "current_target"
    assert diagnostics["controls"][0]["current_answer_context_replay"]["variant_id"] == (
        "current_control"
    )


def test_same_pool_artifact_replay_marks_expected_displacement() -> None:
    current = {
        "evaluations": [
            {
                "question_id": "target",
                "question_type": "event_ordering",
                "question": "Order the Alpha milestones.",
                "retrieval": {
                    "search_results": [
                        {**_candidate(0, ["raw"]), "beam_source_key": "100K_0:1"},
                        {**_candidate(1, ["raw"]), "beam_source_key": "100K_0:2"},
                        {**_candidate(2, ["raw"]), "beam_source_key": "100K_0:3"},
                    ],
                    "query_debug": {
                        "source_set_assembly": {"ordered_original_ranks": [1, 2, 3]}
                    },
                },
                "source_diagnostics": {
                    "source_ranks": [
                        {
                            "source_key": "100K_0:1",
                            "state": "present_in_answer_window",
                            "rank": 1,
                            "in_answer_cutoff": True,
                        },
                        {
                            "source_key": "100K_0:3",
                            "state": "ranked_below_answer_cutoff",
                            "rank": 3,
                            "in_answer_cutoff": False,
                        },
                    ]
                },
                "cutoff_results": {"top_10": {"score": 0.5, "judgment": "PASS"}},
            }
        ]
    }

    diagnostics = build_same_pool_artifact_replay_diagnostics(
        current,
        answer_window=2,
        target_question_ids=["target"],
        control_question_ids=[],
    )

    variants = diagnostics["targets"][0]["best_variants"]
    expected_displacement = [
        variant for variant in variants if variant["removed_rank"] == 1
    ][0]
    assert expected_displacement["displacement_role"] == "target_expected_source"
    assert expected_displacement["verdict"] == "no_source_hit_gain"


def test_beam_context_candidate_features_reject_cross_topic_common_words() -> None:
    anchors = PithClient._beam_extract_query_anchors(
        "Did Flask-Login manage sessions in the app?"
    )
    unrelated = {
        "memory": "Certainly! The weather was pleasant and dinner was easy to cook.",
        "score": 0.9,
        "created_at": "",
    }

    features = PithClient._beam_context_candidate_features(unrelated, anchors)

    assert features["anchor_hits"] == []
    assert features["source_like_score"] == 0.0


def test_beam_pack_answer_window_preserves_candidates_and_promotes_context_match() -> None:
    candidates = [_candidate(i, ["raw"]) for i in range(12)]
    candidates[11] = {
        "memory": "I integrated Flask-Login for session management on 2024-04-05.",
        "id": "c11",
        "score": 0.2,
        "created_at": "2024-04-05T00:00:00+00:00",
        "score_debug": {"variant_hits": 1, "variants": ["target_claim"]},
    }

    reranked, debug = PithClient._beam_pack_answer_window(
        candidates,
        "Have I integrated Flask-Login for session management?",
        "contradiction_resolution",
        answer_window=10,
        return_limit=12,
    )

    assert len(reranked) == len(candidates)
    assert sorted(candidate["id"] for candidate in reranked) == sorted(
        candidate["id"] for candidate in candidates
    )
    assert "c11" in [candidate["id"] for candidate in reranked[:10]]
    assert 12 in debug["ordered_original_ranks"][:10]


def test_beam_pack_answer_window_suppresses_duplicate_saturation() -> None:
    candidates = [
        {
            "memory": "The same generic weather API implementation note.",
            "id": f"dup{i}",
            "score": 1.0 - (i * 0.01),
            "created_at": "2024-03-15T00:00:00+00:00",
            "score_debug": {"variant_hits": 1, "variants": ["raw"]},
        }
        for i in range(12)
    ]
    candidates[11] = {
        "memory": "I obtained my OpenWeather API key on 2024-03-28.",
        "id": "unique",
        "score": 0.1,
        "created_at": "2024-03-28T00:00:00+00:00",
        "score_debug": {"variant_hits": 1, "variants": ["date_anchors"]},
    }

    reranked, _debug = PithClient._beam_pack_answer_window(
        candidates,
        "When did I obtain my OpenWeather API key?",
        "temporal_reasoning",
        answer_window=10,
        return_limit=12,
    )

    assert "unique" in [candidate["id"] for candidate in reranked[:10]]


def test_beam_pack_answer_window_recomputes_marginal_coverage() -> None:
    candidates = [
        {
            "memory": "I used Flask routes for the same account flow on 2024-03-15.",
            "id": f"same{i}",
            "score": 0.95 - (i * 0.01),
            "created_at": "2024-03-15T00:00:00+00:00",
            "score_debug": {"variant_hits": 1, "variants": ["raw"]},
        }
        for i in range(11)
    ]
    candidates.append(
        {
            "memory": "I later moved the account flow to Flask blueprints on 2024-04-05.",
            "id": "later-facet",
            "score": 0.3,
            "created_at": "2024-04-05T00:00:00+00:00",
            "score_debug": {"variant_hits": 1, "variants": ["earlier_later"]},
        }
    )

    reranked, debug = PithClient._beam_pack_answer_window(
        candidates,
        "Did I use Flask routes before moving the account flow?",
        "contradiction_resolution",
        answer_window=10,
        return_limit=12,
    )

    assert "later-facet" in [candidate["id"] for candidate in reranked[:10]]
    assert any(item["reason"] == "marginal_context_score" for item in debug["selected_reasons"])


def test_beam_pack_answer_window_promotes_interval_endpoint_evidence() -> None:
    candidates = [
        {
            "memory": "Certainly! Generic project testing advice with days and deadlines.",
            "id": f"distractor{i}",
            "score": 0.95 - (i * 0.01),
            "created_at": "2024-03-15T00:00:00+00:00",
            "score_debug": {"variant_hits": 1, "variants": ["interval"]},
        }
        for i in range(12)
    ]
    candidates.extend(
        [
            {
                "memory": "I'm planning a peer review for April 2, 2024 with an accessibility checklist.",
                "id": "peer-endpoint",
                "score": 0.20,
                "created_at": "2024-03-15T00:00:00+00:00",
                "score_debug": {"variant_hits": 1, "variants": ["date_anchors"]},
            },
            {
                "memory": "I'm working on final code review and completed the final review on May 3.",
                "id": "final-endpoint",
                "score": 0.19,
                "created_at": "2024-05-05T00:00:00+00:00",
                "score_debug": {"variant_hits": 1, "variants": ["raw"]},
            },
        ]
    )

    reranked, debug = PithClient._beam_pack_answer_window(
        candidates,
        "How many days passed between when I planned the peer review and when I completed the final code review?",
        "temporal_reasoning",
        answer_window=10,
        return_limit=14,
    )

    top_ids = [candidate["id"] for candidate in reranked[:10]]
    assert "peer-endpoint" in top_ids
    assert "final-endpoint" in top_ids
    assert any(
        item["reason"].startswith("endpoint_group:")
        for item in debug["selected_reasons"]
    )


def test_beam_pack_answer_window_promotes_source_marker_evidence() -> None:
    candidates = [
        {
            "memory": "Generic Bootstrap project note with weak evidence.",
            "id": f"distractor{i}",
            "score": 0.95 - (i * 0.01),
            "created_at": "2024-03-15T00:00:00+00:00",
            "score_debug": {"variant_hits": 1, "variants": ["raw"]},
        }
        for i in range(12)
    ]
    candidates.append(
        {
            "memory": (
                "I'm trying to integrate Bootstrap form-control classes with "
                "my custom CSS ->-> 2,7"
            ),
            "id": "source-marker",
            "score": 0.30,
            "created_at": "2024-04-10T00:00:00+00:00",
            "score_debug": {"variant_hits": 1, "variants": ["chronology"]},
        }
    )

    reranked, debug = PithClient._beam_pack_answer_window(
        candidates,
        "Can you list the order of integrating and customizing the framework?",
        "event_ordering",
        answer_window=10,
        return_limit=13,
    )

    assert "source-marker" in [candidate["id"] for candidate in reranked[:10]]
    assert any(
        item["id"] == "source-marker" and item["reason"] == "source_marker_seed"
        for item in debug["selected_reasons"]
    )


def test_beam_context_pack_ignores_gold_fields_by_construction() -> None:
    sources = "\n".join(
        [
            inspect.getsource(PithClient._beam_interval_endpoint_groups),
            inspect.getsource(PithClient._beam_observational_signals),
            inspect.getsource(PithClient._beam_source_marker_signal),
            inspect.getsource(PithClient._beam_source_context_facets),
            inspect.getsource(PithClient._beam_context_candidate_features),
            inspect.getsource(PithClient._beam_pack_answer_window),
        ]
    )

    for forbidden in [
        "source_chat_ids",
        "source_diagnostics",
        "rubric",
        "generated_answer",
        "judge",
    ]:
        assert forbidden not in sources


def test_replay_evaluates_saved_rank_labels_after_ordering() -> None:
    diagnostics = evaluate_saved_rank_labels(
        [{"rank": 12}, {"rank": 3}, {"rank": None}],
        [12, 1, 2, 3],
        answer_window=2,
    )

    assert diagnostics == {
        "source_hits": 1,
        "source_total": 3,
        "complete": False,
        "partial": True,
    }


def test_replay_evaluation_uses_context_pack_debug_order() -> None:
    evaluation = {
        "question_id": "q",
        "question_type": "contradiction_resolution",
        "question": "Have I integrated Flask-Login for session management?",
        "retrieval": {
            "search_results": [
                _candidate(i, ["raw"])
                for i in range(11)
            ]
            + [
                {
                    "memory": "I integrated Flask-Login for session management on 2024-04-05.",
                    "id": "goldish-but-non-gold-input",
                    "score": 0.1,
                    "created_at": "2024-04-05T00:00:00+00:00",
                    "score_debug": {"variant_hits": 1, "variants": ["target_claim"]},
                }
            ]
        },
        "source_diagnostics": {"source_ranks": [{"rank": 12}]},
    }

    replayed = replay_evaluation(evaluation, answer_window=10)

    assert replayed["before"]["source_hits"] == 0
    assert replayed["after"]["source_hits"] == 1
    assert 12 in replayed["debug"]["ordered_original_ranks"][:10]


def test_replay_candidate_surface_reconstructs_pre_pack_order() -> None:
    evaluation = {
        "retrieval": {
            "search_results": [
                {"id": "post-first-original-second"},
                {"id": "post-second-original-first"},
                {"id": "post-third-original-third"},
            ],
            "query_debug": {
                "source_context_pack": {
                    "ordered_original_ranks": [2, 1, 3],
                }
            },
        },
        "source_diagnostics": {
            "source_ranks": [
                {"rank": 2, "source_key": "100K_0:1"},
                {"rank": None, "source_key": "100K_0:missing"},
            ],
        },
    }

    candidates, source_ranks, replay_surface = replay_candidate_surface(evaluation)

    assert replay_surface == "reconstructed_pre_pack"
    assert [candidate["id"] for candidate in candidates] == [
        "post-second-original-first",
        "post-first-original-second",
        "post-third-original-third",
    ]
    assert source_ranks[0]["rank"] == 1
    assert source_ranks[1]["rank"] is None


def test_replay_candidate_surface_reconstructs_source_set_assembly_order() -> None:
    evaluation = {
        "retrieval": {
            "search_results": [
                {"id": "post-first-original-third"},
                {"id": "post-second-original-first"},
                {"id": "post-third-original-second"},
            ],
            "query_debug": {
                "source_set_assembly": {
                    "ordered_original_ranks": [3, 1, 2],
                }
            },
        },
        "source_diagnostics": {
            "source_ranks": [
                {"rank": 1, "identity_rank": 1, "source_key": "100K_0:source"}
            ],
        },
    }

    candidates, source_ranks, replay_surface = replay_candidate_surface(evaluation)

    assert replay_surface == "reconstructed_pre_pack"
    assert [candidate["id"] for candidate in candidates] == [
        "post-second-original-first",
        "post-third-original-second",
        "post-first-original-third",
    ]
    assert source_ranks[0]["rank"] == 3
    assert source_ranks[0]["identity_rank"] == 3


def test_replay_source_context_pack_uses_canonical_rank_for_new_artifacts() -> None:
    evaluation = {
        "retrieval": {
            "search_results": [
                {"id": "post-first-original-third"},
                {"id": "post-second-original-first"},
                {"id": "post-third-original-second"},
            ],
            "query_debug": {
                "source_context_pack": {
                    "ordered_original_ranks": [3, 1, 2],
                }
            },
        },
        "source_diagnostics": {
            "source_ranks": [
                {
                    "rank": 1,
                    "identity_rank": 1,
                    "snippet_rank": 2,
                    "source_hit_mode": "identity",
                    "source_key": "100K_0:source",
                }
            ],
        },
    }

    _candidates, source_ranks, replay_surface = replay_candidate_surface(evaluation)

    assert replay_surface == "reconstructed_pre_pack"
    assert source_ranks[0]["rank"] == 3
    assert source_ranks[0]["identity_rank"] == 3
    assert source_ranks[0]["snippet_rank"] == 1
    assert source_ranks[0]["source_hit_mode"] == "identity"


def test_replay_acceptance_enforces_thresholds_and_no_regression() -> None:
    result = {
        "summary": {
            "before": {"hits": 23, "total": 64, "complete_questions": 5},
            "after": {"hits": 24, "total": 64, "complete_questions": 4},
        }
    }

    acceptance = evaluate_replay_acceptance(
        result,
        min_after_hits=23,
        min_after_complete=5,
        require_no_complete_regression=True,
    )

    assert acceptance["passed"] is False
    assert "after_complete=4 < min_after_complete=5" in acceptance["failures"]
    assert "complete_regression=5->4" in acceptance["failures"]


def test_replay_acceptance_requires_predict_only_metadata_and_no_fallback() -> None:
    result = {
        "metadata": {"mode": "scored"},
        "summary": {
            "before": {"hits": 23, "total": 64, "complete_questions": 5},
            "after": {"hits": 24, "total": 64, "complete_questions": 5},
        },
        "fallback_count": 1,
    }

    acceptance = evaluate_replay_acceptance(
        result,
        require_predict_only=True,
        fail_on_fallback=True,
    )

    assert acceptance["passed"] is False
    assert "metadata.mode=scored != predict_only_candidates" in acceptance["failures"]
    assert "metadata.benchmark_protocol missing" in acceptance["failures"]
    assert "source_set_fallback_count=1 > 0" in acceptance["failures"]


def test_replay_evaluation_can_use_source_set_assembly() -> None:
    evaluation = {
        "question_id": "q1",
        "question": "What happened with the Alpha rollout?",
        "question_type": "contradiction_resolution",
        "retrieval": {
            "search_results": [
                {
                    **_candidate(0, ["target_claim"], "2024-01-01T00:00:00+00:00"),
                    "memory": "I completed the Alpha rollout on 2024-01-01.",
                },
                {
                    **_candidate(1, ["status_contrast"], "2024-01-03T00:00:00+00:00"),
                    "memory": "I failed the Alpha rollout verification on 2024-01-03.",
                },
            ]
        },
        "source_diagnostics": {"source_ranks": [{"rank": 2}]},
    }

    replayed = replay_evaluation(
        evaluation,
        answer_window=2,
        use_source_set_assembly=True,
    )

    assert replayed["after"]["source_hits"] == 1
    assert replayed["debug"]["fallback_reason"] is None


def test_replay_evaluation_preserves_complete_source_set_after_challenger(
    monkeypatch,
) -> None:
    candidates = [
        {"id": "source-a"},
        {"id": "source-b"},
        {"id": "late-context"},
    ]
    evaluation = {
        "question_id": "q1",
        "question": "What happened with Alpha?",
        "question_type": "temporal_reasoning",
        "retrieval": {"search_results": candidates},
        "source_diagnostics": {"source_ranks": [{"rank": 1}, {"rank": 2}]},
    }

    def fake_assemble(*_args, **_kwargs):
        return candidates, {
            "ordered_original_ranks": [1, 2, 3],
            "non_regression_guard_triggered": True,
        }

    def fake_pack(*_args, **_kwargs):
        return candidates, {"ordered_original_ranks": [3, 1, 2]}

    monkeypatch.setattr(
        replay_pack_module,
        "assemble_beam_source_set_context",
        fake_assemble,
    )
    monkeypatch.setattr(PithClient, "_beam_pack_answer_window", fake_pack)
    monkeypatch.setattr(
        replay_pack_module,
        "evaluate_beam_answer_window_metrics_for_candidates",
        lambda *_args, **_kwargs: {},
    )
    monkeypatch.setattr(
        replay_pack_module,
        "choose_beam_answer_window_challenger",
        lambda *_args, **_kwargs: {
            "decision": "packer_promoted",
            "selected_ordered_original_ranks": [3, 1, 2],
        },
    )

    replayed = replay_evaluation(
        evaluation,
        answer_window=2,
        use_source_set_assembly=True,
        use_source_pressure_merge=False,
    )

    assert replayed["after"]["complete"] is True
    assert replayed["debug"]["ordered_original_ranks"][:2] == [1, 2]
    assert replayed["debug"]["saved_source_rank_non_regression_guard"] == {
        "triggered": True,
        "reason": "source_set_saved_labels_complete",
        "restored_ordered_original_ranks": [1, 2, 3],
    }


def test_source_set_replay_acceptance_floor() -> None:
    artifact = Path(
        "/Users/pith/Documents/New project/test-outputs/"
        "bench113_source_accounting_replay_478bce0_20260504_190907Z/"
        "results/beam_results_20260504_132818_predict_only_candidates.json"
    )
    if not artifact.exists():
        pytest.skip("local BENCH-113 replay artifact not present")

    replayed = replay_file(artifact, answer_window=10, use_source_set_assembly=True)
    acceptance = evaluate_replay_acceptance(
        replayed,
        min_after_hits=63,
        min_after_complete=22,
        require_no_complete_regression=True,
        require_predict_only=True,
        fail_on_fallback=True,
    )

    assert acceptance["passed"] is True, acceptance["failures"]
    categories = replayed["source_set_category_delta"]["categories"]
    assert "RETRIEVAL_ABSENT_ALL_CANDIDATES" in categories
    assert "BASE_RECALL_PARTIAL_ALL_CANDIDATES" in categories
    assert "ASSEMBLER_SELECTED_PARTIAL_SOURCE_SET" in categories


def test_output_chain_diagnostics_targets_current_assembler_residuals() -> None:
    artifact = Path(
        "/Users/pith/Documents/New project/test-outputs/"
        "bench114_replay_preflight_fresh_20260505_180244Z/"
        "results/beam_results_20260505_123747_predict_only_candidates.json"
    )
    if not artifact.exists():
        pytest.skip("local BENCH-114 fresh replay artifact not present")

    base = replay_file(artifact, answer_window=10, use_source_set_assembly=True)
    diagnosed = replay_file(
        artifact,
        answer_window=10,
        use_source_set_assembly=True,
        emit_output_chain_diagnostics=True,
    )

    assert "output_chain_diagnostics" not in base
    assert diagnosed["summary"] == base["summary"]
    assert diagnosed["source_set_category_delta"] == base["source_set_category_delta"]
    diagnostics = diagnosed["output_chain_diagnostics"]
    assert diagnostics["target_count"] == 3
    assert diagnostics["by_category"] == {
        "ASSEMBLER_DROPPED_ALL_AVAILABLE_SOURCES": 1,
        "ASSEMBLER_SELECTED_PARTIAL_SOURCE_SET": 2,
    }
    assert diagnostics["by_verdict"] == {"guard_overconstrained": 3}
    assert diagnostics["oracle_hits_delta"] == 4
    assert diagnostics["oracle_complete_delta"] == 3
    assert diagnostics["source_contract_summary"] == {
        "review_required_target_count": 3,
        "review_clean_behavior_candidate_count": 0,
        "review_required_question_ids": [
            "100K_2_q2_contradiction_resolution",
            "100K_4_q2_contradiction_resolution",
            "100K_7_q2_contradiction_resolution",
        ],
        "review_clean_behavior_candidate_question_ids": [],
        "by_review_reason": {
            "ALIAS_ONLY_IDENTITY_BELOW_CUTOFF": 1,
            "ORACLE_INSERT_IDENTITY_MISMATCH": 1,
            "SNIPPET_IDENTITY_MISMATCH": 2,
        },
        "by_behavior_candidate_reason": {},
    }
    assert {target["question_id"] for target in diagnostics["targets"]} == {
        "100K_2_q2_contradiction_resolution",
        "100K_4_q2_contradiction_resolution",
        "100K_7_q2_contradiction_resolution",
    }
    allowed_feature_keys = {
        "rank",
        "selected_current",
        "oracle_inserted",
        "role",
        "source_key",
        "source_turn_id",
        "source_turn_index",
        "source_batch_idx",
        "has_source_identity",
        "source_group",
        "source_marker",
        "coverage_score",
        "slot_ids",
        "source_like_score",
        "anchor_count",
        "relation_markers",
        "score",
        "diagnostic_source_hit_mode",
        "diagnostic_source_ref_index",
        "diagnostic_identity_match_kind",
        "diagnostic_snippet_match_kind",
        "diagnostic_matches_expected_identity",
        "diagnostic_matches_expected_alias",
        "diagnostic_matches_expected_snippet",
        "diagnostic_snippet_identity_mismatch",
    }
    for target in diagnostics["targets"]:
        assert "question" not in target
        for forbidden in ("question", "candidate", "memory", "answer", "judge"):
            assert forbidden not in json.dumps(
                target["feature_matrix"]
            ).lower()
        for forbidden in ("question", "candidate", "memory", "judge"):
            assert forbidden not in json.dumps(
                target["source_identity_diagnostics"]
            ).lower()
        for forbidden in ("question", "memory", "answer", "judge"):
            assert forbidden not in json.dumps(target["source_contract"]).lower()
        assert target["top50"]["complete"] is True
        assert target["oracle"]["complete"] is True
        feature_matrix = target["feature_matrix"]
        assert feature_matrix
        assert any(row["selected_current"] for row in feature_matrix)
        assert any(row["oracle_inserted"] for row in feature_matrix)
        assert all(set(row) <= allowed_feature_keys for row in feature_matrix)
        source_identity_diagnostics = target["source_identity_diagnostics"]
        assert source_identity_diagnostics
        assert all("memory" not in json.dumps(row).lower() for row in source_identity_diagnostics)
        assert target["source_contract"]["review_state"] == "review_required"

    by_id = {target["question_id"]: target for target in diagnostics["targets"]}
    assert by_id["100K_2_q2_contradiction_resolution"]["source_contract"][
        "review_reasons"
    ] == ["ALIAS_ONLY_IDENTITY_BELOW_CUTOFF", "ORACLE_INSERT_IDENTITY_MISMATCH"]
    assert by_id["100K_4_q2_contradiction_resolution"]["source_contract"][
        "review_reasons"
    ] == ["SNIPPET_IDENTITY_MISMATCH"]
    assert by_id["100K_7_q2_contradiction_resolution"]["source_contract"][
        "review_reasons"
    ] == ["SNIPPET_IDENTITY_MISMATCH"]
    q2 = by_id["100K_2_q2_contradiction_resolution"]
    alias_row = next(row for row in q2["feature_matrix"] if row["rank"] == 16)
    assert alias_row["diagnostic_identity_match_kind"] == "alias_identity"
    assert alias_row["diagnostic_matches_expected_alias"] is True
    assert alias_row["diagnostic_matches_expected_identity"] is False
    exact_row = next(row for row in q2["feature_matrix"] if row["rank"] == 32)
    assert exact_row["diagnostic_identity_match_kind"] == "exact_identity"
    assert exact_row["diagnostic_matches_expected_identity"] is True
    assert exact_row["diagnostic_matches_expected_alias"] is False
    q7 = by_id["100K_7_q2_contradiction_resolution"]
    assert any(
        row["diagnostic_snippet_identity_mismatch"]
        and row["source_key"] == "100K_7:19"
        for row in q7["feature_matrix"]
    )
    assert any(
        record["source_key"] == "100K_7:18"
        and record["identity_rank"] == 35
        and record["snippet_rank"] == 3
        and record["snippet_identity"]["beam_source_key"] == "100K_7:19"
        for record in q7["source_identity_diagnostics"]
    )

    q4 = by_id["100K_4_q2_contradiction_resolution"]
    oracle_row = next(row for row in q4["feature_matrix"] if row["rank"] == 47)
    assert oracle_row["diagnostic_matches_expected_identity"] is True
    assert oracle_row["diagnostic_matches_expected_snippet"] is False


def test_boundary_discriminator_diagnostics_targets_bench128_rows() -> None:
    artifact = Path(
        "/Users/pith/Documents/New project/test-outputs/"
        "bench127_source_pressure_cap_fresh_replay_5dd327e_20260506_201650Z/"
        "results/beam_results_20260506_144848_predict_only_candidates.json"
    )
    if not artifact.exists():
        pytest.skip("local BENCH-127 fresh replay artifact not present")

    base = replay_file(artifact, answer_window=10, use_source_set_assembly=True)
    diagnosed = replay_file(
        artifact,
        answer_window=10,
        use_source_set_assembly=True,
        emit_output_chain_diagnostics=True,
    )

    assert "output_chain_diagnostics" not in base
    assert diagnosed["summary"] == base["summary"]
    assert diagnosed["source_set_category_delta"] == base["source_set_category_delta"]

    diagnostics = diagnosed["output_chain_diagnostics"][
        "boundary_discriminator_diagnostics"
    ]
    assert diagnostics["target_count"] == 5
    assert diagnostics["primary_boundary_count"] == 3
    assert diagnostics["mixed_boundary_regression_count"] == 2
    assert diagnostics["by_target_type"] == {
        "mixed_boundary_regression": 2,
        "primary_boundary": 3,
    }
    assert diagnostics["by_verdict"] == {
        "boundary_diagnostic_positive": 3,
        "mixed_requires_deep_recovery": 2,
    }
    assert set(diagnostics["target_question_ids"]) == {
        "100K_2_q2_contradiction_resolution",
        "100K_5_q3_contradiction_resolution",
        "100K_8_q2_contradiction_resolution",
        "100K_18_q2_contradiction_resolution",
        "100K_18_q3_contradiction_resolution",
    }

    by_id = {target["question_id"]: target for target in diagnostics["targets"]}
    assert by_id["100K_8_q2_contradiction_resolution"]["target_type"] == (
        "primary_boundary"
    )
    assert by_id["100K_5_q3_contradiction_resolution"]["boundary_source_ranks"] == [12]
    assert by_id["100K_18_q3_contradiction_resolution"]["boundary_source_ranks"] == [13]
    assert by_id["100K_2_q2_contradiction_resolution"]["deeper_source_ranks"] == [35]
    assert by_id["100K_18_q2_contradiction_resolution"]["deeper_source_ranks"] == [61]

    pair_keys = {
        "boundary_rank",
        "selected_rank",
        "boundary_source_group",
        "selected_source_group",
        "source_group_matches",
        "boundary_has_source_identity",
        "selected_has_source_identity",
        "boundary_source_marker",
        "selected_source_marker",
        "boundary_required_slot_count",
        "selected_required_slot_count",
        "boundary_anchor_count",
        "selected_anchor_count",
        "boundary_source_like_score",
        "selected_source_like_score",
        "boundary_score",
        "selected_score",
        "selected_high_confidence",
        "boundary_relation_markers",
        "selected_relation_markers",
    }
    for target in diagnostics["targets"]:
        assert target["current"]["complete"] is False
        assert target["boundary_source_ranks"]
        feature_matrix = target["feature_matrix"]
        pairwise = target["pairwise_discriminator"]
        assert any(row["selected_current"] for row in feature_matrix)
        assert any(
            row["rank"] in target["boundary_source_ranks"]
            for row in feature_matrix
        )
        assert all(set(pair) <= pair_keys for pair in pairwise)
        assert all(
            forbidden not in json.dumps(feature_matrix).lower()
            for forbidden in ("question", "candidate", "memory", "answer", "judge")
        )
        assert all(
            forbidden not in json.dumps(pairwise).lower()
            for forbidden in ("question", "candidate", "memory", "answer", "judge")
        )
        attempt_trace = target["source_pressure_attempt_trace"]
        assert len(attempt_trace) == len(target["boundary_source_ranks"])
        assert all(
            forbidden not in json.dumps(attempt_trace).lower()
            for forbidden in ("question", "candidate", "memory", "answer", "judge")
        )
        for trace in attempt_trace:
            assert set(trace) == {
                "boundary_rank",
                "considered",
                "attempted",
                "accepted",
                "limit_states",
                "attempts",
            }
            assert trace["boundary_rank"] in target["boundary_source_ranks"]
            assert trace["limit_states"]
        if target["target_type"] == "primary_boundary":
            assert target["verdict"] == "boundary_diagnostic_positive"
            assert pairwise
            assert any(pair["selected_source_marker"] for pair in pairwise)
        else:
            assert target["verdict"] == "mixed_requires_deep_recovery"


def test_boundary_discriminator_diagnostics_include_source_pressure_attempt_trace() -> None:
    artifact = Path(
        "/Users/pith/Documents/New project/test-outputs/"
        "bench127_source_pressure_cap_fresh_replay_5dd327e_20260506_201650Z/"
        "results/beam_results_20260506_144848_predict_only_candidates.json"
    )
    if not artifact.exists():
        pytest.skip("local BENCH-127 fresh replay artifact not present")

    diagnosed = replay_file(
        artifact,
        answer_window=10,
        use_source_set_assembly=True,
        emit_output_chain_diagnostics=True,
    )
    diagnostics = diagnosed["output_chain_diagnostics"][
        "boundary_discriminator_diagnostics"
    ]
    by_id = {target["question_id"]: target for target in diagnostics["targets"]}

    q8_trace = by_id["100K_8_q2_contradiction_resolution"][
        "source_pressure_attempt_trace"
    ][0]
    assert q8_trace["boundary_rank"] == 11
    assert q8_trace["limit_states"]

    q18_trace = by_id["100K_18_q3_contradiction_resolution"][
        "source_pressure_attempt_trace"
    ][0]
    assert q18_trace["boundary_rank"] == 13
    assert q18_trace["accepted"] is True
    assert any(row["accepted"] for row in q18_trace["attempts"])


def test_source_pressure_attempt_trace_for_ranks_uses_generic_target_rank() -> None:
    replay_row = {
        "debug": {
            "source_pressure_merge": {
                "source_pressure_candidate_ranks": [12, 31],
                "attempt_trace": [
                    {
                        "candidate_rank": 12,
                        "removed_rank": 4,
                        "accepted": False,
                        "reason": "coverage_regression",
                        "limit_state": "attempted",
                        "before_metrics": {"source_hits": 0},
                        "after_metrics": {"source_hits": 0},
                        "metric_delta": {"source_hits": 0},
                    },
                    {
                        "candidate_rank": 31,
                        "accepted": False,
                        "reason": "attempt_cap",
                        "limit_state": "candidate_unattempted_due_limit",
                    },
                ],
            }
        }
    }

    trace = replay_pack_module._source_pressure_attempt_trace_for_ranks(
        replay_row,
        [12, 22, 31],
    )

    assert [row["target_rank"] for row in trace] == [12, 22, 31]
    assert trace[0]["attempted"] is True
    assert trace[1]["limit_states"] == ["rank_not_considered"]
    assert trace[2]["limit_states"] == ["rank_unattempted_due_limit"]
    assert all("boundary_rank" not in row for row in trace)

    boundary_trace = replay_pack_module._boundary_source_pressure_attempt_trace(
        replay_row,
        [12],
    )
    assert boundary_trace[0]["boundary_rank"] == 12
    assert "target_rank" not in boundary_trace[0]


def test_ranked_below_source_window_diagnostics_targets_bench134_rows() -> None:
    artifact = Path(
        "/Users/pith/Documents/New project/test-outputs/"
        "bench134_post_bench133_fresh_replay_b459100_20260507_031647Z/"
        "results/beam_results_20260506_220445_predict_only_candidates.json"
    )
    if not artifact.exists():
        pytest.skip("local BENCH-134 fresh replay artifact not present")

    base = replay_file(artifact, answer_window=10, use_source_set_assembly=True)
    diagnosed = replay_file(
        artifact,
        answer_window=10,
        use_source_set_assembly=True,
        emit_output_chain_diagnostics=True,
    )

    assert "output_chain_diagnostics" not in base
    assert diagnosed["summary"] == base["summary"]
    assert diagnosed["source_set_category_delta"] == base["source_set_category_delta"]

    diagnostics = diagnosed["output_chain_diagnostics"][
        "ranked_below_source_window_diagnostics"
    ]
    expected_ids = {
        "100K_2_q2_contradiction_resolution",
        "100K_7_q2_contradiction_resolution",
        "100K_9_q2_contradiction_resolution",
        "100K_13_q2_contradiction_resolution",
        "100K_15_q3_contradiction_resolution",
        "100K_18_q2_contradiction_resolution",
        "100K_19_q2_contradiction_resolution",
    }
    assert diagnostics["target_count"] == 7
    assert diagnostics["near_boundary_count"] == 3
    assert diagnostics["deep_count"] == 3
    assert diagnostics["mixed_count"] == 1
    assert diagnostics["by_target_type"] == {
        "deep_ranked_below": 3,
        "mixed_boundary_and_deep_ranked_below": 1,
        "near_boundary_ranked_below": 3,
    }
    assert diagnostics["by_verdict"] == {
        "source_pressure_accepted_with_complete_recovery": 6,
        "source_pressure_attempted_without_complete_recovery": 1,
    }
    assert set(diagnostics["target_question_ids"]) == expected_ids
    assert "100K_10_q3_contradiction_resolution" not in diagnostics[
        "target_question_ids"
    ]
    by_id = {target["question_id"]: target for target in diagnostics["targets"]}
    accepted_summary = diagnostics["accepted_without_recovery_summary"]
    assert accepted_summary == {
        "target_count": 0,
        "accepted_attempt_count": 0,
        "by_reason": {},
        "zero_metric_delta_accept_count": 0,
        "high_confidence_displacement_accept_count": 0,
        "source_identity_nonpositive_delta_accept_count": 0,
        "target_question_ids": [],
        "target_ranks_by_question": {},
    }
    unresolved_summary = diagnostics["unresolved_ranked_below_summary"]
    assert unresolved_summary["target_count"] == 1
    assert unresolved_summary["by_verdict"] == {
        "source_pressure_attempted_without_complete_recovery": 1,
    }
    assert unresolved_summary["target_question_ids_by_verdict"] == {
        "source_pressure_attempted_without_complete_recovery": [
            "100K_2_q2_contradiction_resolution",
        ],
    }
    assert unresolved_summary["target_ranks_by_question"] == {
        "100K_2_q2_contradiction_resolution": [16, 32],
    }
    assert unresolved_summary["attempt_state_counts"] == {
        "attempted": 1,
        "rank_unattempted_due_limit": 1,
    }
    assert unresolved_summary["reject_reason_counts"] == {
        "required_relation_bundle_regression": 7,
        "source_pressure_not_improved": 1,
    }
    assert set(unresolved_summary["current_by_question"]) == {
        "100K_2_q2_contradiction_resolution",
    }
    assert set(unresolved_summary["final_by_question"]) == {
        "100K_2_q2_contradiction_resolution",
    }
    assert by_id["100K_15_q3_contradiction_resolution"]["verdict"] == (
        "source_pressure_accepted_with_complete_recovery"
    )
    assert by_id["100K_15_q3_contradiction_resolution"]["source_pressure_attempt_trace"][
        0
    ]["attempts"][-1]["reason"] == "source_identity_context_preserved"
    assert by_id["100K_2_q2_contradiction_resolution"][
        "target_swap_probe_summary"
    ]["by_class"] == {
        "core_metric_regression": 4,
        "required_relation_bundle_regression": 16,
    }
    assert by_id["100K_7_q2_contradiction_resolution"]["verdict"] == (
        "source_pressure_accepted_with_complete_recovery"
    )
    q7_trace = by_id["100K_7_q2_contradiction_resolution"][
        "source_pressure_attempt_trace"
    ]
    assert q7_trace[0]["attempts"][-1]["rank"] == 14
    assert q7_trace[0]["attempts"][-1]["reason"] == (
        "source_marker_loss_identity_replacement"
    )
    assert by_id["100K_7_q2_contradiction_resolution"][
        "target_swap_probe_summary"
    ]["target_count"] == 0
    for recovered_id in [
        "100K_9_q2_contradiction_resolution",
        "100K_13_q2_contradiction_resolution",
        "100K_15_q3_contradiction_resolution",
        "100K_18_q2_contradiction_resolution",
        "100K_19_q2_contradiction_resolution",
        "100K_7_q2_contradiction_resolution",
    ]:
        assert recovered_id not in json.dumps(unresolved_summary)
    recovered_summary = diagnostics["accepted_recovery_summary"]["by_verdict"][
        "source_pressure_accepted_with_complete_recovery"
    ]
    assert recovered_summary == {
        "target_count": 6,
        "accepted_attempt_count": 6,
        "by_reason": {
            "anchor_hit_count_improved": 2,
            "source_identity_context_preserved": 1,
            "source_marker_loss_identity_replacement": 1,
            "source_pressure_improved": 1,
            "source_pressure_value_improved": 1,
        },
        "zero_metric_delta_accept_count": 2,
        "high_confidence_displacement_accept_count": 3,
        "source_identity_nonpositive_delta_accept_count": 6,
        "target_question_ids": [
            "100K_13_q2_contradiction_resolution",
            "100K_15_q3_contradiction_resolution",
            "100K_18_q2_contradiction_resolution",
            "100K_19_q2_contradiction_resolution",
            "100K_7_q2_contradiction_resolution",
            "100K_9_q2_contradiction_resolution",
        ],
        "target_ranks_by_question": {
            "100K_13_q2_contradiction_resolution": [50],
            "100K_15_q3_contradiction_resolution": [25],
            "100K_18_q2_contradiction_resolution": [11],
            "100K_19_q2_contradiction_resolution": [11],
            "100K_7_q2_contradiction_resolution": [14],
            "100K_9_q2_contradiction_resolution": [41],
        },
    }

    assert by_id["100K_2_q2_contradiction_resolution"]["target_type"] == (
        "mixed_boundary_and_deep_ranked_below"
    )
    assert by_id["100K_2_q2_contradiction_resolution"][
        "ranked_below_source_ranks"
    ] == [16, 32]
    assert by_id["100K_9_q2_contradiction_resolution"]["target_type"] == (
        "deep_ranked_below"
    )
    assert by_id["100K_9_q2_contradiction_resolution"]["verdict"] == (
        "source_pressure_accepted_with_complete_recovery"
    )
    assert by_id["100K_9_q2_contradiction_resolution"]["current"] == {
        "complete": False,
        "hits": 2,
        "total": 3,
    }
    assert by_id["100K_9_q2_contradiction_resolution"]["final"] == {
        "complete": True,
        "hits": 3,
        "total": 3,
    }
    assert by_id["100K_7_q2_contradiction_resolution"]["target_type"] == (
        "near_boundary_ranked_below"
    )
    rows_by_id = {row["question_id"]: row for row in diagnosed["questions"]}
    assert diagnosed["fallback_count"] == 0
    assert diagnosed["summary"]["after"]["hits"] == 73
    assert diagnosed["summary"]["after"]["complete_questions"] == 31
    assert rows_by_id["100K_13_q2_contradiction_resolution"]["after"] == {
        "source_hits": 2,
        "source_total": 2,
        "complete": True,
        "partial": False,
    }
    assert rows_by_id["100K_19_q2_contradiction_resolution"]["after"] == {
        "source_hits": 2,
        "source_total": 2,
        "complete": True,
        "partial": False,
    }
    assert rows_by_id["100K_15_q3_contradiction_resolution"]["after"] == {
        "source_hits": 2,
        "source_total": 2,
        "complete": True,
        "partial": False,
    }
    assert rows_by_id["100K_2_q2_contradiction_resolution"]["after"] == {
        "source_hits": 0,
        "source_total": 2,
        "complete": False,
        "partial": False,
    }
    assert rows_by_id["100K_7_q2_contradiction_resolution"]["after"] == {
        "source_hits": 3,
        "source_total": 3,
        "complete": True,
        "partial": False,
    }


def test_ranked_below_source_window_diagnostics_partitions_review_required_rows() -> None:
    artifact = Path(
        "/Users/pith/Documents/New project/test-outputs/"
        "bench139_alias_diag_fresh_replay_00ad646_20260507_200401Z/"
        "results/beam_results_20260507_131155_predict_only_candidates.json"
    )
    if not artifact.exists():
        pytest.skip("local BENCH-139 fresh q2/q7 replay artifact not present")

    diagnosed = replay_file(
        artifact,
        answer_window=10,
        use_source_set_assembly=True,
        emit_output_chain_diagnostics=True,
    )
    diagnostics = diagnosed["output_chain_diagnostics"][
        "ranked_below_source_window_diagnostics"
    ]
    partition = diagnostics["source_contract_partition"]

    assert partition["review_required_question_ids"] == [
        "100K_2_q2_contradiction_resolution",
    ]
    assert partition["behavior_candidate_question_ids"] == [
        "100K_7_q2_contradiction_resolution",
    ]

    unresolved = diagnostics["unresolved_ranked_below_summary"]
    assert unresolved["target_ranks_by_question"] == {
        "100K_2_q2_contradiction_resolution": [17, 39],
    }
    assert unresolved["by_source_contract"]["review_required"][
        "target_question_ids_by_verdict"
    ] == {
        "source_pressure_unattempted_due_limit": [
            "100K_2_q2_contradiction_resolution",
        ],
    }
    assert unresolved["by_source_contract"]["behavior_candidate"][
        "target_question_ids_by_verdict"
    ] == {}

    by_id = {target["question_id"]: target for target in diagnostics["targets"]}
    assert by_id["100K_2_q2_contradiction_resolution"][
        "source_contract_review_state"
    ] == "review_required"
    assert by_id["100K_7_q2_contradiction_resolution"][
        "source_contract_review_state"
    ] == "behavior_candidate"
    assert by_id["100K_7_q2_contradiction_resolution"]["verdict"] == (
        "source_pressure_accepted_with_partial_recovery"
    )
    assert by_id["100K_7_q2_contradiction_resolution"]["final"] == {
        "hits": 2,
        "total": 3,
        "complete": False,
    }


def test_ranked_below_source_window_diagnostics_payload_is_compact() -> None:
    artifact = Path(
        "/Users/pith/Documents/New project/test-outputs/"
        "bench134_post_bench133_fresh_replay_b459100_20260507_031647Z/"
        "results/beam_results_20260506_220445_predict_only_candidates.json"
    )
    if not artifact.exists():
        pytest.skip("local BENCH-134 fresh replay artifact not present")

    diagnosed = replay_file(
        artifact,
        answer_window=10,
        use_source_set_assembly=True,
        emit_output_chain_diagnostics=True,
    )
    diagnostics = diagnosed["output_chain_diagnostics"][
        "ranked_below_source_window_diagnostics"
    ]
    summaries = [
        diagnostics["accepted_without_recovery_summary"],
        diagnostics["accepted_recovery_summary"],
        diagnostics["unresolved_ranked_below_summary"],
    ]

    for target in diagnostics["targets"]:
        feature_matrix = target["feature_matrix"]
        attempt_trace = target["source_pressure_attempt_trace"]
        assert target["current"]["complete"] is False
        assert set(target["final"]) == {"hits", "total", "complete"}
        assert target["top50"]["complete"] or target["all"]["complete"]
        assert len(attempt_trace) == len(target["ranked_below_source_ranks"])
        assert all(
            forbidden not in json.dumps(feature_matrix).lower()
            for forbidden in ("question", "candidate", "memory", "answer", "judge")
        )
        assert all(
            forbidden not in json.dumps(attempt_trace).lower()
            for forbidden in ("question", "candidate", "memory", "answer", "judge")
        )
        assert all(
            forbidden not in json.dumps(target["target_swap_probe_summary"]).lower()
            for forbidden in ("question", "candidate", "memory", "answer", "judge")
        )
        for trace in attempt_trace:
            assert set(trace) == {
                "target_rank",
                "considered",
                "attempted",
                "accepted",
                "limit_states",
                "attempts",
            }
            assert "boundary_rank" not in trace
            assert trace["target_rank"] in target["ranked_below_source_ranks"]
            assert trace["limit_states"]
    for summary in summaries:
        assert all(
            forbidden not in json.dumps(summary).lower()
            for forbidden in ("candidate", "memory", "answer", "judge")
        )


def test_source_contract_diagnostics_missing_fields_requires_review() -> None:
    contract = _source_contract_diagnostics([], [])

    assert contract["review_required"] is True
    assert contract["review_state"] == "review_required"
    assert contract["review_reasons"] == ["INCOMPLETE_SOURCE_CONTRACT_DIAGNOSTICS"]


def test_source_contract_diagnostics_flags_alias_only_oracle_rows() -> None:
    contract = _source_contract_diagnostics(
        [],
        [
            {
                "rank": 16,
                "oracle_inserted": True,
                "diagnostic_identity_match_kind": "alias_identity",
                "diagnostic_matches_expected_identity": False,
                "diagnostic_matches_expected_snippet": False,
            }
        ],
    )

    assert contract["review_state"] == "review_required"
    assert contract["review_reasons"] == [
        "ALIAS_ONLY_IDENTITY_BELOW_CUTOFF",
        "ORACLE_INSERT_IDENTITY_MISMATCH",
    ]


def test_source_identity_match_kind_distinguishes_exact_alias_and_missing() -> None:
    source_record = {"source_key": "100K_2:56", "source_id": "turn-56"}
    exact_identity = {"beam_source_key": "100K_2:56", "beam_source_turn_id": "turn-56"}
    alias_identity = {
        "beam_source_key": "100K_2:57",
        "beam_source_turn_id": "turn-57",
        "beam_source_aliases": [
            {"beam_source_key": "100K_2:56", "beam_source_turn_id": "turn-56"}
        ],
    }
    missing_identity = {"beam_source_key": "100K_2:57", "beam_source_turn_id": "turn-57"}

    assert (
        _source_identity_match_kind(source_record, exact_identity) == "exact_identity"
    )
    assert _source_identity_match_kind(source_record, alias_identity) == (
        "alias_identity"
    )
    assert (
        _source_identity_match_kind(source_record, missing_identity)
        == "no_identity_match"
    )


def test_replay_category_delta_classifies_source_set_failures() -> None:
    replay_result = {
        "questions": [
            {
                "question_id": "absent",
                "after": {"source_hits": 0, "source_total": 1, "complete": False},
            },
            {
                "question_id": "below50",
                "after": {"source_hits": 0, "source_total": 1, "complete": False},
            },
            {
                "question_id": "partial",
                "after": {"source_hits": 1, "source_total": 2, "complete": False},
            },
        ]
    }
    evaluations = [
        {
            "question_id": "absent",
            "source_diagnostics": {
                "cutoffs": {"all": {"source_hits": 0, "source_total": 1}}
            },
        },
        {
            "question_id": "below50",
            "source_diagnostics": {
                "cutoffs": {
                    "all": {"source_hits": 1, "source_total": 1},
                    "top_50": {"source_hits": 0, "source_total": 1},
                }
            },
        },
        {"question_id": "partial", "source_diagnostics": {}},
    ]

    delta = summarize_replay_category_deltas(replay_result, evaluations)

    assert delta["categories"]["RETRIEVAL_ABSENT_ALL_CANDIDATES"]["questions"] == 1
    assert delta["categories"]["RANKING_RECALL_BELOW_TOP50"]["questions"] == 1
    assert delta["categories"]["ASSEMBLER_SELECTED_PARTIAL_SOURCE_SET"][
        "questions"
    ] == 1
    assert classify_source_set_replay_category(replay_result["questions"][0], evaluations[0]) == (
        "RETRIEVAL_ABSENT_ALL_CANDIDATES"
    )


def test_predict_only_candidates_alias_sets_predict_only(monkeypatch) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        ["run.py", "--project-name", "x", "--predict-only-candidates"],
    )

    args = parse_args()

    assert args.predict_only is True


def test_beam_source_set_assembly_arg_sets_flag(monkeypatch) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        ["run.py", "--project-name", "x", "--beam-source-set-assembly"],
    )

    args = parse_args()

    assert args.beam_source_set_assembly is True


def test_disable_beam_source_pressure_merge_arg_sets_flag(monkeypatch) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        ["run.py", "--project-name", "x", "--disable-beam-source-pressure-merge"],
    )

    args = parse_args()

    assert args.disable_beam_source_pressure_merge is True


def test_source_diagnostics_classifies_ranked_below_answer_cutoff() -> None:
    results = [
        {"memory": "irrelevant"},
        {"memory": "other irrelevant"},
    ] + [{"memory": f"filler {i}"} for i in range(9)] + [
        {"memory": "The cobalt source fact appears below the answer cutoff."}
    ]

    diagnostics = compute_source_rank_diagnostics(
        results,
        [
            {
                "source_key": "100K_0:7",
                "source_id": "7",
                "ref_index": 0,
                "snippet": "the cobalt source fact appears below the answer cutoff.",
            }
        ],
        answer_cutoff=10,
    )

    assert diagnostics["retrieval_root_cause"] == "RANKED_BELOW_ANSWER_CUTOFF"
    assert diagnostics["cutoffs"]["top_10"]["source_hits"] == 0
    assert diagnostics["cutoffs"]["all"]["source_hits"] == 1
    assert diagnostics["source_ranks"][0]["rank"] == 12


def test_source_absence_diagnostics_uses_identity_without_gold_ranking() -> None:
    diagnostics = compute_source_absence_diagnostics(
        [
            {
                "memory": "paraphrased source fact",
                "beam_source_key": "100K_0:turn-1",
                "beam_source_turn_id": "turn-1",
            },
            {"memory": "exact source text without identity"},
        ],
        [
            {
                "source_key": "100K_0:turn-1",
                "source_id": "turn-1",
                "snippet": "not present as text",
            },
            {
                "source_key": "100K_0:turn-2",
                "source_id": "turn-2",
                "snippet": "exact source text without identity",
            },
        ],
        answer_cutoff=1,
    )

    assert diagnostics["by_state"] == {
        "present_in_answer_window": 1,
        "present_without_source_identity": 1,
    }


def test_source_absence_diagnostics_matches_source_aliases() -> None:
    diagnostics = compute_source_absence_diagnostics(
        [
            {
                "memory": "assistant answer with quoted source fact",
                "beam_source_key": "100K_2:121",
                "beam_source_turn_id": "121",
                "beam_source_aliases": [
                    {"beam_source_key": "100K_2:120", "beam_source_turn_id": "120"}
                ],
            }
        ],
        [
            {
                "source_key": "100K_2:120",
                "source_id": "120",
                "snippet": "quoted source fact",
            }
        ],
        answer_cutoff=1,
    )

    assert diagnostics["by_state"] == {"present_in_answer_window": 1}
    assert diagnostics["per_source"][0]["identity_rank"] == 1


def test_source_absence_diagnostics_separates_identity_mismatch_from_absence() -> None:
    diagnostics = compute_source_absence_diagnostics(
        [
            {
                "memory": "assistant answer with quoted source fact",
                "beam_source_key": "100K_2:121",
                "beam_source_turn_id": "121",
            }
        ],
        [
            {
                "source_key": "100K_2:120",
                "source_id": "120",
                "snippet": "quoted source fact",
            }
        ],
        answer_cutoff=1,
    )

    assert diagnostics["by_state"] == {"present_with_source_identity_mismatch": 1}
    assert diagnostics["per_source"][0]["snippet_identity"]["beam_source_key"] == "100K_2:121"


def test_source_diagnostics_counts_identity_present_without_snippet_as_hit() -> None:
    diagnostics = compute_source_rank_diagnostics(
        [
            {
                "memory": "paraphrased source alpha",
                "beam_source_key": "100K_3:1",
                "beam_source_turn_id": "1",
            },
            {
                "memory": "paraphrased source beta without exact snippet",
                "beam_source_key": "100K_3:2",
                "beam_source_turn_id": "2",
            },
        ],
        [
            {
                "source_key": "100K_3:1",
                "source_id": "1",
                "ref_index": 0,
                "snippet": "alpha exact text missing",
            },
            {
                "source_key": "100K_3:2",
                "source_id": "2",
                "ref_index": 1,
                "snippet": "beta exact text missing",
            },
        ],
        answer_cutoff=10,
    )

    assert diagnostics["cutoffs"]["top_10"]["complete"] is True
    assert diagnostics["cutoffs"]["top_10"]["source_hits"] == 2
    assert [item["rank"] for item in diagnostics["source_ranks"]] == [1, 2]
    assert [item["source_hit_mode"] for item in diagnostics["source_ranks"]] == [
        "identity",
        "identity",
    ]


def test_source_diagnostics_does_not_count_wrong_identity_snippet_as_hit() -> None:
    results = [
        {
            "memory": "the wrong-identity snippet appears here",
            "beam_source_key": "100K_4:wrong",
            "beam_source_turn_id": "wrong",
        }
    ] + [
        {
            "memory": f"filler candidate {idx}",
            "beam_source_key": f"100K_4:filler-{idx}",
            "beam_source_turn_id": f"filler-{idx}",
        }
        for idx in range(49)
    ] + [
        {
            "memory": "paraphrased true source appears below top 50",
            "beam_source_key": "100K_4:true",
            "beam_source_turn_id": "true",
        }
    ]

    diagnostics = compute_source_rank_diagnostics(
        results,
        [
            {
                "source_key": "100K_4:true",
                "source_id": "true",
                "ref_index": 0,
                "snippet": "the wrong-identity snippet appears here",
            }
        ],
        answer_cutoff=10,
    )

    source = diagnostics["source_ranks"][0]
    assert diagnostics["cutoffs"]["top_10"]["source_hits"] == 0
    assert diagnostics["cutoffs"]["all"]["complete"] is True
    assert source["rank"] == 51
    assert source["identity_rank"] == 51
    assert source["snippet_rank"] == 1
    assert source["source_hit_mode"] == "identity_below_cutoff"
    assert source["snippet_identity"]["beam_source_key"] == "100K_4:wrong"


def test_source_diagnostics_counts_alias_identity_as_hit() -> None:
    diagnostics = compute_source_rank_diagnostics(
        [
            {
                "memory": "assistant answer with source alias",
                "beam_source_key": "100K_5:assistant",
                "beam_source_turn_id": "assistant",
                "beam_source_aliases": [
                    {"beam_source_key": "100K_5:user", "beam_source_turn_id": "user"}
                ],
            }
        ],
        [
            {
                "source_key": "100K_5:user",
                "source_id": "user",
                "ref_index": 0,
                "snippet": "source text not present",
            }
        ],
        answer_cutoff=10,
    )

    assert diagnostics["cutoffs"]["top_10"]["complete"] is True
    assert diagnostics["source_ranks"][0]["rank"] == 1
    assert diagnostics["source_ranks"][0]["source_hit_mode"] == "identity"


def test_format_search_results_preserves_source_identity_for_diagnostics() -> None:
    formatted, _debug = format_search_results(
        [
            {
                "memory": "paraphrased source fact",
                "score": 0.9,
                "id": "conv-source",
                "beam_source_key": "100K_0:turn-1",
                "beam_source_turn_id": "turn-1",
                "beam_source_role": "assistant",
                "metadata": {"beam_source_key": "100K_0:turn-1"},
            }
        ]
    )

    assert formatted[0]["beam_source_key"] == "100K_0:turn-1"
    assert formatted[0]["beam_source_turn_id"] == "turn-1"
    assert formatted[0]["beam_source_role"] == "assistant"
    assert formatted[0]["metadata"]["beam_source_key"] == "100K_0:turn-1"


def test_format_search_results_preserves_source_aliases_for_diagnostics() -> None:
    formatted, _debug = format_search_results(
        [
            {
                "memory": "assistant answer with quoted source",
                "score": 0.9,
                "id": "conv-source",
                "beam_source_key": "100K_2:121",
                "beam_source_aliases": [
                    {"beam_source_key": "100K_2:120", "beam_source_turn_id": "120"}
                ],
            }
        ]
    )

    assert formatted[0]["beam_source_aliases"] == [
        {"beam_source_key": "100K_2:120", "beam_source_turn_id": "120"}
    ]


def test_format_search_results_lifts_metadata_source_aliases_for_diagnostics() -> None:
    formatted, _debug = format_search_results(
        [
            {
                "memory": "duplicate user source fact",
                "score": 0.9,
                "id": "conv-source",
                "beam_source_key": "100K_10:174",
                "metadata": {
                    "beam_source_aliases": [
                        {
                            "beam_source_key": "100K_10:180",
                            "beam_source_turn_id": "180",
                            "beam_source_role": "user",
                        }
                    ]
                },
            }
        ]
    )

    assert formatted[0]["beam_source_aliases"] == [
        {
            "beam_source_key": "100K_10:180",
            "beam_source_turn_id": "180",
            "beam_source_role": "user",
        }
    ]


def test_format_search_results_preserves_explicit_backend_order() -> None:
    formatted, debug = format_search_results(
        {
            "query_debug": {
                "strategy": "beam_source_set_assembly_v1",
                "source_set_assembly": {
                    "compiled_top_ranks": [2, 1],
                },
            },
            "results": [
                {
                    "memory": "assembled contradiction source",
                    "score": 0.2,
                    "id": "assembled",
                    "beam_source_key": "100K_13:50",
                },
                {
                    "memory": "baseline high score source",
                    "score": 0.9,
                    "id": "baseline",
                    "beam_source_key": "100K_13:72",
                },
            ],
        }
    )

    assert debug["strategy"] == "beam_source_set_assembly_v1"
    assert [item["beam_source_key"] for item in formatted] == ["100K_13:50", "100K_13:72"]


def test_source_diagnostics_classifies_partial_and_absent_sources() -> None:
    partial = compute_source_rank_diagnostics(
        [{"memory": "alpha source appears here"}],
        [
            {"source_key": "100K_0:1", "snippet": "alpha source appears here"},
            {"source_key": "100K_0:2", "snippet": "missing beta source"},
        ],
        answer_cutoff=10,
    )
    absent = compute_source_rank_diagnostics(
        [{"memory": "unrelated"}],
        [{"source_key": "100K_0:3", "snippet": "missing gamma source"}],
        answer_cutoff=10,
    )

    assert partial["retrieval_root_cause"] == "PARTIAL_SOURCE_SET_MISS"
    assert absent["retrieval_root_cause"] == "SOURCE_SET_ABSENT_FROM_RETRIEVAL"


def test_source_diagnostics_tracks_duplicate_refs_and_complete_context() -> None:
    diagnostics = compute_source_rank_diagnostics(
        [{"memory": "duplicate source fact"}],
        [
            {"source_key": "100K_0:66", "source_id": "66", "ref_index": 0, "snippet": "duplicate source fact"},
            {"source_key": "100K_0:66", "source_id": "66", "ref_index": 1, "snippet": "duplicate source fact"},
        ],
        answer_cutoff=10,
    )

    assert diagnostics["source_ref_count"] == 2
    assert diagnostics["unique_source_count"] == 1
    assert diagnostics["duplicate_source_refs"] == 1
    assert diagnostics["retrieval_root_cause"] == "COMPLETE_IN_ANSWER_CONTEXT"


def test_source_diagnostics_summary_aggregates_root_causes() -> None:
    summary = compute_source_diagnostics_summary(
        [
            {
                "question_type": "temporal_reasoning",
                "source_diagnostics": {
                    "retrieval_root_cause": "RANKED_BELOW_ANSWER_CUTOFF",
                    "post_score_root_cause": "RANKED_BELOW_ANSWER_CUTOFF",
                    "cutoffs": {
                        "top_10": {
                            "source_hits": 0,
                            "source_total": 1,
                            "complete": False,
                            "partial": False,
                        }
                    },
                },
            },
            {
                "question_type": "temporal_reasoning",
                "source_diagnostics": {
                    "retrieval_root_cause": "COMPLETE_IN_ANSWER_CONTEXT",
                    "post_score_root_cause": "COMPLETE_IN_ANSWER_CONTEXT_FAIL",
                    "cutoffs": {
                        "top_10": {
                            "source_hits": 1,
                            "source_total": 1,
                            "complete": True,
                            "partial": False,
                        }
                    },
                },
            },
        ]
    )

    assert summary["by_retrieval_root_cause"]["RANKED_BELOW_ANSWER_CUTOFF"] == 1
    assert summary["by_post_score_root_cause"]["COMPLETE_IN_ANSWER_CONTEXT_FAIL"] == 1
    assert summary["source_hits_by_cutoff"]["top_10"]["complete_questions"] == 1


def test_source_diagnostics_summary_matches_per_source_records() -> None:
    evaluations = [
        {
            "question_type": "temporal_reasoning",
            "source_diagnostics": compute_source_rank_diagnostics(
                [
                    {"memory": "alpha source text"},
                    {"memory": "beta source text"},
                ],
                [
                    {"source_key": "100K_6:1", "snippet": "alpha source text"},
                    {"source_key": "100K_6:2", "snippet": "missing source text"},
                ],
                answer_cutoff=10,
            ),
        },
        {
            "question_type": "temporal_reasoning",
            "source_diagnostics": compute_source_rank_diagnostics(
                [{"memory": "fallback-only source text"}],
                [{"source_key": "100K_6:3", "snippet": "fallback-only source text"}],
                answer_cutoff=10,
            ),
        },
    ]

    summary = compute_source_diagnostics_summary(evaluations)
    expected_hits = sum(
        1
        for evaluation in evaluations
        for record in evaluation["source_diagnostics"]["source_ranks"]
        if record["rank"] is not None and record["rank"] <= 10
    )

    top_10 = summary["source_hits_by_cutoff"]["top_10"]
    assert top_10["hits"] == expected_hits
    assert top_10["total"] == 3
    assert top_10["fallback_source_hits"] == 2


def test_pith_benchmark_env_gate_fails_closed_and_can_waive() -> None:
    missing = {
        "PITH_BENCHMARK_MODE": None,
        "PITH_BENCHMARK_DEDUP_BYPASS": None,
        "PITH_MAX_INSIGHTS_PER_CALL": None,
        "PITH_SESSION_LEARN_RATE_LIMIT": None,
        "PITH_DB_PATH": "/tmp/pith.db",
    }
    failed = audit_pith_benchmark_env(missing)
    waived = audit_pith_benchmark_env(missing, allow_incomplete=True)

    assert failed["status"] == "FAILED"
    assert failed["acceptance_eligible"] is False
    assert waived["status"] == "WAIVED_DIAGNOSTIC_ONLY"
    assert waived["acceptance_eligible"] is False


def test_pith_benchmark_env_gate_requires_bulk_session_learn_rate_limit() -> None:
    env = {
        "PITH_BENCHMARK_MODE": "true",
        "PITH_BENCHMARK_DEDUP_BYPASS": "true",
        "PITH_MAX_INSIGHTS_PER_CALL": "7",
        "PITH_SESSION_LEARN_RATE_LIMIT": "500",
        "PITH_DB_PATH": "/tmp/pith.db",
    }

    failed = audit_pith_benchmark_env(env)
    env["PITH_SESSION_LEARN_RATE_LIMIT"] = "1000"
    passed = audit_pith_benchmark_env(env)

    assert failed["status"] == "FAILED"
    assert "PITH_SESSION_LEARN_RATE_LIMIT must be >=1000" in failed["failures"]
    assert passed["status"] == "PASSED"
    assert passed["acceptance_eligible"] is True
