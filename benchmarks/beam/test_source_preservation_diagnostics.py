from __future__ import annotations

import inspect

from benchmarks.beam import source_preservation_diagnostics as diagnostics


def _evaluation(
    *,
    root: str,
    question_id: str = "100K_0_q7_information_extraction",
    question_type: str = "information_extraction",
    top_10_hits: int = 0,
    all_hits: int = 0,
    states: dict[str, int] | None = None,
    query_debug: dict | None = None,
    conversation_idx: int | None = 0,
    question_type_idx: int | None = 7,
) -> dict:
    return {
        "question_id": question_id,
        "chat_size": "100K",
        "conversation_idx": conversation_idx,
        "question_type_idx": question_type_idx,
        "question_type": question_type,
        "retrieval": {"query_debug": query_debug or {}},
        "source_diagnostics": {
            "retrieval_root_cause": root,
            "cutoffs": {
                "top_10": {"source_hits": top_10_hits, "source_total": 2},
                "all": {"source_hits": all_hits, "source_total": 2},
            },
            "source_absence_diagnostics": {"by_state": states or {}},
        },
    }


def test_source_preservation_report_aggregates_regression_rows() -> None:
    prior = {
        "evaluations": [
            _evaluation(
                root=diagnostics.COMPLETE_ROOT,
                top_10_hits=2,
                all_hits=2,
            )
        ]
    }
    current = {
        "evaluations": [
            _evaluation(
                root=diagnostics.ABSENT_ROOT,
                all_hits=0,
                states={"absent_from_retrieval": 2},
                query_debug={
                    "candidate_scope_filter": {
                        "total_dropped_foreign_count": 18,
                        "total_missing_identity_count": 7,
                    }
                },
            )
        ]
    }

    report = diagnostics.build_source_preservation_report(prior, current)

    assert report["summary"]["shared_rows"] == 1
    assert report["summary"]["regression_counts"] == {
        "newly_absent": 1,
        "complete_regressed": 1,
        "all_candidate_hit_loss": 1,
    }
    row = report["rows"][0]
    assert row["all_source_hit_delta"] == -2
    assert row["mechanism_hints"] == [
        "active_scope_filter_pressure",
        "assembly_unavailable_or_skipped",
        "true_recall_absent_candidate",
    ]


def test_row_key_uses_question_id_when_coordinates_are_incomplete() -> None:
    first = _evaluation(root=diagnostics.ABSENT_ROOT, conversation_idx=None)
    second = _evaluation(
        root=diagnostics.ABSENT_ROOT,
        question_id="100K_0_q8_knowledge_update",
        conversation_idx=None,
    )

    assert diagnostics.row_key(first) != diagnostics.row_key(second)


def test_extract_source_counts_uses_current_beam_schema_names() -> None:
    evaluation = _evaluation(
        root=diagnostics.COMPLETE_ROOT,
        top_10_hits=1,
        all_hits=2,
    )

    assert diagnostics.extract_source_counts(evaluation) == {
        "top_10_source_hits": 1,
        "all_source_hits": 2,
        "top_10_source_total": 2,
        "all_source_total": 2,
    }


def test_source_pressure_present_but_not_merged_is_not_repair_hint() -> None:
    # ADVERSARIAL-FP: attempted source pressure is not sufficient for the label.
    evaluation = _evaluation(
        root="PARTIAL_SOURCE_SET_MISS",
        query_debug={
            "source_set_assembly": {
                "source_pressure_merge": {"decision": "source_pressure_preserved"}
            },
            "candidate_recall_repair": {"triggered": False},
        },
    )

    assert "source_pressure_without_repair" not in (
        diagnostics.classify_current_mechanisms(evaluation)
    )


def test_zero_drop_scope_filter_is_not_scope_pressure() -> None:
    # ADVERSARIAL-FP: enabled scope filtering with no drops is not pressure.
    evaluation = _evaluation(
        root="PARTIAL_SOURCE_SET_MISS",
        query_debug={
            "candidate_scope_filter": {
                "enabled": True,
                "total_dropped_foreign_count": 0,
                "total_missing_identity_count": 0,
            }
        },
    )

    assert "active_scope_filter_pressure" not in (
        diagnostics.classify_current_mechanisms(evaluation)
    )


def test_identity_mismatch_is_separate_from_true_recall_absence() -> None:
    # ADVERSARIAL-FP: accounting ambiguity must not be reported as true recall.
    evaluation = _evaluation(
        root=diagnostics.ABSENT_ROOT,
        states={"present_with_source_identity_mismatch": 1},
    )

    hints = diagnostics.classify_current_mechanisms(evaluation)

    assert "identity_accounting_gap_possible" in hints
    assert "true_recall_absent_candidate" not in hints


def test_complete_row_without_assembly_debug_has_no_failure_hint() -> None:
    # ADVERSARIAL-FP: missing assembly debug is not a failure on complete rows.
    evaluation = _evaluation(root=diagnostics.COMPLETE_ROOT)

    assert diagnostics.classify_current_mechanisms(evaluation) == []


def test_repair_triggered_row_is_not_repair_suppressed() -> None:
    # ADVERSARIAL-FP: repair-triggered rows are not suppressed-repair rows.
    evaluation = _evaluation(
        root="PARTIAL_SOURCE_SET_MISS",
        query_debug={
            "source_set_assembly": {
                "compiler_passthru_reason": (
                    "COMPILER_PASSTHRU_BASELINE_COVERS_REQUIRED_SLOTS"
                ),
                "source_pressure_merge": {"decision": "source_pressure_merged"},
            },
            "candidate_recall_repair": {"triggered": True},
        },
    )

    hints = diagnostics.classify_current_mechanisms(evaluation)

    assert "source_pressure_without_repair" not in hints
    assert "passthrough_suppressed_repair" not in hints


def test_diagnostic_helper_does_not_reference_gold_fields() -> None:
    source = inspect.getsource(diagnostics)

    assert "ground_truth_answer" not in source
    assert "source_chat_ids" not in source
