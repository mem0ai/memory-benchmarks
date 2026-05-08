from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from benchmarks.beam.full_run_telemetry import (
    TELEMETRY_SCHEMA_VERSION,
    build_question_telemetry,
    build_telemetry_summary,
    product_primitive_for_question_type,
    validate_full_run_question_inventory,
    validate_full_run_telemetry_preflight,
    write_telemetry_artifacts,
)


def _evaluation(
    *,
    question_type: str = "temporal_reasoning",
    retrieval_root: str = "RANKED_BELOW_ANSWER_CUTOFF",
    post_root: str | None = None,
    score: float = 0.0,
) -> dict:
    return {
        "question_id": f"100K_0_q0_{question_type}",
        "chat_size": "100K",
        "conversation_idx": 0,
        "conversation_id": "conv-0",
        "question_type": question_type,
        "question_type_idx": 0,
        "difficulty": "medium",
        "question": "What happened?",
        "rubric": ["Expected fact"],
        "source_chat_ids": ["100K_0:1"],
        "user_id": "beam_100K_0_test",
        "retrieval": {
            "search_query": "What happened?",
            "search_latency_ms": 12.3,
            "total_results": 1,
            "search_results": [
                {
                    "id": "c1",
                    "memory": "Expected fact",
                    "score": 0.9,
                    "beam_source_key": "100K_0:1",
                    "beam_source_turn_id": "1",
                }
            ],
        },
        "source_diagnostics": {
            "answer_cutoff": "top_10",
            "source_ref_count": 1,
            "unique_source_count": 1,
            "duplicate_source_refs": 0,
            "source_ranks": [
                {
                    "source_key": "100K_0:1",
                    "source_id": "1",
                    "rank": 11,
                    "identity_rank": 11,
                    "snippet_rank": None,
                    "source_hit_mode": "identity_below_cutoff",
                    "in_answer_cutoff": False,
                }
            ],
            "cutoffs": {
                "top_10": {
                    "source_hits": 0,
                    "source_total": 1,
                    "complete": False,
                    "partial": False,
                    "fallback_source_hits": 0,
                }
            },
            "retrieval_root_cause": retrieval_root,
            "post_score_root_cause": post_root,
        },
        "cutoff_results": {
            "top_10": {
                "judgment": "PASS" if score >= 0.5 else "FAIL",
                "score": score,
                "generated_answer": "Expected fact" if score >= 0.5 else "Wrong fact",
                "memories_evaluated": 10,
                "nugget_scores": [{"nugget": "Expected fact", "score": score, "reason": "ok"}],
                "answer_latency_ms": 100.0,
                "judge_latency_ms": 50.0,
            }
        },
    }


def test_question_telemetry_labels_ranking_miss_without_mutation() -> None:
    evaluation = _evaluation()
    before = copy.deepcopy(evaluation)

    row = build_question_telemetry(evaluation, telemetry_level="full", result_ref="result.json")

    assert evaluation == before
    assert row["schema_version"] == TELEMETRY_SCHEMA_VERSION
    assert row["failure_analysis"]["candidate_failure_label"] == "ranking_miss"
    assert row["failure_analysis"]["product_primitives"] == ["temporal_reasoning"]
    assert row["cost_latency"]["answer_latency_ms"] == 100.0
    assert row["cost_latency"]["judge_latency_ms"] == 50.0


def test_full_run_telemetry_includes_source_hit_mode_and_snippet_rank() -> None:
    evaluation = _evaluation()
    source_rank = evaluation["source_diagnostics"]["source_ranks"][0]
    source_rank["snippet_rank"] = 8
    source_rank["source_hit_mode"] = "snippet_diagnostic_only"
    evaluation["source_diagnostics"]["cutoffs"]["top_10"]["fallback_source_hits"] = 1

    row = build_question_telemetry(evaluation, telemetry_level="full")

    trace_rank = row["retrieval"]["source_ranks"][0]
    assert trace_rank["source_hit_mode"] == "snippet_diagnostic_only"
    assert trace_rank["identity_rank"] == 11
    assert trace_rank["snippet_rank"] == 8
    assert row["assembly"]["fallback_source_hits"] == 1


def test_question_telemetry_labels_retrieval_absent() -> None:
    row = build_question_telemetry(
        _evaluation(retrieval_root="SOURCE_SET_ABSENT_FROM_RETRIEVAL"),
        telemetry_level="full",
    )

    assert row["failure_analysis"]["candidate_failure_label"] == "retrieval_absent"
    assert row["failure_analysis"]["confidence"] >= 0.7


def test_question_telemetry_labels_answer_synthesis_miss() -> None:
    row = build_question_telemetry(
        _evaluation(
            retrieval_root="COMPLETE_IN_ANSWER_CONTEXT",
            post_root="COMPLETE_IN_ANSWER_CONTEXT_FAIL",
            score=0.0,
        ),
        telemetry_level="full",
    )

    assert row["failure_analysis"]["candidate_failure_label"] == "answer_synthesis_miss"


def test_question_telemetry_preserves_answer_and_judge_replay_traces() -> None:
    evaluation = _evaluation(score=1.0)
    cutoff = evaluation["cutoff_results"]["top_10"]
    cutoff["answer_trace"] = {
        "prompt_version": "beam_answer_generation_v1",
        "answer_prompt": "prompt",
        "raw_answer_output": "ANSWER: Expected fact",
        "postprocessed_answer": "Expected fact",
        "parse_status": "answer_marker_stripped",
        "token_usage": {"available": False, "reason": "client_does_not_expose_usage"},
    }
    cutoff["nugget_scores"][0]["judge_trace"] = {
        "prompt_version": "beam_nugget_judge_v1",
        "judge_prompt": "judge prompt",
        "raw_judge_output": {"score": 1.0, "reason": "ok"},
        "parsed_judge_output": {"score": 1.0, "reason": "ok"},
        "parse_status": "parsed_structured_dict",
    }

    row = build_question_telemetry(evaluation, telemetry_level="full")

    assert row["answer"]["replay_trace"]["raw_answer_output"] == "ANSWER: Expected fact"
    assert row["answer"]["replay_trace"]["parse_status"] == "answer_marker_stripped"
    assert row["judge"]["replay_traces"][0]["judge_prompt"] == "judge prompt"


def test_contract_quarantines_empty_answer_and_judge_reason() -> None:
    evaluation = _evaluation(
        retrieval_root="COMPLETE_IN_ANSWER_CONTEXT",
        post_root="COMPLETE_IN_ANSWER_CONTEXT_FAIL",
        score=0.0,
    )
    cutoff = evaluation["cutoff_results"]["top_10"]
    cutoff["generated_answer"] = ""
    cutoff["nugget_scores"] = [{"nugget": "Expected fact", "score": 0.0, "reason": ""}]

    row = build_question_telemetry(evaluation, telemetry_level="full")

    assert row["benchmark_contract"]["quarantine_required"] is True
    assert row["benchmark_contract"]["review_required"] is True
    assert row["benchmark_contract"]["review_state"] == "hard_quarantine"
    assert "EMPTY_GENERATED_ANSWER" in row["benchmark_contract"]["quarantine_reasons"]
    assert "EMPTY_JUDGE_REASON" in row["benchmark_contract"]["quarantine_reasons"]
    assert row["failure_analysis"]["candidate_failure_label"] == "benchmark_contract_or_judge_anomaly"
    assert row["failure_analysis"]["prior_candidate_failure_label"] == "answer_synthesis_miss"


def test_predict_only_row_is_context_not_empty_answer_quarantine() -> None:
    evaluation = _evaluation(retrieval_root="SOURCE_SET_ABSENT_FROM_RETRIEVAL")
    del evaluation["cutoff_results"]

    row = build_question_telemetry(evaluation, telemetry_level="full", result_ref="result.json")

    assert row["answer"]["answer_attempted"] is False
    assert row["answer"]["generated_answer_ref"] is None
    assert row["benchmark_contract"]["quarantine_required"] is False
    assert row["benchmark_contract"]["review_required"] is True
    assert "NO_ANSWER_ATTEMPTED_PREDICT_ONLY" in row["benchmark_contract"]["context_reasons"]
    assert "EMPTY_GENERATED_ANSWER" not in row["benchmark_contract"]["quarantine_reasons"]
    assert row["failure_analysis"]["candidate_failure_label"] == "retrieval_absent"


@pytest.mark.parametrize(
    ("retrieval_root", "expected_label"),
    [
        ("SOURCE_SET_ABSENT_FROM_RETRIEVAL", "retrieval_absent"),
        ("RANKED_BELOW_ANSWER_CUTOFF", "ranking_miss"),
        ("PARTIAL_SOURCE_SET_MISS", "assembly_window_miss"),
        ("COMPLETE_IN_ANSWER_CONTEXT", "complete_context_unscored"),
    ],
)
def test_predict_only_row_reproducers_preserve_source_accounting_labels(
    retrieval_root: str,
    expected_label: str,
) -> None:
    evaluation = _evaluation(retrieval_root=retrieval_root)
    del evaluation["cutoff_results"]

    row = build_question_telemetry(evaluation, telemetry_level="full")

    assert row["failure_analysis"]["candidate_failure_label"] == expected_label
    assert row["failure_analysis"]["raw_root_cause"] == retrieval_root
    assert row["benchmark_contract"]["quarantine_reasons"] == []
    assert row["benchmark_contract"]["context_reasons"] == ["NO_ANSWER_ATTEMPTED_PREDICT_ONLY"]


def test_predict_only_identity_mismatch_reproducer_keeps_context_state() -> None:
    evaluation = _evaluation(retrieval_root="PARTIAL_SOURCE_SET_MISS")
    del evaluation["cutoff_results"]
    evaluation["source_diagnostics"]["source_absence_diagnostics"] = {
        "by_state": {
            "present_with_source_identity_mismatch": 1,
            "present_in_answer_window": 1,
        }
    }

    row = build_question_telemetry(evaluation, telemetry_level="full")

    assert row["failure_analysis"]["candidate_failure_label"] == "assembly_window_miss"
    assert row["retrieval"]["source_absence_state"]["present_with_source_identity_mismatch"] == 1


def test_empty_answer_still_quarantines_when_answer_was_attempted() -> None:
    # ADVERSARIAL-FP: missing cutoff_results means no answer attempt; a scored
    # cutoff with a blank answer must still be quarantined as blank output.
    evaluation = _evaluation(
        retrieval_root="COMPLETE_IN_ANSWER_CONTEXT",
        post_root="COMPLETE_IN_ANSWER_CONTEXT_FAIL",
        score=0.0,
    )
    cutoff = evaluation["cutoff_results"]["top_10"]
    cutoff["generated_answer"] = ""
    cutoff["nugget_scores"] = [{"nugget": "Expected fact", "score": 0.0, "reason": "wrong"}]

    row = build_question_telemetry(evaluation, telemetry_level="full")

    assert row["answer"]["answer_attempted"] is True
    assert row["benchmark_contract"]["quarantine_required"] is True
    assert "EMPTY_GENERATED_ANSWER" in row["benchmark_contract"]["quarantine_reasons"]
    assert "NO_ANSWER_ATTEMPTED_PREDICT_ONLY" not in row["benchmark_contract"]["context_reasons"]


def test_contract_quarantines_exact_literal_match_scored_zero() -> None:
    evaluation = _evaluation(question_type="information_extraction", score=0.0)
    evaluation["rubric"] = ["LLM response should state: $12.99 per month"]
    cutoff = evaluation["cutoff_results"]["top_10"]
    cutoff["generated_answer"] = "$12.99 per month for Canva Pro."
    cutoff["nugget_scores"] = [
        {"nugget": "LLM response should state: $12.99 per month", "score": 0.0, "reason": ""}
    ]

    row = build_question_telemetry(evaluation, telemetry_level="full")

    assert "EXACT_LITERAL_MATCH_SCORED_ZERO" in row["benchmark_contract"]["quarantine_reasons"]
    assert row["failure_analysis"]["candidate_failure_label"] == "benchmark_contract_or_judge_anomaly"


def test_contract_quarantines_rubric_arithmetic_contradiction() -> None:
    evaluation = _evaluation(question_type="temporal_reasoning", score=0.5)
    evaluation["rubric"] = [
        "LLM response should state: 46 days",
        "LLM response should state: from April 20 till July 5",
    ]
    cutoff = evaluation["cutoff_results"]["top_10"]
    cutoff["generated_answer"] = "76 days, from April 20 till July 5."
    cutoff["nugget_scores"] = [
        {"nugget": evaluation["rubric"][0], "score": 0.0, "reason": "wrong"},
        {"nugget": evaluation["rubric"][1], "score": 1.0, "reason": "ok"},
    ]

    row = build_question_telemetry(evaluation, telemetry_level="full")

    assert "RUBRIC_ARITHMETIC_CONTRADICTION" in row["benchmark_contract"]["quarantine_reasons"]
    evidence = row["benchmark_contract"]["evidence"]
    assert any(item.get("computed_days") == 76 for item in evidence)


def test_duplicate_source_ref_is_context_without_hard_quarantine() -> None:
    evaluation = _evaluation(score=0.0)
    evaluation["source_diagnostics"]["duplicate_source_refs"] = 1

    row = build_question_telemetry(evaluation, telemetry_level="full")

    assert "DUPLICATE_SOURCE_REF_AMBIGUITY" in row["benchmark_contract"]["context_reasons"]
    assert "DUPLICATE_SOURCE_REF_AMBIGUITY" in row["benchmark_contract"]["all_reasons"]
    assert row["benchmark_contract"]["quarantine_required"] is False
    assert row["benchmark_contract"]["review_required"] is True
    assert row["failure_analysis"]["candidate_failure_label"] == "benchmark_ambiguity"


def test_unsupported_expected_answer_is_review_only_by_default() -> None:
    evaluation = _evaluation(question_type="knowledge_update", score=0.0)
    evaluation["rubric"] = ["LLM response should state: May 22"]
    evaluation["retrieval"]["search_results"][0]["memory"] = "The appointment is scheduled for May 20."
    cutoff = evaluation["cutoff_results"]["top_10"]
    cutoff["generated_answer"] = "May 20"
    cutoff["nugget_scores"] = [
        {"nugget": "LLM response should state: May 22", "score": 0.0, "reason": "wrong date"}
    ]

    row = build_question_telemetry(evaluation, telemetry_level="full")

    assert "UNSUPPORTED_EXPECTED_ANSWER" in row["benchmark_contract"]["review_reasons"]
    assert "UNSUPPORTED_EXPECTED_ANSWER" in row["benchmark_contract"]["all_reasons"]
    assert row["benchmark_contract"]["quarantine_reasons"] == []
    assert row["benchmark_contract"]["quarantine_required"] is False
    assert row["benchmark_contract"]["review_required"] is True
    assert row["benchmark_contract"]["review_state"] == "review_required"
    assert row["failure_analysis"]["candidate_failure_label"] == "ranking_miss"


def test_telemetry_summary_reports_reason_channels_and_score_views() -> None:
    hard_eval = _evaluation(
        retrieval_root="COMPLETE_IN_ANSWER_CONTEXT",
        post_root="COMPLETE_IN_ANSWER_CONTEXT_FAIL",
        score=0.0,
    )
    hard_eval["cutoff_results"]["top_10"]["generated_answer"] = ""
    hard_eval["cutoff_results"]["top_10"]["nugget_scores"] = [
        {"nugget": "Expected fact", "score": 0.0, "reason": ""}
    ]

    review_eval = _evaluation(
        question_type="knowledge_update",
        retrieval_root="COMPLETE_IN_ANSWER_CONTEXT",
        score=1.0,
    )
    review_eval["rubric"] = ["LLM response should state: May 22"]
    review_eval["retrieval"]["search_results"][0]["memory"] = "The appointment is scheduled for May 20."

    clean_eval = _evaluation(
        question_type="information_extraction",
        retrieval_root="COMPLETE_IN_ANSWER_CONTEXT",
        score=1.0,
    )

    rows = [
        build_question_telemetry(hard_eval, telemetry_level="full"),
        build_question_telemetry(review_eval, telemetry_level="full"),
        build_question_telemetry(clean_eval, telemetry_level="full"),
    ]
    summary = build_telemetry_summary(rows)

    assert summary["hard_quarantine_rows"] == 1
    assert summary["review_required_rows"] == 2
    assert summary["by_quarantine_reason"]["EMPTY_GENERATED_ANSWER"] == 1
    assert summary["by_review_reason"]["UNSUPPORTED_EXPECTED_ANSWER"] == 1
    assert summary["by_all_reason"]["UNSUPPORTED_EXPECTED_ANSWER"] == 1
    assert summary["score_views"]["raw"]["total"] == 3
    assert summary["score_views"]["raw"]["correct"] == 2
    assert summary["score_views"]["hard_quarantine_excluded"]["total"] == 2
    assert summary["score_views"]["hard_quarantine_excluded"]["correct"] == 2
    assert summary["score_views"]["review_clean"]["total"] == 1
    assert summary["score_views"]["review_clean"]["correct"] == 1


def test_telemetry_summary_reports_source_completion_buckets() -> None:
    mixed_rows = []
    for idx in range(6):
        evaluation = _evaluation(
            question_type="contradiction_resolution",
            retrieval_root="PARTIAL_SOURCE_SET_MISS",
        )
        evaluation["question_id"] = f"100K_0_q{idx}_contradiction_resolution"
        evaluation["source_diagnostics"]["source_absence_diagnostics"] = {
            "by_state": {
                "present_in_answer_window": 1,
                "present_with_source_identity_mismatch": 1,
            }
        }
        evaluation["source_diagnostics"]["cutoffs"]["top_10"]["source_hits"] = 1
        evaluation["source_diagnostics"]["cutoffs"]["top_10"]["source_total"] = 2
        mixed_rows.append(build_question_telemetry(evaluation, telemetry_level="full"))

    retrieval_absent_eval = _evaluation(retrieval_root="SOURCE_SET_ABSENT_FROM_RETRIEVAL")
    retrieval_absent_eval["source_diagnostics"]["source_absence_diagnostics"] = {
        "by_state": {"absent_from_retrieval": 1}
    }
    del retrieval_absent_eval["cutoff_results"]

    ranked_zero_eval = _evaluation(retrieval_root="RANKED_BELOW_ANSWER_CUTOFF")
    ranked_zero_eval["question_id"] = "100K_0_q7_temporal_reasoning"
    ranked_zero_eval["source_diagnostics"]["source_absence_diagnostics"] = {
        "by_state": {"ranked_below_answer_cutoff": 1}
    }

    ranked_one_eval = _evaluation(retrieval_root="RANKED_BELOW_ANSWER_CUTOFF")
    ranked_one_eval["question_id"] = "100K_0_q8_temporal_reasoning"
    ranked_one_eval["source_diagnostics"]["source_absence_diagnostics"] = {
        "by_state": {"ranked_below_answer_cutoff": 1}
    }
    ranked_one_eval["source_diagnostics"]["cutoffs"]["top_10"]["source_hits"] = 1
    ranked_one_eval["source_diagnostics"]["cutoffs"]["top_10"]["source_total"] = 2

    contaminated_eval = _evaluation(
        question_type="knowledge_update",
        retrieval_root="SOURCE_SET_ABSENT_FROM_RETRIEVAL",
    )
    contaminated_eval["rubric"] = ["LLM response should state: May 22"]
    contaminated_eval["retrieval"]["search_results"][0]["memory"] = "The appointment is scheduled for May 20."

    complete_unscored_eval = _evaluation(retrieval_root="COMPLETE_IN_ANSWER_CONTEXT")
    complete_unscored_eval["question_id"] = "100K_0_q10_temporal_reasoning"
    del complete_unscored_eval["cutoff_results"]

    rows = [
        *mixed_rows,
        build_question_telemetry(retrieval_absent_eval, telemetry_level="full"),
        build_question_telemetry(ranked_zero_eval, telemetry_level="full"),
        build_question_telemetry(ranked_one_eval, telemetry_level="full"),
        build_question_telemetry(contaminated_eval, telemetry_level="full"),
        build_question_telemetry(complete_unscored_eval, telemetry_level="full"),
    ]

    buckets = build_telemetry_summary(rows)["source_completion_buckets"]["buckets"]

    mixed = buckets["clean_mixed_assembly_miss"]
    assert mixed["rows"] == 6
    assert mixed["question_types"] == {"contradiction_resolution": 6}
    assert mixed["source_states"] == {
        "present_in_answer_window": 6,
        "present_with_source_identity_mismatch": 6,
    }
    assert mixed["top_10_source_hits"] == 6
    assert mixed["top_10_source_total"] == 12
    assert len(mixed["examples"]) == 5

    assert buckets["clean_retrieval_absent"]["rows"] == 1
    assert buckets["clean_retrieval_absent"]["source_states"] == {"absent_from_retrieval": 1}
    assert buckets["clean_ranked_below"]["rows"] == 2
    assert buckets["clean_ranked_below"]["top_10_source_hits"] == 1
    assert buckets["clean_ranked_below"]["top_10_source_total"] == 3
    assert buckets["contract_contaminated"]["rows"] == 1
    assert buckets["contract_contaminated"]["examples"][0]["review_reasons"] == [
        "UNSUPPORTED_EXPECTED_ANSWER"
    ]
    assert buckets["complete_context_unscored"]["rows"] == 1


def test_product_primitive_mapping_all_known_types() -> None:
    expected = {
        "information_extraction": "fact_preservation",
        "contradiction_resolution": "contradiction_handling",
        "temporal_reasoning": "temporal_reasoning",
        "event_ordering": "temporal_sequencing",
        "preference_following": "preference_persistence",
        "instruction_following": "instruction_persistence",
        "multi_session_reasoning": "multi_session_synthesis",
        "knowledge_update": "fact_update_and_supersession",
        "summarization": "long_context_summarization",
        "abstention": "abstention_and_uncertainty",
    }

    for question_type, primitive in expected.items():
        assert product_primitive_for_question_type(question_type) == primitive
    assert product_primitive_for_question_type("unknown_type") == "unknown"


def test_write_telemetry_artifacts_full_writes_sidecars(tmp_path: Path) -> None:
    result_path = tmp_path / "beam_results.json"
    telemetry = write_telemetry_artifacts(
        evaluations=[_evaluation()],
        metadata={"benchmark": "beam", "total_questions": 1, "mode": "scored"},
        output_dir=tmp_path,
        timestamp="20260501_000000",
        telemetry_level="full",
        unified_result_path=result_path,
        repo_root=None,
        dataset_path=None,
    )

    paths = telemetry["paths"]
    assert Path(paths["telemetry_jsonl"]).exists()
    assert Path(paths["telemetry_summary"]).exists()
    assert Path(paths["telemetry_manifest"]).exists()
    assert telemetry["summary"]["total_rows"] == 1
    manifest = json.loads(Path(paths["telemetry_manifest"]).read_text())
    assert manifest["schema_version"] == TELEMETRY_SCHEMA_VERSION
    assert manifest["artifact_hashes"]["telemetry_jsonl"]
    assert "telemetry_manifest" not in manifest["artifact_hashes"]
    assert not list(tmp_path.glob("*.tmp"))


def test_validate_full_run_telemetry_preflight_rejects_summary_when_required() -> None:
    with pytest.raises(ValueError):
        validate_full_run_telemetry_preflight(
            telemetry_level="summary",
            require_full_run_telemetry=True,
        )


def test_validate_full_run_question_inventory_rejects_partial_run() -> None:
    with pytest.raises(ValueError):
        validate_full_run_question_inventory(
            total_questions=21,
            chat_sizes=["100K"],
            conversations="0-2",
            require_full_run_telemetry=True,
        )


def test_telemetry_off_returns_disabled_summary(tmp_path: Path) -> None:
    telemetry = write_telemetry_artifacts(
        evaluations=[_evaluation()],
        metadata={"benchmark": "beam"},
        output_dir=tmp_path,
        timestamp="20260501_000000",
        telemetry_level="off",
        unified_result_path=tmp_path / "result.json",
    )

    assert telemetry["summary"]["status"] == "disabled"
    assert telemetry["paths"] == {}
