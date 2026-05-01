from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from benchmarks.beam.full_run_telemetry import (
    TELEMETRY_SCHEMA_VERSION,
    build_question_telemetry,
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
                    "in_answer_cutoff": False,
                }
            ],
            "cutoffs": {
                "top_10": {
                    "source_hits": 0,
                    "source_total": 1,
                    "complete": False,
                    "partial": False,
                }
            },
            "retrieval_root_cause": retrieval_root,
            "post_score_root_cause": post_root,
        },
        "cutoff_results": {
            "top_10": {
                "judgment": "PASS" if score >= 0.5 else "FAIL",
                "score": score,
                "generated_answer": "Expected fact",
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
