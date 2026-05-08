"""Artifact-only telemetry for scored BEAM runs."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import subprocess
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

TELEMETRY_SCHEMA_VERSION = "beam-full-run-telemetry-v1"
TELEMETRY_LEVELS = ("off", "summary", "full")
LAUNCH_REQUIRED_TELEMETRY_LEVEL = "full"
FULL_RUN_100K_QUESTION_COUNT = 400
COMPACT_CANDIDATE_LIMIT = 20
SOURCE_COMPLETION_BUCKET_SCHEMA_VERSION = "beam-source-completion-buckets-v1"
SOURCE_COMPLETION_BUCKET_EXAMPLE_LIMIT = 5
_SOURCE_COMPLETION_BUCKET_KEYS = (
    "clean_mixed_assembly_miss",
    "clean_retrieval_absent",
    "clean_ranked_below",
    "contract_contaminated",
    "complete_context_unscored",
)

_PRODUCT_PRIMITIVES = {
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


def validate_full_run_telemetry_preflight(
    *,
    telemetry_level: str,
    require_full_run_telemetry: bool,
) -> None:
    if telemetry_level not in TELEMETRY_LEVELS:
        raise ValueError(f"invalid telemetry level: {telemetry_level}")
    if require_full_run_telemetry and telemetry_level != LAUNCH_REQUIRED_TELEMETRY_LEVEL:
        raise ValueError("--require-full-run-telemetry requires --telemetry-level full")


def validate_full_run_question_inventory(
    *,
    total_questions: int,
    chat_sizes: list[str],
    conversations: str,
    require_full_run_telemetry: bool,
) -> None:
    if not require_full_run_telemetry:
        return
    if chat_sizes != ["100K"]:
        raise ValueError("--require-full-run-telemetry requires --chat-sizes 100K")
    if total_questions != FULL_RUN_100K_QUESTION_COUNT:
        raise ValueError(
            "--require-full-run-telemetry requires "
            f"{FULL_RUN_100K_QUESTION_COUNT} questions, got {total_questions}"
        )
    indices = _parse_conversation_indices(conversations)
    if indices != list(range(20)):
        raise ValueError("--require-full-run-telemetry requires conversations 0-19")


def build_question_telemetry(
    evaluation: dict[str, Any],
    *,
    telemetry_level: str,
    result_ref: str | None = None,
) -> dict[str, Any]:
    source = copy.deepcopy(evaluation)
    retrieval = source.get("retrieval") if isinstance(source.get("retrieval"), dict) else {}
    diagnostics = (
        source.get("source_diagnostics")
        if isinstance(source.get("source_diagnostics"), dict)
        else {}
    )
    cutoff_label = str(diagnostics.get("answer_cutoff") or _first_cutoff_label(source))
    cutoff_result = _cutoff_result(source, cutoff_label)
    answer_attempted = _answer_attempted(source, cutoff_result)
    benchmark_contract = build_benchmark_contract(
        source,
        cutoff_result=cutoff_result,
        answer_attempted=answer_attempted,
    )
    failure = classify_candidate_failure(
        source,
        cutoff_result=cutoff_result,
        benchmark_contract=benchmark_contract,
    )
    product_primitive = product_primitive_for_question_type(str(source.get("question_type", "unknown")))
    missing_fields = _missing_fields(source, retrieval, diagnostics, cutoff_result)
    rca_grade = not missing_fields or missing_fields == ["cutoff_results"]

    return {
        "schema_version": TELEMETRY_SCHEMA_VERSION,
        "question_id": source.get("question_id"),
        "identity": {
            "chat_size": source.get("chat_size"),
            "conversation_idx": source.get("conversation_idx"),
            "conversation_id": source.get("conversation_id"),
            "question_type": source.get("question_type", "unknown"),
            "difficulty": source.get("difficulty", "unknown"),
            "user_id": source.get("user_id"),
        },
        "retrieval": _retrieval_trace(retrieval, diagnostics),
        "assembly": _assembly_trace(diagnostics, retrieval),
        "answer": _answer_trace(
            cutoff_label,
            cutoff_result,
            result_ref,
            answer_attempted=answer_attempted,
        ),
        "judge": _judge_trace(cutoff_result),
        "benchmark_contract": benchmark_contract,
        "failure_analysis": {
            **failure,
            "product_primitives": [product_primitive],
        },
        "cost_latency": {
            "search_latency_ms": retrieval.get("search_latency_ms"),
            "answer_latency_ms": cutoff_result.get("answer_latency_ms"),
            "judge_latency_ms": cutoff_result.get("judge_latency_ms"),
            "event_ordering_latency_ms": cutoff_result.get("event_ordering_latency_ms"),
            "token_usage": "unavailable",
        },
        "completeness": {
            "rca_grade": rca_grade,
            "missing_fields": missing_fields,
            "telemetry_level": telemetry_level,
            "row_errors": [],
        },
    }


def classify_candidate_failure(
    evaluation: dict[str, Any],
    *,
    cutoff_result: dict[str, Any] | None = None,
    benchmark_contract: dict[str, Any] | None = None,
) -> dict[str, Any]:
    contract = benchmark_contract or build_benchmark_contract(
        evaluation,
        cutoff_result=cutoff_result or {},
    )
    if contract.get("quarantine_required"):
        prior = _classify_candidate_failure_core(evaluation, cutoff_result=cutoff_result)
        failure = _failure(
            "benchmark_contract_or_judge_anomaly",
            _quarantine_confidence(contract),
            "benchmark_contract.quarantine_reasons",
            str(prior.get("raw_root_cause") or prior.get("candidate_failure_label") or "unknown"),
        )
        failure["prior_candidate_failure_label"] = prior.get("candidate_failure_label")
        failure["quarantine_reasons"] = contract.get("quarantine_reasons", [])
        return failure
    return _classify_candidate_failure_core(evaluation, cutoff_result=cutoff_result)


def _classify_candidate_failure_core(
    evaluation: dict[str, Any],
    *,
    cutoff_result: dict[str, Any] | None = None,
) -> dict[str, Any]:
    diagnostics = evaluation.get("source_diagnostics")
    if not isinstance(diagnostics, dict) or not diagnostics:
        return _failure("ingestion_or_source_identity_unavailable", 0.72, "source_diagnostics")

    if int(diagnostics.get("duplicate_source_refs", 0) or 0) > 0:
        return _failure("benchmark_ambiguity", 0.62, "source_diagnostics.duplicate_source_refs")

    cutoff_result = cutoff_result or {}
    if cutoff_result.get("error") or not evaluation.get("rubric"):
        return _failure("judge_or_rubric_mismatch", 0.7, "cutoff_results.error")

    post_root = diagnostics.get("post_score_root_cause")
    retrieval_root = diagnostics.get("retrieval_root_cause")
    raw_root = str(post_root or retrieval_root or "unknown")
    if raw_root == "SOURCE_SET_ABSENT_FROM_RETRIEVAL":
        return _failure("retrieval_absent", 0.78, "source_diagnostics.retrieval_root_cause", raw_root)
    if raw_root == "RANKED_BELOW_ANSWER_CUTOFF":
        return _failure("ranking_miss", 0.76, "source_diagnostics.retrieval_root_cause", raw_root)
    if raw_root == "PARTIAL_SOURCE_SET_MISS":
        return _failure("assembly_window_miss", 0.7, "source_diagnostics.retrieval_root_cause", raw_root)
    if raw_root == "COMPLETE_IN_ANSWER_CONTEXT_FAIL":
        return _failure("answer_synthesis_miss", 0.8, "source_diagnostics.post_score_root_cause", raw_root)
    if raw_root == "COMPLETE_IN_ANSWER_CONTEXT_PASS":
        return _failure("none_detected", 0.75, "source_diagnostics.post_score_root_cause", raw_root)
    if raw_root == "COMPLETE_IN_ANSWER_CONTEXT" and not cutoff_result:
        return _failure("complete_context_unscored", 0.66, "missing cutoff_results", raw_root)
    if raw_root == "COMPLETE_IN_ANSWER_CONTEXT" and cutoff_result:
        score = float(cutoff_result.get("score", 0.0) or 0.0)
        label = "none_detected" if score >= 0.5 else "answer_synthesis_miss"
        return _failure(label, 0.74, "cutoff_results.score", raw_root)
    return _failure("unknown", 0.35, "source_diagnostics.retrieval_root_cause", raw_root)


def build_benchmark_contract(
    evaluation: dict[str, Any],
    *,
    cutoff_result: dict[str, Any] | None = None,
    answer_attempted: bool | None = None,
) -> dict[str, Any]:
    cutoff_result = cutoff_result or {}
    if answer_attempted is None:
        answer_attempted = _answer_attempted(evaluation, cutoff_result)
    quarantine_reasons: list[str] = []
    review_reasons: list[str] = []
    context_reasons: list[str] = []
    all_reasons: list[str] = []
    evidence: list[dict[str, Any]] = []

    generated_answer = str(cutoff_result.get("generated_answer", "") or "")
    if not answer_attempted:
        _add_contract_reason(
            context_reasons,
            evidence,
            "NO_ANSWER_ATTEMPTED_PREDICT_ONLY",
            (
                "No cutoff_results were present; this is a candidate-only artifact, "
                "not blank answer output."
            ),
            {"context_only": True},
            severity="context",
            all_reasons=all_reasons,
        )
    elif not generated_answer.strip() and not cutoff_result.get("error"):
        _add_contract_reason(
            quarantine_reasons,
            evidence,
            "EMPTY_GENERATED_ANSWER",
            "Generated answer is blank without an explicit cutoff execution error.",
            severity="hard",
            all_reasons=all_reasons,
        )

    nugget_scores = cutoff_result.get("nugget_scores")
    if not isinstance(nugget_scores, list):
        nugget_scores = []
    for idx, item in enumerate(nugget_scores):
        if not isinstance(item, dict):
            continue
        nugget = str(item.get("nugget", "") or "")
        score = float(item.get("score", 0.0) or 0.0)
        reason = str(item.get("reason", "") or "")
        if not reason.strip():
            _add_contract_reason(
                quarantine_reasons,
                evidence,
                "EMPTY_JUDGE_REASON",
                f"Nugget {idx} has blank judge reason with score {score}.",
                {"nugget_index": idx, "nugget": nugget[:240]},
                severity="hard",
                all_reasons=all_reasons,
            )
        literal = _extract_required_literal(nugget)
        if score == 0.0 and literal and _normalized_contains(generated_answer, literal):
            _add_contract_reason(
                quarantine_reasons,
                evidence,
                "EXACT_LITERAL_MATCH_SCORED_ZERO",
                f"Required literal {literal!r} appears in generated answer but nugget score is 0.0.",
                {"nugget_index": idx, "literal": literal},
                severity="hard",
                all_reasons=all_reasons,
            )

    arithmetic = _rubric_arithmetic_contradictions(evaluation.get("rubric") or [])
    for item in arithmetic:
        _add_contract_reason(
            quarantine_reasons,
            evidence,
            "RUBRIC_ARITHMETIC_CONTRADICTION",
            item["detail"],
            item,
            severity="hard",
            all_reasons=all_reasons,
        )

    unsupported = _unsupported_expected_answers(evaluation)
    for item in unsupported:
        _add_contract_reason(
            review_reasons,
            evidence,
            "UNSUPPORTED_EXPECTED_ANSWER",
            item["detail"],
            item,
            severity="review",
            all_reasons=all_reasons,
        )

    duplicate_count = 0
    diagnostics = evaluation.get("source_diagnostics")
    if isinstance(diagnostics, dict):
        duplicate_count = int(diagnostics.get("duplicate_source_refs", 0) or 0)
    if duplicate_count > 0:
        _add_contract_reason(
            context_reasons,
            evidence,
            "DUPLICATE_SOURCE_REF_AMBIGUITY",
            f"Source diagnostics reports {duplicate_count} duplicate source ref(s).",
            {"quarantine_context_only": True},
            severity="context",
            all_reasons=all_reasons,
        )

    quarantine_required = bool(quarantine_reasons)
    review_required = bool(all_reasons)
    review_state = (
        "hard_quarantine"
        if quarantine_required
        else ("review_required" if review_required else "not_required")
    )
    return {
        "quarantine_required": quarantine_required,
        "quarantine_reasons": quarantine_reasons,
        "all_reasons": all_reasons,
        "review_required": review_required,
        "review_reasons": review_reasons,
        "context_reasons": context_reasons,
        "evidence": evidence,
        "review_state": review_state,
    }


def product_primitive_for_question_type(question_type: str) -> str:
    return _PRODUCT_PRIMITIVES.get(question_type, "unknown")


def build_telemetry_summary(rows: list[dict[str, Any]], *, telemetry_level: str = "full") -> dict[str, Any]:
    labels: Counter[str] = Counter()
    primitives: Counter[str] = Counter()
    missing: Counter[str] = Counter()
    quarantine_reasons: Counter[str] = Counter()
    review_reasons: Counter[str] = Counter()
    context_reasons: Counter[str] = Counter()
    all_reasons: Counter[str] = Counter()
    rca_grade_rows = 0
    hard_quarantine_rows = 0
    review_required_rows = 0
    for row in rows:
        failure = row.get("failure_analysis") if isinstance(row.get("failure_analysis"), dict) else {}
        labels[str(failure.get("candidate_failure_label", "unknown"))] += 1
        for primitive in failure.get("product_primitives", []) or ["unknown"]:
            primitives[str(primitive)] += 1
        contract = row.get("benchmark_contract") if isinstance(row.get("benchmark_contract"), dict) else {}
        if contract.get("quarantine_required"):
            hard_quarantine_rows += 1
        if contract.get("review_required"):
            review_required_rows += 1
        for reason in contract.get("quarantine_reasons", []) or []:
            quarantine_reasons[str(reason)] += 1
        for reason in contract.get("review_reasons", []) or []:
            review_reasons[str(reason)] += 1
        for reason in contract.get("context_reasons", []) or []:
            context_reasons[str(reason)] += 1
        for reason in contract.get("all_reasons", []) or []:
            all_reasons[str(reason)] += 1
        completeness = row.get("completeness") if isinstance(row.get("completeness"), dict) else {}
        if completeness.get("rca_grade"):
            rca_grade_rows += 1
        for field in completeness.get("missing_fields", []) or []:
            missing[str(field)] += 1
    status = "disabled" if telemetry_level == "off" else ("ok" if rca_grade_rows == len(rows) else "partial")
    return {
        "schema_version": TELEMETRY_SCHEMA_VERSION,
        "status": status,
        "telemetry_level": telemetry_level,
        "total_rows": len(rows),
        "rca_grade_rows": rca_grade_rows,
        "hard_quarantine_rows": hard_quarantine_rows,
        "review_required_rows": review_required_rows,
        "by_candidate_failure_label": dict(sorted(labels.items())),
        "by_product_primitive": dict(sorted(primitives.items())),
        "by_quarantine_reason": dict(sorted(quarantine_reasons.items())),
        "by_review_reason": dict(sorted(review_reasons.items())),
        "by_context_reason": dict(sorted(context_reasons.items())),
        "by_all_reason": dict(sorted(all_reasons.items())),
        "score_views": _score_views(rows),
        "source_completion_buckets": build_source_completion_buckets(rows),
        "missing_field_counts": dict(sorted(missing.items())),
    }


def build_source_completion_buckets(rows: list[dict[str, Any]]) -> dict[str, Any]:
    buckets = {key: _empty_source_completion_bucket() for key in _SOURCE_COMPLETION_BUCKET_KEYS}
    for row in rows:
        bucket_name = _source_completion_bucket_name(row)
        if not bucket_name:
            continue
        bucket = buckets[bucket_name]
        bucket["rows"] += 1

        identity = row.get("identity") if isinstance(row.get("identity"), dict) else {}
        question_type = str(identity.get("question_type") or "unknown")
        bucket["question_types"][question_type] += 1

        for state, count in _source_absence_states(row).items():
            bucket["source_states"][state] += count

        assembly = row.get("assembly") if isinstance(row.get("assembly"), dict) else {}
        bucket["top_10_source_hits"] += _safe_int(assembly.get("source_hits"))
        bucket["top_10_source_total"] += _safe_int(assembly.get("source_total"))

        if len(bucket["examples"]) < SOURCE_COMPLETION_BUCKET_EXAMPLE_LIMIT:
            bucket["examples"].append(_source_completion_example(row))

    return {
        "schema_version": SOURCE_COMPLETION_BUCKET_SCHEMA_VERSION,
        "example_limit": SOURCE_COMPLETION_BUCKET_EXAMPLE_LIMIT,
        "buckets": {
            key: {
                **bucket,
                "question_types": dict(sorted(bucket["question_types"].items())),
                "source_states": dict(sorted(bucket["source_states"].items())),
            }
            for key, bucket in buckets.items()
        },
    }


def _empty_source_completion_bucket() -> dict[str, Any]:
    return {
        "rows": 0,
        "question_types": Counter(),
        "source_states": Counter(),
        "top_10_source_hits": 0,
        "top_10_source_total": 0,
        "examples": [],
    }


def _source_completion_bucket_name(row: dict[str, Any]) -> str | None:
    contract = row.get("benchmark_contract") if isinstance(row.get("benchmark_contract"), dict) else {}
    if _row_contract_contaminated(contract):
        return "contract_contaminated"

    failure = row.get("failure_analysis") if isinstance(row.get("failure_analysis"), dict) else {}
    label = str(failure.get("candidate_failure_label") or "unknown")
    if label == "assembly_window_miss":
        return "clean_mixed_assembly_miss"
    if label == "retrieval_absent":
        return "clean_retrieval_absent"
    if label == "ranking_miss":
        return "clean_ranked_below"
    if label == "complete_context_unscored":
        return "complete_context_unscored"
    return None


def _row_contract_contaminated(contract: dict[str, Any]) -> bool:
    return bool(contract.get("quarantine_reasons") or contract.get("review_reasons"))


def _source_absence_states(row: dict[str, Any]) -> Counter[str]:
    retrieval = row.get("retrieval") if isinstance(row.get("retrieval"), dict) else {}
    states = retrieval.get("source_absence_state")
    counter: Counter[str] = Counter()
    if isinstance(states, dict):
        for key, value in states.items():
            counter[str(key)] += _safe_int(value)
    if counter:
        return counter

    ranks = retrieval.get("source_ranks") if isinstance(retrieval.get("source_ranks"), list) else []
    for item in ranks:
        if isinstance(item, dict):
            mode = str(item.get("source_hit_mode") or "unknown")
            counter[mode] += 1
    return counter


def _source_completion_example(row: dict[str, Any]) -> dict[str, Any]:
    identity = row.get("identity") if isinstance(row.get("identity"), dict) else {}
    failure = row.get("failure_analysis") if isinstance(row.get("failure_analysis"), dict) else {}
    assembly = row.get("assembly") if isinstance(row.get("assembly"), dict) else {}
    contract = row.get("benchmark_contract") if isinstance(row.get("benchmark_contract"), dict) else {}
    return {
        "question_id": row.get("question_id"),
        "conversation_idx": identity.get("conversation_idx"),
        "question_type": identity.get("question_type", "unknown"),
        "candidate_failure_label": failure.get("candidate_failure_label", "unknown"),
        "raw_root_cause": failure.get("raw_root_cause", "unknown"),
        "source_hits": assembly.get("source_hits"),
        "source_total": assembly.get("source_total"),
        "review_reasons": list(contract.get("review_reasons", []) or []),
        "quarantine_reasons": list(contract.get("quarantine_reasons", []) or []),
    }


def _score_views(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    raw_rows = list(rows)
    hard_clean_rows = [
        row
        for row in rows
        if not (
            isinstance(row.get("benchmark_contract"), dict)
            and row["benchmark_contract"].get("quarantine_required")
        )
    ]
    review_clean_rows = [
        row
        for row in hard_clean_rows
        if not (
            isinstance(row.get("benchmark_contract"), dict)
            and row["benchmark_contract"].get("review_required")
        )
    ]
    return {
        "raw": _score_view(raw_rows),
        "hard_quarantine_excluded": _score_view(hard_clean_rows),
        "review_clean": _score_view(review_clean_rows),
    }


def _score_view(rows: list[dict[str, Any]]) -> dict[str, Any]:
    scores = [_row_score(row) for row in rows]
    total = len(scores)
    correct = sum(1 for score in scores if score >= 0.5)
    return {
        "total": total,
        "correct": correct,
        "accuracy": correct / total * 100 if total else 0.0,
        "avg_score": sum(scores) / total if total else 0.0,
    }


def _row_score(row: dict[str, Any]) -> float:
    answer = row.get("answer") if isinstance(row.get("answer"), dict) else {}
    try:
        return float(answer.get("score", 0.0) or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _safe_int(value: Any) -> int:
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


def build_run_manifest(
    *,
    metadata: dict[str, Any],
    telemetry_level: str,
    output_paths: dict[str, str],
    artifact_sizes: dict[str, int],
    artifact_hashes: dict[str, str],
    repo_root: Path | None,
    dataset_path: Path | None,
) -> dict[str, Any]:
    return {
        "schema_version": TELEMETRY_SCHEMA_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "telemetry_level": telemetry_level,
        "run_metadata": _compact_metadata(metadata),
        "runner_git_state": _git_state(repo_root) if repo_root else None,
        "dataset": _dataset_provenance(dataset_path),
        "output_paths": output_paths,
        "artifact_sizes": artifact_sizes,
        "artifact_hashes": artifact_hashes,
        "completeness": {
            "rca_ready": telemetry_level == "full" and bool(output_paths.get("telemetry_jsonl")),
            "missing_required_fields": [],
        },
    }


def write_telemetry_artifacts(
    *,
    evaluations: list[dict[str, Any]],
    metadata: dict[str, Any],
    output_dir: Path,
    timestamp: str,
    telemetry_level: str,
    unified_result_path: Path,
    repo_root: Path | None = None,
    dataset_path: Path | None = None,
) -> dict[str, Any]:
    validate_full_run_telemetry_preflight(
        telemetry_level=telemetry_level,
        require_full_run_telemetry=False,
    )
    if telemetry_level == "off":
        return {
            "summary": build_telemetry_summary([], telemetry_level="off"),
            "paths": {},
            "manifest": None,
        }

    output_dir.mkdir(parents=True, exist_ok=True)
    rows = [
        build_question_telemetry(
            evaluation,
            telemetry_level=telemetry_level,
            result_ref=str(unified_result_path),
        )
        for evaluation in evaluations
    ]
    paths: dict[str, str] = {}
    sizes: dict[str, int] = {}
    hashes: dict[str, str] = {}

    if telemetry_level == "full":
        jsonl_path = output_dir / f"beam_telemetry_{timestamp}.jsonl"
        _write_jsonl_atomic(jsonl_path, rows)
        paths["telemetry_jsonl"] = str(jsonl_path.resolve())
        sizes["telemetry_jsonl"] = jsonl_path.stat().st_size
        hashes["telemetry_jsonl"] = _sha256_file(jsonl_path)

    summary = build_telemetry_summary(rows, telemetry_level=telemetry_level)
    summary_path = output_dir / f"beam_telemetry_summary_{timestamp}.json"
    _write_json_atomic(summary_path, summary)
    paths["telemetry_summary"] = str(summary_path.resolve())
    sizes["telemetry_summary"] = summary_path.stat().st_size
    hashes["telemetry_summary"] = _sha256_file(summary_path)

    manifest_path = output_dir / f"beam_telemetry_manifest_{timestamp}.json"
    paths["telemetry_manifest"] = str(manifest_path.resolve())
    manifest = build_run_manifest(
        metadata=metadata,
        telemetry_level=telemetry_level,
        output_paths={**paths, "unified_result": str(unified_result_path.resolve())},
        artifact_sizes=sizes,
        artifact_hashes=hashes,
        repo_root=repo_root,
        dataset_path=dataset_path,
    )
    _write_json_atomic(manifest_path, manifest)

    return {"summary": summary, "paths": paths, "manifest": manifest}


def _retrieval_trace(retrieval: dict[str, Any], diagnostics: dict[str, Any]) -> dict[str, Any]:
    candidates = retrieval.get("search_results") if isinstance(retrieval.get("search_results"), list) else []
    return {
        "total_results": retrieval.get("total_results", len(candidates)),
        "search_latency_ms": retrieval.get("search_latency_ms"),
        "candidate_refs": [_compact_candidate(item, idx) for idx, item in enumerate(candidates[:COMPACT_CANDIDATE_LIMIT], start=1)],
        "source_ranks": diagnostics.get("source_ranks", []),
        "source_absence_state": (diagnostics.get("source_absence_diagnostics") or {}).get("by_state"),
    }


def _assembly_trace(diagnostics: dict[str, Any], retrieval: dict[str, Any]) -> dict[str, Any]:
    answer_cutoff = diagnostics.get("answer_cutoff")
    cutoff = (diagnostics.get("cutoffs") or {}).get(answer_cutoff, {}) if answer_cutoff else {}
    query_debug = retrieval.get("query_debug") if isinstance(retrieval.get("query_debug"), dict) else {}
    return {
        "answer_cutoff": answer_cutoff,
        "source_hits": cutoff.get("source_hits"),
        "source_total": cutoff.get("source_total"),
        "complete": cutoff.get("complete"),
        "partial": cutoff.get("partial"),
        "fallback_source_hits": cutoff.get("fallback_source_hits"),
        "source_set_debug_available": "source_set_assembly" in query_debug,
    }


def _answer_trace(
    cutoff_label: str,
    cutoff_result: dict[str, Any],
    result_ref: str | None,
    *,
    answer_attempted: bool,
) -> dict[str, Any]:
    answer = str(cutoff_result.get("generated_answer", "") or "")
    trace = cutoff_result.get("answer_trace") if isinstance(cutoff_result.get("answer_trace"), dict) else {}
    payload = {
        "cutoff_label": cutoff_label,
        "answer_attempted": answer_attempted,
        "judgment": cutoff_result.get("judgment"),
        "score": cutoff_result.get("score"),
        "memories_evaluated": cutoff_result.get("memories_evaluated"),
        "generated_answer_chars": len(answer),
        "generated_answer_ref": (
            f"{result_ref}#/cutoff_results/{cutoff_label}/generated_answer"
            if answer_attempted and result_ref
            else None
        ),
    }
    if trace:
        payload["replay_trace"] = copy.deepcopy(trace)
    return payload


def _judge_trace(cutoff_result: dict[str, Any]) -> dict[str, Any]:
    nugget_scores = cutoff_result.get("nugget_scores") if isinstance(cutoff_result.get("nugget_scores"), list) else []
    scores = [item.get("score") for item in nugget_scores if isinstance(item, dict)]
    failed = [idx for idx, score in enumerate(scores) if float(score or 0.0) < 0.5]
    replay_traces = [
        copy.deepcopy(item.get("judge_trace"))
        for item in nugget_scores
        if isinstance(item, dict) and isinstance(item.get("judge_trace"), dict)
    ]
    return {
        "nugget_count": len(nugget_scores),
        "failed_nugget_count": len(failed),
        "score_distribution": dict(sorted(Counter(str(score) for score in scores).items())),
        "failed_nugget_indexes": failed,
        "replay_traces": replay_traces,
        "event_ordering": cutoff_result.get("event_ordering"),
    }


def _missing_fields(
    evaluation: dict[str, Any],
    retrieval: dict[str, Any],
    diagnostics: dict[str, Any],
    cutoff_result: dict[str, Any],
) -> list[str]:
    missing = []
    if not retrieval:
        missing.append("retrieval")
    if not diagnostics:
        missing.append("source_diagnostics")
    if "cutoff_results" not in evaluation:
        missing.append("cutoff_results")
    elif not cutoff_result:
        missing.append("cutoff_result_for_answer_cutoff")
    return missing


def _failure(label: str, confidence: float, evidence_ref: str, raw_root: str | None = None) -> dict[str, Any]:
    return {
        "candidate_failure_label": label,
        "confidence": confidence,
        "evidence_refs": [evidence_ref],
        "raw_root_cause": raw_root or label,
    }


def _add_contract_reason(
    reasons: list[str],
    evidence: list[dict[str, Any]],
    reason: str,
    detail: str,
    extra: dict[str, Any] | None = None,
    *,
    severity: str | None = None,
    all_reasons: list[str] | None = None,
) -> None:
    if reason not in reasons:
        reasons.append(reason)
    if all_reasons is not None and reason not in all_reasons:
        all_reasons.append(reason)
    item = {"reason": reason, "detail": detail}
    if severity:
        item["severity"] = severity
    if extra:
        item.update(extra)
    evidence.append(item)


def _quarantine_confidence(contract: dict[str, Any]) -> float:
    reasons = set(contract.get("quarantine_reasons", []) or [])
    if reasons & {"EXACT_LITERAL_MATCH_SCORED_ZERO", "RUBRIC_ARITHMETIC_CONTRADICTION"}:
        return 0.82
    if reasons & {"EMPTY_GENERATED_ANSWER", "EMPTY_JUDGE_REASON"}:
        return 0.76
    if reasons:
        return 0.64
    return 0.35


def _extract_required_literal(nugget: str) -> str:
    text = nugget.strip()
    patterns = (
        r"should state:\s*[\"']?(.+?)[\"']?$",
        r"should mention:\s*[\"']?(.+?)[\"']?$",
        r"should include:\s*[\"']?(.+?)[\"']?$",
        r"states?\s*[\"']([^\"']+)[\"']",
    )
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            return match.group(1).strip(" .\"'")
    if len(text) <= 80 and not re.search(r"\b(avoid|explain|because|between|from)\b", text, re.IGNORECASE):
        return text.strip(" .\"'")
    return ""


def _normalize_literal(text: str) -> str:
    return re.sub(r"[^a-z0-9$%.]+", " ", text.lower()).strip()


def _normalized_contains(haystack: str, needle: str) -> bool:
    normalized_needle = _normalize_literal(needle)
    return bool(normalized_needle) and normalized_needle in _normalize_literal(haystack)


_MONTH_NUMBERS = {
    "january": 1,
    "february": 2,
    "march": 3,
    "april": 4,
    "may": 5,
    "june": 6,
    "july": 7,
    "august": 8,
    "september": 9,
    "october": 10,
    "november": 11,
    "december": 12,
}


def _rubric_arithmetic_contradictions(rubric: list[Any]) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    joined = " ".join(str(item) for item in rubric)
    expected_match = re.search(r"\b(\d{1,4})\s+days?\b", joined, flags=re.IGNORECASE)
    range_match = re.search(
        r"\bfrom\s+([A-Za-z]+)\s+(\d{1,2})\s+(?:to|till|until|through)\s+([A-Za-z]+)\s+(\d{1,2})\b",
        joined,
        flags=re.IGNORECASE,
    )
    if not expected_match or not range_match:
        return items
    start_month = _MONTH_NUMBERS.get(range_match.group(1).lower())
    end_month = _MONTH_NUMBERS.get(range_match.group(3).lower())
    if not start_month or not end_month:
        return items
    try:
        start = datetime(2024, start_month, int(range_match.group(2)))
        end = datetime(2024, end_month, int(range_match.group(4)))
    except ValueError:
        return items
    expected_days = int(expected_match.group(1))
    computed_days = (end - start).days
    if computed_days != expected_days:
        items.append(
            {
                "detail": (
                    f"Rubric expects {expected_days} days, but "
                    f"{range_match.group(0)!r} computes to {computed_days} days."
                ),
                "expected_days": expected_days,
                "computed_days": computed_days,
                "date_range": range_match.group(0),
            }
        )
    return items


def _unsupported_expected_answers(evaluation: dict[str, Any]) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    retrieval = evaluation.get("retrieval") if isinstance(evaluation.get("retrieval"), dict) else {}
    diagnostics = (
        evaluation.get("source_diagnostics")
        if isinstance(evaluation.get("source_diagnostics"), dict)
        else {}
    )
    source_keys = {
        str(item.get("source_key"))
        for item in diagnostics.get("source_ranks", []) or []
        if isinstance(item, dict) and item.get("source_key")
    }
    if not source_keys:
        return items
    search_results = retrieval.get("search_results") if isinstance(retrieval.get("search_results"), list) else []
    declared_text = " ".join(
        str(item.get("memory", "") or "")
        for item in search_results
        if isinstance(item, dict)
        and str(item.get("beam_source_key") or item.get("source_key") or "") in source_keys
    )
    if not declared_text.strip():
        return items
    for nugget in evaluation.get("rubric") or []:
        literal = _extract_required_literal(str(nugget))
        if not literal or len(literal) > 80:
            continue
        if not _normalized_contains(declared_text, literal):
            items.append(
                {
                    "detail": f"Required literal {literal!r} was not found in declared source text.",
                    "literal": literal,
                    "source_keys": sorted(source_keys),
                    "review_required": True,
                }
            )
    return items


def _first_cutoff_label(evaluation: dict[str, Any]) -> str:
    cutoff_results = evaluation.get("cutoff_results")
    if isinstance(cutoff_results, dict) and cutoff_results:
        return next(iter(cutoff_results))
    return "top_10"


def _cutoff_result(evaluation: dict[str, Any], label: str) -> dict[str, Any]:
    cutoff_results = evaluation.get("cutoff_results")
    if not isinstance(cutoff_results, dict):
        return {}
    result = cutoff_results.get(label)
    if isinstance(result, dict):
        return result
    return next((value for value in cutoff_results.values() if isinstance(value, dict)), {})


def _answer_attempted(evaluation: dict[str, Any], cutoff_result: dict[str, Any]) -> bool:
    cutoff_results = evaluation.get("cutoff_results")
    return isinstance(cutoff_results, dict) and bool(cutoff_results) and bool(cutoff_result)


def _compact_candidate(candidate: dict[str, Any], rank: int) -> dict[str, Any]:
    return {
        "rank": rank,
        "id": candidate.get("id"),
        "score": candidate.get("score"),
        "beam_source_key": candidate.get("beam_source_key") or candidate.get("source_key"),
        "beam_source_turn_id": candidate.get("beam_source_turn_id") or candidate.get("source_turn_id"),
        "created_at": candidate.get("created_at"),
        "memory_chars": len(str(candidate.get("memory", "") or "")),
    }


def _compact_metadata(metadata: dict[str, Any]) -> dict[str, Any]:
    keys = (
        "benchmark",
        "project_name",
        "run_id",
        "timestamp",
        "mode",
        "answerer_model",
        "judge_model",
        "provider",
        "judge_provider",
        "top_k",
        "top_k_cutoffs",
        "chat_sizes",
        "conversations",
        "total_questions",
        "question_types",
        "benchmark_protocol",
    )
    return {key: metadata.get(key) for key in keys if key in metadata}


def _dataset_provenance(dataset_path: Path | None) -> dict[str, Any] | None:
    if dataset_path is None or not dataset_path.exists():
        return None
    return {
        "path": str(dataset_path.resolve()),
        "sha256": _sha256_file(dataset_path),
        "bytes": dataset_path.stat().st_size,
    }


def _git_state(repo_root: Path | None) -> dict[str, Any]:
    if repo_root is None:
        return {"available": False}
    status = _git(repo_root, "status", "--short")
    return {
        "available": True,
        "branch": _git(repo_root, "branch", "--show-current"),
        "commit": _git(repo_root, "rev-parse", "HEAD"),
        "status_short": status,
        "dirty": bool(status.strip()),
        "dirty_fingerprint_sha256": hashlib.sha256(status.encode("utf-8")).hexdigest() if status.strip() else None,
    }


def _git(repo_root: Path, *args: str) -> str:
    try:
        result = subprocess.run(
            ["git", "-C", str(repo_root), *args],
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except Exception:
        return ""
    return result.stdout.strip()


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    encoded = json.dumps(payload, indent=2, ensure_ascii=False, default=str) + "\n"
    _write_text_atomic(path, encoded)


def _write_jsonl_atomic(path: Path, rows: list[dict[str, Any]]) -> None:
    text = "".join(json.dumps(row, ensure_ascii=False, default=str) + "\n" for row in rows)
    _write_text_atomic(path, text)


def _write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.{os.getpid()}.{time.monotonic_ns()}.tmp")
    tmp_path.write_text(text, encoding="utf-8")
    tmp_path.replace(path)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _parse_conversation_indices(spec: str) -> list[int]:
    indices: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            indices.extend(range(int(lo), int(hi) + 1))
        else:
            indices.append(int(part))
    return sorted(set(indices))
