"""Artifact-only telemetry for scored BEAM runs."""

from __future__ import annotations

import copy
import hashlib
import json
import os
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
    failure = classify_candidate_failure(source, cutoff_result=cutoff_result)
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
        "answer": _answer_trace(cutoff_label, cutoff_result, result_ref),
        "judge": _judge_trace(cutoff_result),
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
    if raw_root == "COMPLETE_IN_ANSWER_CONTEXT" and cutoff_result:
        score = float(cutoff_result.get("score", 0.0) or 0.0)
        label = "none_detected" if score >= 0.5 else "answer_synthesis_miss"
        return _failure(label, 0.74, "cutoff_results.score", raw_root)
    return _failure("unknown", 0.35, "source_diagnostics.retrieval_root_cause", raw_root)


def product_primitive_for_question_type(question_type: str) -> str:
    return _PRODUCT_PRIMITIVES.get(question_type, "unknown")


def build_telemetry_summary(rows: list[dict[str, Any]], *, telemetry_level: str = "full") -> dict[str, Any]:
    labels: Counter[str] = Counter()
    primitives: Counter[str] = Counter()
    missing: Counter[str] = Counter()
    rca_grade_rows = 0
    for row in rows:
        failure = row.get("failure_analysis") if isinstance(row.get("failure_analysis"), dict) else {}
        labels[str(failure.get("candidate_failure_label", "unknown"))] += 1
        for primitive in failure.get("product_primitives", []) or ["unknown"]:
            primitives[str(primitive)] += 1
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
        "by_candidate_failure_label": dict(sorted(labels.items())),
        "by_product_primitive": dict(sorted(primitives.items())),
        "missing_field_counts": dict(sorted(missing.items())),
    }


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
        "source_set_debug_available": "source_set_assembly" in query_debug,
    }


def _answer_trace(cutoff_label: str, cutoff_result: dict[str, Any], result_ref: str | None) -> dict[str, Any]:
    answer = str(cutoff_result.get("generated_answer", "") or "")
    return {
        "cutoff_label": cutoff_label,
        "judgment": cutoff_result.get("judgment"),
        "score": cutoff_result.get("score"),
        "memories_evaluated": cutoff_result.get("memories_evaluated"),
        "generated_answer_chars": len(answer),
        "generated_answer_ref": f"{result_ref}#/cutoff_results/{cutoff_label}/generated_answer" if result_ref else None,
    }


def _judge_trace(cutoff_result: dict[str, Any]) -> dict[str, Any]:
    nugget_scores = cutoff_result.get("nugget_scores") if isinstance(cutoff_result.get("nugget_scores"), list) else []
    scores = [item.get("score") for item in nugget_scores if isinstance(item, dict)]
    failed = [idx for idx, score in enumerate(scores) if float(score or 0.0) < 0.5]
    return {
        "nugget_count": len(nugget_scores),
        "failed_nugget_count": len(failed),
        "score_distribution": dict(sorted(Counter(str(score) for score in scores).items())),
        "failed_nugget_indexes": failed,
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
