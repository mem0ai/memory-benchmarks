from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from typing import Any


COMPLETE_ROOT = "COMPLETE_IN_ANSWER_CONTEXT"
ABSENT_ROOT = "SOURCE_SET_ABSENT_FROM_RETRIEVAL"

IDENTITY_ACCOUNTING_STATES = frozenset(
    {
        "present_with_source_identity_mismatch",
        "present_without_source_identity",
        "source_identity_unavailable",
    }
)


def _mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _nested(mapping: Mapping[str, Any], *keys: str) -> Any:
    current: Any = mapping
    for key in keys:
        current = _mapping(current).get(key)
    return current


def _int_value(value: Any) -> int:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    if isinstance(value, str):
        try:
            return int(value)
        except ValueError:
            return 0
    return 0


def row_key(evaluation: Mapping[str, Any]) -> tuple[Any, ...]:
    coordinates = (
        evaluation.get("chat_size"),
        evaluation.get("conversation_idx"),
        evaluation.get("question_type_idx"),
        evaluation.get("question_type"),
    )
    if any(value is None for value in coordinates):
        return (*coordinates, evaluation.get("question_id"))
    return coordinates


def _source_diagnostics(evaluation: Mapping[str, Any]) -> Mapping[str, Any]:
    return _mapping(evaluation.get("source_diagnostics"))


def _root_cause(evaluation: Mapping[str, Any]) -> str:
    diagnostics = _source_diagnostics(evaluation)
    return str(
        diagnostics.get("retrieval_root_cause")
        or diagnostics.get("root_cause")
        or ""
    )


def extract_source_counts(evaluation: Mapping[str, Any]) -> dict[str, int]:
    cutoffs = _mapping(_source_diagnostics(evaluation).get("cutoffs"))
    top_10 = _mapping(cutoffs.get("top_10"))
    all_candidates = _mapping(cutoffs.get("all") or cutoffs.get("all_candidates"))
    return {
        "top_10_source_hits": _int_value(top_10.get("source_hits") or top_10.get("hits")),
        "all_source_hits": _int_value(
            all_candidates.get("source_hits") or all_candidates.get("hits")
        ),
        "top_10_source_total": _int_value(top_10.get("source_total")),
        "all_source_total": _int_value(all_candidates.get("source_total")),
    }


def source_state_counts(evaluation: Mapping[str, Any]) -> dict[str, int]:
    by_state = _mapping(
        _nested(_source_diagnostics(evaluation), "source_absence_diagnostics", "by_state")
    )
    return {str(key): _int_value(value) for key, value in by_state.items()}


def _query_debug(evaluation: Mapping[str, Any]) -> Mapping[str, Any]:
    return _mapping(_nested(evaluation, "retrieval", "query_debug"))


def source_preservation_delta(
    prior_eval: Mapping[str, Any],
    current_eval: Mapping[str, Any],
) -> dict[str, Any]:
    prior_counts = extract_source_counts(prior_eval)
    current_counts = extract_source_counts(current_eval)
    prior_root = _root_cause(prior_eval)
    current_root = _root_cause(current_eval)
    return {
        "question_id": current_eval.get("question_id") or prior_eval.get("question_id"),
        "question_type": current_eval.get("question_type") or prior_eval.get("question_type"),
        "key": row_key(current_eval),
        "prior_root_cause": prior_root,
        "current_root_cause": current_root,
        "prior_top_10_source_hits": prior_counts["top_10_source_hits"],
        "current_top_10_source_hits": current_counts["top_10_source_hits"],
        "prior_all_source_hits": prior_counts["all_source_hits"],
        "current_all_source_hits": current_counts["all_source_hits"],
        "top_10_source_hit_delta": (
            current_counts["top_10_source_hits"] - prior_counts["top_10_source_hits"]
        ),
        "all_source_hit_delta": (
            current_counts["all_source_hits"] - prior_counts["all_source_hits"]
        ),
        "newly_absent": (
            prior_root != ABSENT_ROOT and current_root == ABSENT_ROOT
        ),
        "complete_regressed": (
            prior_root == COMPLETE_ROOT and current_root != COMPLETE_ROOT
        ),
        "all_candidate_hit_loss": (
            current_counts["all_source_hits"] < prior_counts["all_source_hits"]
        ),
    }


def classify_current_mechanisms(current_eval: Mapping[str, Any]) -> list[str]:
    root = _root_cause(current_eval)
    if root == COMPLETE_ROOT:
        return []

    hints: list[str] = []
    query_debug = _query_debug(current_eval)
    assembly_debug = _mapping(query_debug.get("source_set_assembly"))
    repair_debug = _mapping(query_debug.get("candidate_recall_repair"))
    scope_debug = _mapping(query_debug.get("candidate_scope_filter"))
    pressure_debug = _mapping(assembly_debug.get("source_pressure_merge"))
    states = source_state_counts(current_eval)
    repair_triggered = repair_debug.get("triggered") is True

    if not assembly_debug:
        hints.append("assembly_unavailable_or_skipped")

    if (
        _int_value(scope_debug.get("total_dropped_foreign_count")) > 0
        or _int_value(scope_debug.get("total_missing_identity_count")) > 0
    ):
        hints.append("active_scope_filter_pressure")

    if (
        pressure_debug.get("decision") == "source_pressure_merged"
        and not repair_triggered
    ):
        hints.append("source_pressure_without_repair")

    if assembly_debug.get("compiler_passthru_reason") and not repair_triggered:
        hints.append("passthrough_suppressed_repair")

    has_identity_accounting_gap = any(
        states.get(state, 0) > 0 for state in IDENTITY_ACCOUNTING_STATES
    )
    if has_identity_accounting_gap:
        hints.append("identity_accounting_gap_possible")

    if root == ABSENT_ROOT and not has_identity_accounting_gap:
        hints.append("true_recall_absent_candidate")

    return sorted(dict.fromkeys(hints))


def _evaluation_map(result: Mapping[str, Any]) -> tuple[dict[tuple[Any, ...], Mapping[str, Any]], int]:
    evaluations = result.get("evaluations")
    if not isinstance(evaluations, list):
        return {}, 0

    mapped: dict[tuple[Any, ...], Mapping[str, Any]] = {}
    duplicate_count = 0
    for evaluation in evaluations:
        if not isinstance(evaluation, Mapping):
            continue
        key = row_key(evaluation)
        if key in mapped:
            duplicate_count += 1
        mapped[key] = evaluation
    return mapped, duplicate_count


def build_source_preservation_report(
    prior_result: Mapping[str, Any],
    current_result: Mapping[str, Any],
) -> dict[str, Any]:
    prior_evaluations, prior_duplicate_keys = _evaluation_map(prior_result)
    current_evaluations, current_duplicate_keys = _evaluation_map(current_result)
    shared_keys = sorted(set(prior_evaluations) & set(current_evaluations), key=repr)
    rows: list[dict[str, Any]] = []

    for key in shared_keys:
        prior_eval = prior_evaluations[key]
        current_eval = current_evaluations[key]
        delta = source_preservation_delta(prior_eval, current_eval)
        if not (
            delta["newly_absent"]
            or delta["complete_regressed"]
            or delta["all_candidate_hit_loss"]
        ):
            continue
        mechanisms = classify_current_mechanisms(current_eval)
        rows.append(
            {
                **delta,
                "current_source_states": source_state_counts(current_eval),
                "mechanism_hints": mechanisms,
            }
        )

    mechanism_counts = Counter(
        hint for row in rows for hint in row["mechanism_hints"]
    )
    regression_counts = Counter()
    for row in rows:
        for name in ("newly_absent", "complete_regressed", "all_candidate_hit_loss"):
            if row[name]:
                regression_counts[name] += 1

    return {
        "summary": {
            "prior_rows": len(prior_evaluations),
            "current_rows": len(current_evaluations),
            "shared_rows": len(shared_keys),
            "regression_rows": len(rows),
            "prior_duplicate_keys": prior_duplicate_keys,
            "current_duplicate_keys": current_duplicate_keys,
            "regression_counts": dict(regression_counts),
            "mechanism_counts": dict(mechanism_counts),
        },
        "rows": rows,
    }
