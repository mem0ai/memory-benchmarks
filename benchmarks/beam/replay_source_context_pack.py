"""Offline replay gate for BEAM source-grounded context packing.

This module evaluates saved result JSON after candidate ordering is produced.
It is intentionally separate from the online Pith adapter path.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from typing import Any

from benchmarks.beam.prompts import (
    BEAM_ANSWER_PROMPT_VERSION,
    get_beam_answer_generation_prompt,
)
from benchmarks.common.pith_client import PithClient
from benchmarks.beam.source_set_assembly import (
    assemble_beam_source_set_context,
    build_beam_retrieval_plan,
    build_evidence_slots,
    choose_beam_answer_window_challenger,
    compute_all_candidate_coverage,
    evaluate_beam_answer_window_metrics_for_candidates,
    extract_evidence_atoms,
    extract_query_anchors,
    merge_beam_late_source_pressure,
    _source_group_key,
    _source_identity_key,
    _source_marker_signal,
)

SOURCE_SET_REPLAY_FOCUS_CATEGORIES = (
    "RETRIEVAL_ABSENT_ALL_CANDIDATES",
    "BASE_RECALL_PARTIAL_ALL_CANDIDATES",
    "RANKING_RECALL_BELOW_TOP50",
    "ASSEMBLER_DROPPED_ALL_AVAILABLE_SOURCES",
    "ASSEMBLER_SELECTED_PARTIAL_SOURCE_SET",
    "JUDGE_OR_WINDOW_INCOMPLETE",
)
SOURCE_SET_REPLAY_CATEGORIES = ("PASS_COMPLETE",) + SOURCE_SET_REPLAY_FOCUS_CATEGORIES
OUTPUT_CHAIN_TARGET_CATEGORIES = {
    "ASSEMBLER_DROPPED_ALL_AVAILABLE_SOURCES",
    "ASSEMBLER_SELECTED_PARTIAL_SOURCE_SET",
}
DEFAULT_SAME_POOL_TARGET_IDS = (
    "100K_12_q5_event_ordering",
    "100K_12_q17_summarization",
)
DEFAULT_SAME_POOL_CONTROL_IDS = (
    "100K_12_q18_temporal_reasoning",
    "100K_12_q10_knowledge_update",
    "100K_12_q11_knowledge_update",
    "100K_12_q16_summarization",
    "100K_12_q8_instruction_following",
    "100K_12_q9_instruction_following",
)


def _empty_cutoff(total: int) -> dict[str, Any]:
    return {
        "source_hits": 0,
        "source_total": total,
        "complete": total > 0 and False,
        "partial": False,
    }


def _result_evaluations_by_id(data: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {
        str(evaluation.get("question_id")): evaluation
        for evaluation in data.get("evaluations") or []
        if evaluation.get("question_id") is not None
    }


def _candidate_source_key(candidate: dict[str, Any]) -> str:
    value = (
        candidate.get("beam_source_key")
        or candidate.get("source_key")
        or candidate.get("beam_source_turn_id")
        or candidate.get("id")
        or ""
    )
    return str(value)


def _candidate_identity_payload(
    candidate: dict[str, Any],
    original_rank: int,
) -> dict[str, Any]:
    return {
        "original_rank": int(original_rank),
        "source_key": _candidate_source_key(candidate),
        "id": str(candidate.get("id", "") or ""),
        "beam_source_turn_id": str(candidate.get("beam_source_turn_id", "") or ""),
        "beam_source_role": str(candidate.get("beam_source_role", "") or ""),
    }


def _ordered_original_ranks_from_evaluation(
    evaluation: dict[str, Any],
    answer_window: int,
) -> list[int]:
    retrieval = evaluation.get("retrieval") or {}
    query_debug = retrieval.get("query_debug") or {}
    assembly = query_debug.get("source_set_assembly") or {}
    source_pressure = assembly.get("source_pressure_merge") or {}
    candidate_sources: list[Any] = (
        source_pressure.get("selected_ordered_original_ranks")
        or assembly.get("ordered_original_ranks")
        or query_debug.get("source_context_pack", {}).get("ordered_original_ranks")
        or []
    )
    ordered: list[int] = []
    for rank in candidate_sources:
        rank_int = _optional_int(rank)
        if rank_int is not None and rank_int > 0 and rank_int not in ordered:
            ordered.append(rank_int)
    if ordered:
        return ordered
    candidate_count = len(retrieval.get("search_results") or [])
    return list(range(1, candidate_count + 1))[:answer_window]


def _same_pool_source_record(source: dict[str, Any]) -> dict[str, Any]:
    return {
        "source_key": str(source.get("source_key", "") or ""),
        "source_id": str(source.get("source_id", "") or ""),
        "state": str(source.get("state", "") or ""),
        "rank": _optional_int(source.get("rank")),
        "identity_rank": _optional_int(source.get("identity_rank")),
        "snippet_rank": _optional_int(source.get("snippet_rank")),
        "in_answer_cutoff": bool(source.get("in_answer_cutoff")),
        "source_hit_mode": str(source.get("source_hit_mode", "") or ""),
    }


def _same_pool_source_keys(evaluation: dict[str, Any]) -> set[str]:
    candidates, _source_ranks, _surface = replay_candidate_surface(evaluation)
    return {
        _candidate_source_key(candidate)
        for candidate in candidates
        if _candidate_source_key(candidate)
    }


def _same_pool_overlap(
    prior_evaluation: dict[str, Any] | None,
    current_evaluation: dict[str, Any],
) -> dict[str, Any]:
    if not prior_evaluation:
        return {
            "available": False,
            "reason": "prior_evaluation_missing",
        }
    prior_keys = _same_pool_source_keys(prior_evaluation)
    current_keys = _same_pool_source_keys(current_evaluation)
    union = prior_keys | current_keys
    return {
        "available": True,
        "prior_unique_source_keys": len(prior_keys),
        "current_unique_source_keys": len(current_keys),
        "intersection": len(prior_keys & current_keys),
        "jaccard": round(len(prior_keys & current_keys) / len(union), 4) if union else None,
        "prior_only_count": len(prior_keys - current_keys),
        "current_only_count": len(current_keys - prior_keys),
    }


def _replace_rank_once(
    ordered_ranks: list[int],
    removed_rank: int,
    added_rank: int,
) -> list[int]:
    replaced: list[int] = []
    seen: set[int] = set()
    removed = False
    for rank in ordered_ranks:
        next_rank = (
            int(added_rank)
            if int(rank) == int(removed_rank) and not removed
            else int(rank)
        )
        if int(rank) == int(removed_rank):
            removed = True
        if next_rank in seen:
            continue
        seen.add(next_rank)
        replaced.append(next_rank)
    if int(added_rank) not in seen:
        replaced.append(int(added_rank))
    return replaced


def _same_pool_displacement_role(
    displaced_key: str,
    expected_source_keys: set[str],
) -> str:
    if displaced_key in expected_source_keys:
        return "target_expected_source"
    if displaced_key:
        return "non_required_candidate"
    return "unknown_candidate"


def _candidate_for_original_rank(
    candidates: list[dict[str, Any]],
    original_rank: int,
) -> dict[str, Any]:
    if 1 <= int(original_rank) <= len(candidates):
        return candidates[int(original_rank) - 1]
    return {}


def _candidate_window_for_ranks(
    candidates: list[dict[str, Any]],
    ordered_ranks: list[int],
    answer_window: int,
) -> list[dict[str, Any]]:
    window: list[dict[str, Any]] = []
    for rank in ordered_ranks[:answer_window]:
        candidate = _candidate_for_original_rank(candidates, int(rank))
        if candidate:
            window.append(candidate)
    return window


def _same_pool_answer_window_order(
    candidates: list[dict[str, Any]],
    ordered_ranks: list[int],
    answer_window: int,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for context_slot, rank in enumerate(ordered_ranks[:answer_window], start=1):
        candidate = _candidate_for_original_rank(candidates, int(rank))
        if not candidate:
            continue
        row = _candidate_identity_payload(candidate, int(rank))
        row["context_slot"] = context_slot
        row["created_at"] = str(candidate.get("created_at", "") or "")
        rows.append(row)
    return rows


def _build_same_pool_answer_context_replay(
    *,
    evaluation: dict[str, Any],
    candidates: list[dict[str, Any]],
    ordered_ranks: list[int],
    answer_window: int,
    variant_id: str,
) -> dict[str, Any]:
    question = str(evaluation.get("question", "") or "")
    question_type = str(evaluation.get("question_type", "") or "unknown")
    window_candidates = _candidate_window_for_ranks(
        candidates,
        ordered_ranks,
        answer_window,
    )
    return {
        "variant_id": variant_id,
        "diagnostic_only": True,
        "publishability": "diagnostic_only_not_publishable",
        "causal_status": "answer_context_prompt_ready_not_executed",
        "answer_prompt_version": BEAM_ANSWER_PROMPT_VERSION,
        "question_id": evaluation.get("question_id"),
        "question_type": question_type,
        "question": question,
        "rubric_count": len(evaluation.get("rubric") or []),
        "answer_window_order": _same_pool_answer_window_order(
            candidates,
            ordered_ranks,
            answer_window,
        ),
        "answer_prompt": get_beam_answer_generation_prompt(
            question,
            window_candidates,
            top_k=answer_window,
            question_type=question_type,
        ),
        "answerer_executed": False,
        "judge_executed": False,
    }


def _build_same_pool_variants_for_source(
    *,
    evaluation: dict[str, Any],
    candidates: list[dict[str, Any]],
    source_ranks: list[dict[str, Any]],
    current_ordered_ranks: list[int],
    answer_window: int,
    target_source: dict[str, Any],
    expected_source_keys: set[str],
    emit_answer_contexts: bool = False,
) -> list[dict[str, Any]]:
    target_rank = _optional_int(target_source.get("rank"))
    if target_rank is None or target_rank <= answer_window:
        return []
    current_top = current_ordered_ranks[:answer_window]
    if target_rank in current_top:
        return []

    current_metrics = evaluate_saved_rank_labels(
        source_ranks,
        current_ordered_ranks,
        answer_window,
    )
    variants: list[dict[str, Any]] = []
    for removed_rank in current_top:
        if int(removed_rank) == int(target_rank):
            continue
        displaced_candidate = _candidate_for_original_rank(candidates, int(removed_rank))
        displaced_key = _candidate_source_key(displaced_candidate)
        proposed = _replace_rank_once(current_ordered_ranks, int(removed_rank), int(target_rank))
        proposed_metrics = evaluate_saved_rank_labels(source_ranks, proposed, answer_window)
        delta_hits = int(proposed_metrics.get("source_hits", 0) or 0) - int(
            current_metrics.get("source_hits", 0) or 0
        )
        displacement_role = _same_pool_displacement_role(
            displaced_key,
            expected_source_keys,
        )
        if delta_hits > 0 and displacement_role != "target_expected_source":
            verdict = "source_hit_gain_without_expected_displacement"
        elif delta_hits > 0:
            verdict = "source_hit_gain_but_expected_displacement"
        else:
            verdict = "no_source_hit_gain"
        variant_id = f"restore_{target_source.get('source_key')}_replace_rank_{removed_rank}"
        variant = {
            "variant_id": variant_id,
            "target_source": _same_pool_source_record(target_source),
            "inserted_rank": int(target_rank),
            "removed_rank": int(removed_rank),
            "displaced_candidate": _candidate_identity_payload(
                displaced_candidate,
                int(removed_rank),
            ),
            "displacement_role": displacement_role,
            "source_hit_delta": delta_hits,
            "current": current_metrics,
            "variant": proposed_metrics,
            "ordered_original_ranks_top10": proposed[:answer_window],
            "verdict": verdict,
            "diagnostic_only": True,
        }
        if emit_answer_contexts:
            variant["answer_context_replay"] = _build_same_pool_answer_context_replay(
                evaluation=evaluation,
                candidates=candidates,
                ordered_ranks=proposed,
                answer_window=answer_window,
                variant_id=variant_id,
            )
        variants.append(variant)
    variants.sort(
        key=lambda row: (
            row["verdict"] != "source_hit_gain_without_expected_displacement",
            row["verdict"] != "source_hit_gain_but_expected_displacement",
            row["removed_rank"],
        )
    )
    return variants


def _build_same_pool_target_row(
    evaluation: dict[str, Any],
    prior_evaluation: dict[str, Any] | None,
    answer_window: int,
    emit_answer_contexts: bool = False,
) -> dict[str, Any]:
    candidates, source_ranks, replay_surface = replay_candidate_surface(evaluation)
    expected_source_keys = {
        str(source.get("source_key"))
        for source in source_ranks
        if source.get("source_key")
    }
    current_ordered_ranks = _ordered_original_ranks_from_evaluation(
        evaluation,
        answer_window,
    )
    current_top = current_ordered_ranks[:answer_window]
    current_metrics = evaluate_saved_rank_labels(
        source_ranks,
        current_ordered_ranks,
        answer_window,
    )
    target_sources = [
        source
        for source in source_ranks
        if source.get("state") == "ranked_below_answer_cutoff"
        and (_optional_int(source.get("rank")) or 0) > answer_window
    ]
    variants: list[dict[str, Any]] = []
    for source in target_sources:
        variants.extend(
            _build_same_pool_variants_for_source(
                evaluation=evaluation,
                candidates=candidates,
                source_ranks=source_ranks,
                current_ordered_ranks=current_ordered_ranks,
                answer_window=answer_window,
                target_source=source,
                expected_source_keys=expected_source_keys,
                emit_answer_contexts=emit_answer_contexts,
            )
        )
    gain_variants = [
        variant
        for variant in variants
        if int(variant.get("source_hit_delta", 0) or 0) > 0
    ]
    clean_gain_variants = [
        variant
        for variant in gain_variants
        if variant.get("displacement_role") != "target_expected_source"
    ]
    row = {
        "question_id": evaluation.get("question_id"),
        "question_type": evaluation.get("question_type"),
        "score": ((evaluation.get("cutoff_results") or {}).get("top_10") or {}).get("score"),
        "judgment": ((evaluation.get("cutoff_results") or {}).get("top_10") or {}).get(
            "judgment"
        ),
        "replay_surface": replay_surface,
        "candidate_count": len(candidates),
        "pool_overlap": _same_pool_overlap(prior_evaluation, evaluation),
        "current_metrics": current_metrics,
        "current_ordered_original_ranks_top10": current_top,
        "current_top10_source_keys": [
            _candidate_source_key(candidates[rank - 1])
            for rank in current_top
            if 1 <= int(rank) <= len(candidates)
        ],
        "target_sources": [_same_pool_source_record(source) for source in target_sources],
        "variant_ledger_complete": True,
        "variant_count": len(variants),
        "source_hit_gain_variant_count": len(gain_variants),
        "clean_source_hit_gain_variant_count": len(clean_gain_variants),
        "variants": variants,
        "best_variants": variants[: min(10, len(variants))],
        "diagnostic_only": True,
    }
    if emit_answer_contexts:
        row["current_answer_context_replay"] = _build_same_pool_answer_context_replay(
            evaluation=evaluation,
            candidates=candidates,
            ordered_ranks=current_ordered_ranks,
            answer_window=answer_window,
            variant_id="current_target",
        )
    return row


def _build_same_pool_control_row(
    evaluation: dict[str, Any],
    answer_window: int,
    emit_answer_contexts: bool = False,
) -> dict[str, Any]:
    candidates, source_ranks, replay_surface = replay_candidate_surface(evaluation)
    current_ordered_ranks = _ordered_original_ranks_from_evaluation(
        evaluation,
        answer_window,
    )
    row = {
        "question_id": evaluation.get("question_id"),
        "question_type": evaluation.get("question_type"),
        "score": ((evaluation.get("cutoff_results") or {}).get("top_10") or {}).get("score"),
        "judgment": ((evaluation.get("cutoff_results") or {}).get("top_10") or {}).get(
            "judgment"
        ),
        "replay_surface": replay_surface,
        "candidate_count": len(candidates),
        "current_metrics": evaluate_saved_rank_labels(
            source_ranks,
            current_ordered_ranks,
            answer_window,
        ),
        "source_cutoffs": (evaluation.get("source_diagnostics") or {}).get("cutoffs"),
        "current_ordered_original_ranks_top10": current_ordered_ranks[:answer_window],
        "diagnostic_only": True,
    }
    if emit_answer_contexts:
        row["current_answer_context_replay"] = _build_same_pool_answer_context_replay(
            evaluation=evaluation,
            candidates=candidates,
            ordered_ranks=current_ordered_ranks,
            answer_window=answer_window,
            variant_id="current_control",
        )
    return row


def build_same_pool_artifact_replay_diagnostics(
    current_data: dict[str, Any],
    *,
    prior_data: dict[str, Any] | None = None,
    answer_window: int = 10,
    target_question_ids: list[str] | None = None,
    control_question_ids: list[str] | None = None,
    emit_answer_contexts: bool = False,
) -> dict[str, Any]:
    """Build frozen-pool source-window variants from saved BEAM result artifacts."""
    current_by_id = _result_evaluations_by_id(current_data)
    prior_by_id = _result_evaluations_by_id(prior_data or {})
    targets = list(target_question_ids or DEFAULT_SAME_POOL_TARGET_IDS)
    controls = list(control_question_ids or DEFAULT_SAME_POOL_CONTROL_IDS)
    target_rows = [
        _build_same_pool_target_row(
            current_by_id[question_id],
            prior_by_id.get(question_id),
            answer_window,
            emit_answer_contexts=emit_answer_contexts,
        )
        for question_id in targets
        if question_id in current_by_id
    ]
    control_rows = [
        _build_same_pool_control_row(
            current_by_id[question_id],
            answer_window,
            emit_answer_contexts=emit_answer_contexts,
        )
        for question_id in controls
        if question_id in current_by_id
    ]
    missing_targets = [question_id for question_id in targets if question_id not in current_by_id]
    missing_controls = [question_id for question_id in controls if question_id not in current_by_id]
    clean_gain_rows = [
        row
        for row in target_rows
        if int(row.get("clean_source_hit_gain_variant_count", 0) or 0) > 0
    ]
    return {
        "enabled": True,
        "diagnostic_only": True,
        "publishability": "diagnostic_only_not_publishable",
        "causal_status": "frozen_pool_source_window_variant_not_answerer_counterfactual",
        "answer_context_replay": {
            "enabled": emit_answer_contexts,
            "diagnostic_only": True,
            "publishability": "diagnostic_only_not_publishable",
            "causal_status": "answer_context_prompt_ready_not_executed",
            "answer_prompt_version": BEAM_ANSWER_PROMPT_VERSION,
            "answerer_executed": False,
            "judge_executed": False,
        },
        "answer_window": answer_window,
        "target_question_ids": targets,
        "control_question_ids": controls,
        "missing_target_question_ids": missing_targets,
        "missing_control_question_ids": missing_controls,
        "target_count": len(target_rows),
        "control_count": len(control_rows),
        "target_rows_with_clean_source_hit_gain": len(clean_gain_rows),
        "variant_count": sum(int(row.get("variant_count", 0) or 0) for row in target_rows),
        "source_hit_gain_variant_count": sum(
            int(row.get("source_hit_gain_variant_count", 0) or 0)
            for row in target_rows
        ),
        "clean_source_hit_gain_variant_count": sum(
            int(row.get("clean_source_hit_gain_variant_count", 0) or 0)
            for row in target_rows
        ),
        "targets": target_rows,
        "controls": control_rows,
    }


def evaluate_saved_rank_labels(
    source_ranks: list[dict[str, Any]],
    ordered_original_ranks: list[int],
    answer_window: int,
) -> dict[str, Any]:
    """Evaluate saved source-rank labels against a new candidate ordering."""
    source_total = len(source_ranks)
    if source_total == 0:
        return _empty_cutoff(0)

    new_top_original_ranks = set(ordered_original_ranks[:answer_window])
    hits = sum(
        1
        for source in source_ranks
        if source.get("rank") is not None and int(source["rank"]) in new_top_original_ranks
    )
    return {
        "source_hits": hits,
        "source_total": source_total,
        "complete": hits == source_total,
        "partial": 0 < hits < source_total,
    }


def _is_complete_permutation(values: list[Any], expected_size: int) -> bool:
    """Return true when debug ranks describe a complete 1-based permutation."""
    try:
        ranks = [int(value) for value in values]
    except (TypeError, ValueError):
        return False
    return sorted(ranks) == list(range(1, expected_size + 1))


def _translate_stored_rank(rank: Any, stored_order: list[int]) -> int | None:
    if rank is None:
        return None
    try:
        rank_int = int(rank)
    except (TypeError, ValueError):
        return None
    if rank_int < 1 or rank_int > len(stored_order):
        return None
    return int(stored_order[rank_int - 1])


def replay_candidate_surface(
    evaluation: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str]:
    """Return the original candidate surface and source ranks for replay.

    Scored live artifacts store `retrieval.search_results` after online context
    packing. Their `source_diagnostics.source_ranks` are therefore post-pack
    ranks. Replaying another packer directly on that list double-packs the
    artifact and inflates acceptance. When the artifact includes the packer debug
    permutation, reconstruct the pre-pack candidate order and translate source
    labels back to original ranks before evaluating a new ordering.
    """
    retrieval = evaluation.get("retrieval") or {}
    candidates = list(retrieval.get("search_results") or [])
    source_ranks = list((evaluation.get("source_diagnostics") or {}).get("source_ranks") or [])
    query_debug = retrieval.get("query_debug") or {}
    debug = (
        query_debug.get("source_context_pack")
        or query_debug.get("source_set_assembly")
        or {}
    )
    stored_order = list(debug.get("ordered_original_ranks") or [])
    if not candidates or not _is_complete_permutation(stored_order, len(candidates)):
        return candidates, source_ranks, "stored_order"

    original_candidates: list[dict[str, Any] | None] = [None] * len(candidates)
    for post_index, original_rank in enumerate(stored_order):
        original_candidates[int(original_rank) - 1] = candidates[post_index]
    if any(candidate is None for candidate in original_candidates):
        return candidates, source_ranks, "stored_order"

    original_source_ranks: list[dict[str, Any]] = []
    for source in source_ranks:
        converted = dict(source)
        for rank_key in ("rank", "identity_rank", "snippet_rank"):
            if rank_key in converted:
                converted[rank_key] = _translate_stored_rank(
                    converted.get(rank_key),
                    stored_order,
                )
        original_source_ranks.append(converted)

    return (
        [candidate for candidate in original_candidates if candidate is not None],
        original_source_ranks,
        "reconstructed_pre_pack",
    )


def replay_evaluation(
    evaluation: dict[str, Any],
    answer_window: int,
    use_source_set_assembly: bool = False,
    use_source_pressure_merge: bool = True,
    emit_source_pressure_attempt_trace: bool = False,
    source_pressure_primary_arbitration: str = "first_accepted",
) -> dict[str, Any]:
    """Replay context packing for one saved BEAM evaluation."""
    candidates, source_ranks, replay_surface = replay_candidate_surface(evaluation)
    if use_source_set_assembly:
        reranked, debug = assemble_beam_source_set_context(
            candidates,
            str(evaluation.get("question", "")),
            str(evaluation.get("question_type", "unknown")),
            answer_window,
            len(candidates),
        )
        source_set_ordered_ranks = list(debug.get("ordered_original_ranks") or [])
        packer_reranked, packer_debug = PithClient._beam_pack_answer_window(
            candidates,
            str(evaluation.get("question", "")),
            str(evaluation.get("question_type", "unknown")),
            answer_window,
            len(candidates),
        )
        source_set_metrics = evaluate_beam_answer_window_metrics_for_candidates(
            candidates,
            str(evaluation.get("question", "")),
            str(evaluation.get("question_type", "unknown")),
            debug.get("ordered_original_ranks", []),
            answer_window,
        )
        packer_metrics = evaluate_beam_answer_window_metrics_for_candidates(
            candidates,
            str(evaluation.get("question", "")),
            str(evaluation.get("question_type", "unknown")),
            packer_debug.get("ordered_original_ranks", []),
            answer_window,
        )
        challenger_debug = choose_beam_answer_window_challenger(
            debug,
            packer_debug,
            source_set_metrics,
            packer_metrics,
        )
        debug["answer_window_challenger"] = challenger_debug
        if challenger_debug["decision"] == "packer_promoted":
            reranked = packer_reranked
            debug["packer_challenger_debug"] = packer_debug
            debug["ordered_original_ranks"] = packer_debug.get("ordered_original_ranks", [])
            debug["selected_reasons"] = packer_debug.get("selected_reasons", [])
        if use_source_pressure_merge:
            pressure = merge_beam_late_source_pressure(
                candidates,
                str(evaluation.get("question", "")),
                str(evaluation.get("question_type", "unknown")),
                challenger_debug.get("selected_ordered_original_ranks", []),
                answer_window,
                emit_attempt_trace=emit_source_pressure_attempt_trace,
                primary_arbitration=source_pressure_primary_arbitration,
            )
            debug["source_pressure_merge"] = pressure["debug"]
            if pressure["debug"]["decision"] == "source_pressure_merged":
                ordered_ranks = pressure.get("selected_ordered_original_ranks", [])
                debug["ordered_original_ranks"] = ordered_ranks
                reranked = [
                    candidates[int(rank) - 1]
                    for rank in ordered_ranks
                    if 1 <= int(rank) <= len(candidates)
                ]
        else:
            debug["source_pressure_merge"] = {"enabled": False}
        source_set_labels = evaluate_saved_rank_labels(
            source_ranks,
            source_set_ordered_ranks,
            answer_window,
        )
        selected_labels = evaluate_saved_rank_labels(
            source_ranks,
            debug.get("ordered_original_ranks", []),
            answer_window,
        )
        if source_set_labels["complete"] and not selected_labels["complete"]:
            debug["saved_source_rank_non_regression_guard"] = {
                "triggered": True,
                "reason": "source_set_saved_labels_complete",
                "restored_ordered_original_ranks": source_set_ordered_ranks,
            }
            debug["ordered_original_ranks"] = source_set_ordered_ranks
    else:
        reranked, debug = PithClient._beam_pack_answer_window(
            candidates,
            str(evaluation.get("question", "")),
            str(evaluation.get("question_type", "unknown")),
            answer_window,
            len(candidates),
        )
    del reranked

    before = evaluate_saved_rank_labels(
        source_ranks,
        list(range(1, len(candidates) + 1)),
        answer_window,
    )
    after = evaluate_saved_rank_labels(
        source_ranks,
        debug.get("ordered_original_ranks", []),
        answer_window,
    )
    return {
        "question_id": evaluation.get("question_id"),
        "question_type": evaluation.get("question_type"),
        "before": before,
        "after": after,
        "debug": debug,
        "replay_surface": replay_surface,
    }


def summarize_replay(replayed: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate before/after source-hit metrics across replayed evaluations."""
    summary = {
        "before": {"hits": 0, "total": 0, "complete_questions": 0, "partial_questions": 0},
        "after": {"hits": 0, "total": 0, "complete_questions": 0, "partial_questions": 0},
    }
    for row in replayed:
        for side in ("before", "after"):
            metrics = row[side]
            aggregate = summary[side]
            aggregate["hits"] += int(metrics.get("source_hits", 0) or 0)
            aggregate["total"] += int(metrics.get("source_total", 0) or 0)
            if metrics.get("complete"):
                aggregate["complete_questions"] += 1
            if metrics.get("partial"):
                aggregate["partial_questions"] += 1
    return summary


def _cutoff_hits(
    evaluation: dict[str, Any],
    cutoff_name: str,
) -> tuple[int | None, int | None]:
    diagnostics = evaluation.get("source_diagnostics") or {}
    cutoffs = diagnostics.get("cutoffs") or {}
    cutoff = cutoffs.get(cutoff_name)
    if not isinstance(cutoff, dict):
        return None, None
    source_hits = cutoff.get("source_hits")
    source_total = cutoff.get("source_total")
    return (
        int(source_hits) if source_hits is not None else None,
        int(source_total) if source_total is not None else None,
    )


def classify_source_set_replay_category(
    row: dict[str, Any],
    evaluation: dict[str, Any] | None = None,
) -> str:
    """Classify one replay row into the RETRIEVAL-112 source-set failure taxonomy."""
    evaluation = evaluation or {}
    after = row.get("after") or {}
    total = int(after.get("source_total", 0) or 0)
    after_hits = int(after.get("source_hits", 0) or 0)
    if after.get("complete"):
        return "PASS_COMPLETE"

    all_hits, all_total = _cutoff_hits(evaluation, "all")
    top50_hits, top50_total = _cutoff_hits(evaluation, "top_50")
    if all_hits is not None:
        all_source_total = all_total if all_total is not None else total
        if all_hits == 0:
            return "RETRIEVAL_ABSENT_ALL_CANDIDATES"
        if all_hits < all_source_total:
            return "BASE_RECALL_PARTIAL_ALL_CANDIDATES"
        if top50_hits is not None and top50_hits < (top50_total or all_source_total):
            return "RANKING_RECALL_BELOW_TOP50"

    if after_hits == 0 and total > 0:
        return "ASSEMBLER_DROPPED_ALL_AVAILABLE_SOURCES"
    if after_hits < total:
        return "ASSEMBLER_SELECTED_PARTIAL_SOURCE_SET"
    return "JUDGE_OR_WINDOW_INCOMPLETE"


def _compact_cutoff(evaluation: dict[str, Any], cutoff_name: str) -> dict[str, Any]:
    cutoff = (
        ((evaluation.get("source_diagnostics") or {}).get("cutoffs") or {}).get(cutoff_name)
        or {}
    )
    return {
        "hits": int(cutoff.get("source_hits", 0) or 0),
        "total": int(cutoff.get("source_total", 0) or 0),
        "complete": bool(cutoff.get("complete")),
    }


def _source_ranks_within_cutoff(
    source_ranks: list[dict[str, Any]],
    cutoff: int,
) -> list[int]:
    ranks: list[int] = []
    for source in source_ranks:
        rank = source.get("rank")
        if rank is None:
            continue
        try:
            rank_int = int(rank)
        except (TypeError, ValueError):
            continue
        if 1 <= rank_int <= cutoff:
            ranks.append(rank_int)
    return sorted(set(ranks))


def _optional_int(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _diagnostic_identity_payload(identity: Any) -> dict[str, Any]:
    if not isinstance(identity, dict):
        return {}
    payload: dict[str, Any] = {}
    for key in (
        "beam_source_key",
        "source_key",
        "beam_source_turn_id",
        "source_turn_id",
        "beam_source_role",
        "source_role",
    ):
        value = identity.get(key)
        if value is not None and value != "":
            payload[key] = str(value)
    aliases = identity.get("beam_source_aliases")
    if isinstance(aliases, list):
        cleaned_aliases = [
            cleaned
            for alias in aliases
            if (cleaned := _diagnostic_identity_payload(alias))
        ]
        if cleaned_aliases:
            payload["beam_source_aliases"] = cleaned_aliases
    return payload


def _diagnostic_source_record(source: dict[str, Any]) -> dict[str, Any]:
    return {
        "source_key": str(source.get("source_key", "") or ""),
        "source_id": str(source.get("source_id", "") or ""),
        "ref_index": source.get("ref_index"),
        "state": str(source.get("state", "") or ""),
        "rank": _optional_int(source.get("rank")),
        "identity_rank": _optional_int(source.get("identity_rank")),
        "snippet_rank": _optional_int(source.get("snippet_rank")),
        "snippet_identity": _diagnostic_identity_payload(source.get("snippet_identity")),
        "in_answer_cutoff": bool(source.get("in_answer_cutoff")),
        "source_hit_mode": str(source.get("source_hit_mode", "") or ""),
    }


def _rank_in_cutoff(source: dict[str, Any], cutoff: int) -> bool:
    return any(
        rank is not None and 1 <= rank <= cutoff
        for rank in (
            _optional_int(source.get("rank")),
            _optional_int(source.get("identity_rank")),
            _optional_int(source.get("snippet_rank")),
        )
    )


def _source_diagnostic_records_within_cutoff(
    source_ranks: list[dict[str, Any]],
    cutoff: int,
) -> list[dict[str, Any]]:
    return [
        _diagnostic_source_record(source)
        for source in source_ranks
        if _rank_in_cutoff(source, cutoff)
    ]


def _source_diagnostics_by_rank(
    source_ranks: list[dict[str, Any]],
) -> dict[int, dict[str, Any]]:
    by_rank: dict[int, dict[str, Any]] = {}
    for source in source_ranks:
        record = _diagnostic_source_record(source)
        for key in ("rank", "identity_rank", "snippet_rank"):
            rank = _optional_int(source.get(key))
            if rank is not None and rank not in by_rank:
                by_rank[rank] = record
    return by_rank


def _identity_matches_source(record: dict[str, Any], identity: dict[str, Any]) -> bool:
    source_key = str(record.get("source_key", "") or "")
    source_id = str(record.get("source_id", "") or "")
    candidate_key = str(
        identity.get("beam_source_key") or identity.get("source_key") or ""
    )
    candidate_id = str(
        identity.get("beam_source_turn_id") or identity.get("source_turn_id") or ""
    )
    return bool(
        (source_key and candidate_key == source_key)
        or (source_id and candidate_id == source_id)
    )


def _source_identity_match_kind(record: dict[str, Any], identity: dict[str, Any]) -> str:
    if _identity_matches_source(record, identity):
        return "exact_identity"
    aliases = identity.get("beam_source_aliases")
    if isinstance(aliases, list):
        for alias in aliases:
            if (
                isinstance(alias, dict)
                and _source_identity_match_kind(record, alias) != "no_identity_match"
            ):
                return "alias_identity"
    return "no_identity_match"


def _source_contract_evidence(
    reason: str,
    source: dict[str, Any] | None = None,
    row: dict[str, Any] | None = None,
) -> dict[str, Any]:
    evidence: dict[str, Any] = {"reason": reason}
    if source:
        snippet_identity = source.get("snippet_identity") or {}
        evidence.update(
            {
                "source_key": str(source.get("source_key", "") or ""),
                "ref_index": source.get("ref_index"),
                "identity_rank": _optional_int(source.get("identity_rank")),
                "snippet_rank": _optional_int(source.get("snippet_rank")),
                "snippet_source_key": str(
                    snippet_identity.get("beam_source_key")
                    or snippet_identity.get("source_key")
                    or ""
                ),
            }
        )
    if row:
        evidence.update(
            {
                "rank": _optional_int(row.get("rank")),
                "source_key": str(row.get("source_key", "") or ""),
                "diagnostic_source_ref_index": row.get("diagnostic_source_ref_index"),
            }
        )
    return {
        key: value
        for key, value in evidence.items()
        if value is not None and value != ""
    }


def _source_contract_diagnostics(
    source_records: list[dict[str, Any]],
    feature_matrix: list[dict[str, Any]],
) -> dict[str, Any]:
    review_reasons: list[str] = []
    behavior_candidate_reasons: list[str] = []
    evidence: list[dict[str, Any]] = []

    for source in source_records:
        if source.get("source_hit_mode") == "identity":
            continue
        identity_rank = _optional_int(source.get("identity_rank"))
        snippet_rank = _optional_int(source.get("snippet_rank"))
        snippet_identity = source.get("snippet_identity") or {}
        snippet_match_kind = _source_identity_match_kind(source, snippet_identity)
        if (
            identity_rank is not None
            and snippet_rank is not None
            and snippet_rank != identity_rank
            and snippet_identity
            and snippet_match_kind == "no_identity_match"
        ):
            review_reasons.append("SNIPPET_IDENTITY_MISMATCH")
            evidence.append(
                _source_contract_evidence("SNIPPET_IDENTITY_MISMATCH", source=source)
            )
            continue
        if (
            identity_rank is not None
            and snippet_rank is not None
            and identity_rank == snippet_rank
            and snippet_identity
            and snippet_match_kind == "exact_identity"
        ):
            behavior_candidate_reasons.append("EXACT_IDENTITY_BELOW_CUTOFF")
            evidence.append(
                _source_contract_evidence("EXACT_IDENTITY_BELOW_CUTOFF", source=source)
            )

    for row in feature_matrix:
        if row.get("oracle_inserted") and not row.get(
            "diagnostic_matches_expected_identity"
        ):
            review_reasons.append("ORACLE_INSERT_IDENTITY_MISMATCH")
            evidence.append(
                _source_contract_evidence(
                    "ORACLE_INSERT_IDENTITY_MISMATCH",
                    row=row,
                )
            )
        if (
            row.get("oracle_inserted")
            and row.get("diagnostic_identity_match_kind") == "alias_identity"
            and not row.get("diagnostic_matches_expected_snippet")
        ):
            review_reasons.append("ALIAS_ONLY_IDENTITY_BELOW_CUTOFF")
            evidence.append(
                _source_contract_evidence(
                    "ALIAS_ONLY_IDENTITY_BELOW_CUTOFF",
                    row=row,
                )
            )

    if review_reasons:
        review_state = "review_required"
    elif behavior_candidate_reasons:
        review_state = "review_clean_behavior_candidate"
    else:
        review_state = "review_required"
        review_reasons.append("INCOMPLETE_SOURCE_CONTRACT_DIAGNOSTICS")
        evidence.append(
            _source_contract_evidence("INCOMPLETE_SOURCE_CONTRACT_DIAGNOSTICS")
        )

    return {
        "review_state": review_state,
        "review_required": review_state == "review_required",
        "review_reasons": sorted(set(review_reasons)),
        "behavior_candidate_reasons": sorted(set(behavior_candidate_reasons)),
        "evidence": evidence,
    }


def _source_contract_summary(targets: list[dict[str, Any]]) -> dict[str, Any]:
    review_required_ids: list[str] = []
    behavior_candidate_ids: list[str] = []
    review_reason_counts: Counter[str] = Counter()
    behavior_candidate_reason_counts: Counter[str] = Counter()

    for target in targets:
        question_id = str(target.get("question_id", "") or "")
        contract = target.get("source_contract") or {}
        if contract.get("review_required"):
            review_required_ids.append(question_id)
        elif contract.get("review_state") == "review_clean_behavior_candidate":
            behavior_candidate_ids.append(question_id)
        review_reason_counts.update(contract.get("review_reasons") or [])
        behavior_candidate_reason_counts.update(
            contract.get("behavior_candidate_reasons") or []
        )

    return {
        "review_required_target_count": len(review_required_ids),
        "review_clean_behavior_candidate_count": len(behavior_candidate_ids),
        "review_required_question_ids": review_required_ids,
        "review_clean_behavior_candidate_question_ids": behavior_candidate_ids,
        "by_review_reason": dict(sorted(review_reason_counts.items())),
        "by_behavior_candidate_reason": dict(
            sorted(behavior_candidate_reason_counts.items())
        ),
    }


def _oracle_insert_source_ranks(
    source_ranks: list[dict[str, Any]],
    ordered_original_ranks: list[int],
    answer_window: int,
    *,
    cutoff: int = 50,
) -> dict[str, Any]:
    """Diagnostic-only saved-label insertion ceiling for top-cutoff source ranks."""
    source_rank_values = _source_ranks_within_cutoff(source_ranks, cutoff)
    selected = [int(rank) for rank in ordered_original_ranks[:answer_window]]
    inserted: list[int] = []
    source_rank_set = set(source_rank_values)

    for rank in source_rank_values:
        if rank in selected:
            continue
        for selected_index in range(len(selected) - 1, -1, -1):
            if selected[selected_index] not in source_rank_set:
                selected[selected_index] = rank
                inserted.append(rank)
                break

    selected_set = set(selected)
    full_order = selected + [
        int(rank)
        for rank in ordered_original_ranks
        if int(rank) not in selected_set
    ]
    labels = evaluate_saved_rank_labels(source_ranks, full_order, answer_window)
    return {
        "hits": labels["source_hits"],
        "total": labels["source_total"],
        "complete": labels["complete"],
        "inserted_ranks": sorted(inserted),
        "top_ranks": selected,
    }


def _diagnostic_verdict(
    category: str,
    top50: dict[str, Any],
    oracle: dict[str, Any],
    debug: dict[str, Any],
) -> str:
    if not top50.get("complete"):
        return "base_recall_not_fixable"
    if category not in OUTPUT_CHAIN_TARGET_CATEGORIES:
        return "base_recall_not_fixable"
    if not debug.get("answer_window_challenger") or not debug.get("source_pressure_merge"):
        return "runtime_signal_missing"
    if oracle.get("complete"):
        return "guard_overconstrained"
    return "runtime_signal_missing"


def _candidate_feature_matrix(
    evaluation: dict[str, Any],
    selected_ranks: list[int],
    oracle: dict[str, Any],
    source_ranks: list[dict[str, Any]],
    answer_window: int,
) -> list[dict[str, Any]]:
    """Build replay-only serving-visible candidate features for RCA targets."""
    candidates, _source_ranks, _surface = replay_candidate_surface(evaluation)
    plan = build_beam_retrieval_plan(
        str(evaluation.get("question", "")),
        str(evaluation.get("question_type", "unknown")),
        answer_window,
    )
    slots = build_evidence_slots(plan, extract_query_anchors(str(evaluation.get("question", ""))))
    atoms = extract_evidence_atoms(candidates, str(evaluation.get("question", "")))
    coverage_by_index = {
        item.candidate_index: item
        for item in compute_all_candidate_coverage(atoms, slots)
        if item.candidate_index < len(candidates)
    }
    selected_top = {int(rank) for rank in selected_ranks[:answer_window]}
    oracle_inserted = {int(rank) for rank in oracle.get("inserted_ranks", [])}
    source_ranks_within_cutoff = _source_ranks_within_cutoff(source_ranks, 50)
    diagnostics_by_rank = _source_diagnostics_by_rank(source_ranks)
    feature_ranks = sorted(
        {
            *selected_top,
            *{int(rank) for rank in oracle.get("top_ranks", [])[:answer_window]},
            *{int(rank) for rank in source_ranks_within_cutoff},
        }
    )
    rows: list[dict[str, Any]] = []
    for rank in feature_ranks:
        index = rank - 1
        if index < 0 or index >= len(candidates):
            continue
        candidate = candidates[index]
        coverage = coverage_by_index.get(index)
        evidence_features = coverage.evidence_features if coverage else {}
        source_record = diagnostics_by_rank.get(rank, {})
        candidate_identity = _diagnostic_identity_payload(candidate)
        snippet_identity = source_record.get("snippet_identity") or {}
        identity_match_kind = (
            _source_identity_match_kind(source_record, candidate_identity)
            if source_record
            else "no_identity_match"
        )
        snippet_match_kind = (
            _source_identity_match_kind(source_record, snippet_identity)
            if source_record and snippet_identity
            else "no_identity_match"
        )
        matches_expected_identity = bool(
            source_record
            and _optional_int(source_record.get("identity_rank")) == rank
            and identity_match_kind == "exact_identity"
        )
        matches_expected_snippet = bool(
            source_record and _optional_int(source_record.get("snippet_rank")) == rank
        )
        snippet_identity_mismatch = bool(
            matches_expected_snippet
            and snippet_identity
            and snippet_match_kind == "no_identity_match"
        )
        rows.append(
            {
                "rank": rank,
                "selected_current": rank in selected_top,
                "oracle_inserted": rank in oracle_inserted,
                "role": str(candidate.get("beam_source_role", "") or ""),
                "source_key": str(
                    candidate.get("beam_source_key")
                    or candidate.get("source_key")
                    or ""
                ),
                "source_turn_id": str(
                    candidate.get("beam_source_turn_id")
                    or candidate.get("source_turn_id")
                    or ""
                ),
                "source_turn_index": _optional_int(candidate.get("beam_source_turn_index")),
                "source_batch_idx": _optional_int(candidate.get("beam_source_batch_idx")),
                "has_source_identity": bool(_source_identity_key(candidate)),
                "source_group": _source_group_key(candidate),
                "source_marker": _source_marker_signal(candidate),
                "coverage_score": float((coverage.coverage_score if coverage else 0.0) or 0.0),
                "slot_ids": list(coverage.slot_ids if coverage else ()),
                "source_like_score": float(evidence_features.get("source_like_score", 0.0) or 0.0),
                "anchor_count": len(evidence_features.get("anchors", []) or []),
                "relation_markers": list(evidence_features.get("relation_markers", []) or []),
                "score": float(candidate.get("score", 0.0) or 0.0),
                "diagnostic_source_hit_mode": str(
                    source_record.get("source_hit_mode", "") or ""
                ),
                "diagnostic_source_ref_index": source_record.get("ref_index"),
                "diagnostic_identity_match_kind": identity_match_kind,
                "diagnostic_snippet_match_kind": snippet_match_kind,
                "diagnostic_matches_expected_identity": matches_expected_identity,
                "diagnostic_matches_expected_alias": identity_match_kind
                == "alias_identity",
                "diagnostic_matches_expected_snippet": matches_expected_snippet,
                "diagnostic_snippet_identity_mismatch": snippet_identity_mismatch,
            }
        )
    return rows


def _source_rank_values(source_ranks: list[dict[str, Any]]) -> list[int]:
    ranks: list[int] = []
    for source in source_ranks:
        rank = _optional_int(source.get("rank"))
        if rank is not None:
            ranks.append(rank)
    return sorted(set(ranks))


def _boundary_target_type(
    evaluation: dict[str, Any],
    boundary_ranks: list[int],
    deeper_ranks: list[int],
) -> str:
    if not boundary_ranks:
        return ""
    top10 = _compact_cutoff(evaluation, "top_10")
    if top10.get("complete"):
        return ""
    top20 = _compact_cutoff(evaluation, "top_20")
    if top20.get("complete") and not deeper_ranks:
        return "primary_boundary"
    return "mixed_boundary_regression"


def _ordered_ranks_for_boundary_diagnostics(
    replay_row: dict[str, Any],
    evaluation: dict[str, Any],
    answer_window: int,
) -> list[int]:
    debug = replay_row.get("debug") if isinstance(replay_row, dict) else {}
    ordered = [
        int(rank)
        for rank in ((debug or {}).get("ordered_original_ranks") or [])
        if isinstance(rank, int) or str(rank).isdigit()
    ]
    if ordered:
        return ordered
    candidates, _source_ranks, _surface = replay_candidate_surface(evaluation)
    return list(range(1, min(len(candidates), answer_window) + 1))


def _pairwise_boundary_discriminator(
    feature_matrix: list[dict[str, Any]],
    boundary_ranks: list[int],
) -> list[dict[str, Any]]:
    boundary_rows = [
        row for row in feature_matrix if int(row.get("rank", 0) or 0) in set(boundary_ranks)
    ]
    selected_rows = [row for row in feature_matrix if row.get("selected_current")]
    pairs: list[dict[str, Any]] = []
    for boundary in boundary_rows:
        for selected in selected_rows:
            boundary_slots = [
                slot
                for slot in boundary.get("slot_ids", [])
                if not str(slot).endswith("_context")
            ]
            selected_slots = [
                slot
                for slot in selected.get("slot_ids", [])
                if not str(slot).endswith("_context")
            ]
            boundary_group = str(boundary.get("source_group", "") or "")
            selected_group = str(selected.get("source_group", "") or "")
            pairs.append(
                {
                    "boundary_rank": int(boundary.get("rank", 0) or 0),
                    "selected_rank": int(selected.get("rank", 0) or 0),
                    "boundary_source_group": boundary_group,
                    "selected_source_group": selected_group,
                    "source_group_matches": bool(
                        boundary_group and selected_group and boundary_group == selected_group
                    ),
                    "boundary_has_source_identity": bool(
                        boundary.get("has_source_identity")
                    ),
                    "selected_has_source_identity": bool(
                        selected.get("has_source_identity")
                    ),
                    "boundary_source_marker": bool(boundary.get("source_marker")),
                    "selected_source_marker": bool(selected.get("source_marker")),
                    "boundary_required_slot_count": len(boundary_slots),
                    "selected_required_slot_count": len(selected_slots),
                    "boundary_anchor_count": int(boundary.get("anchor_count", 0) or 0),
                    "selected_anchor_count": int(selected.get("anchor_count", 0) or 0),
                    "boundary_source_like_score": float(
                        boundary.get("source_like_score", 0.0) or 0.0
                    ),
                    "selected_source_like_score": float(
                        selected.get("source_like_score", 0.0) or 0.0
                    ),
                    "boundary_score": float(boundary.get("score", 0.0) or 0.0),
                    "selected_score": float(selected.get("score", 0.0) or 0.0),
                    "selected_high_confidence": float(
                        selected.get("score", 0.0) or 0.0
                    )
                    >= 0.7,
                    "boundary_relation_markers": list(
                        boundary.get("relation_markers", []) or []
                    ),
                    "selected_relation_markers": list(
                        selected.get("relation_markers", []) or []
                    ),
                }
            )
    return pairs


def _source_pressure_attempt_trace_for_ranks(
    replay_row: dict[str, Any],
    target_ranks: list[int],
) -> list[dict[str, Any]]:
    pressure = ((replay_row.get("debug") or {}).get("source_pressure_merge") or {})
    attempt_trace = list(pressure.get("attempt_trace") or [])
    candidate_ranks = {
        int(rank)
        for rank in (pressure.get("source_pressure_candidate_ranks") or [])
        if isinstance(rank, int) or str(rank).isdigit()
    }
    by_candidate: dict[int, list[dict[str, Any]]] = {}
    for row in attempt_trace:
        rank = _optional_int(row.get("candidate_rank"))
        if rank is None:
            continue
        by_candidate.setdefault(rank, []).append(row)

    def target_state(state: str) -> str:
        if state == "candidate_not_considered":
            return "rank_not_considered"
        if state == "candidate_unattempted_due_limit":
            return "rank_unattempted_due_limit"
        return state

    def target_attempt_row(row: dict[str, Any]) -> dict[str, Any]:
        return {
            "rank": _optional_int(row.get("candidate_rank")),
            "removed_rank": _optional_int(row.get("removed_rank")),
            "accepted": bool(row.get("accepted")),
            "reason": str(row.get("reason", "") or ""),
            "limit_state": target_state(str(row.get("limit_state", "") or "")),
            "before_metrics": row.get("before_metrics") or {},
            "after_metrics": row.get("after_metrics") or {},
            "metric_delta": row.get("metric_delta") or {},
        }

    trace: list[dict[str, Any]] = []
    for rank in target_ranks:
        rows = by_candidate.get(rank, [])
        if rows:
            limit_states = sorted(
                {
                    target_state(str(row.get("limit_state", "") or ""))
                    for row in rows
                    if row.get("limit_state")
                }
            )
            trace.append(
                {
                    "target_rank": int(rank),
                    "considered": True,
                    "attempted": any(
                        row.get("limit_state") == "attempted" for row in rows
                    ),
                    "accepted": any(bool(row.get("accepted")) for row in rows),
                    "limit_states": limit_states,
                    "attempts": [target_attempt_row(row) for row in rows],
                }
            )
            continue
        considered = int(rank) in candidate_ranks
        trace.append(
            {
                "target_rank": int(rank),
                "considered": considered,
                "attempted": False,
                "accepted": False,
                "limit_states": [
                    "rank_unattempted_due_limit" if considered else "rank_not_considered"
                ],
                "attempts": [],
            }
        )
    return trace


def _boundary_source_pressure_attempt_trace(
    replay_row: dict[str, Any],
    boundary_ranks: list[int],
) -> list[dict[str, Any]]:
    trace: list[dict[str, Any]] = []
    for row in _source_pressure_attempt_trace_for_ranks(replay_row, boundary_ranks):
        boundary_row = {"boundary_rank": row["target_rank"]}
        boundary_row.update(
            {key: value for key, value in row.items() if key != "target_rank"}
        )
        trace.append(boundary_row)
    return trace


def _boundary_discriminator_verdict(
    target_type: str,
    pairwise_discriminator: list[dict[str, Any]],
) -> str:
    if target_type == "mixed_boundary_regression":
        return "mixed_requires_deep_recovery"
    if pairwise_discriminator:
        return "boundary_diagnostic_positive"
    return "boundary_signal_missing"


def _build_boundary_discriminator_diagnostics(
    replay_result: dict[str, Any],
    evaluations: list[dict[str, Any]],
    answer_window: int,
) -> dict[str, Any]:
    replay_rows_by_id = {
        row.get("question_id"): row
        for row in replay_result.get("questions", [])
        if row.get("question_id") is not None
    }
    targets: list[dict[str, Any]] = []
    by_target_type: Counter[str] = Counter()
    by_verdict: Counter[str] = Counter()

    for evaluation in evaluations:
        question_id = evaluation.get("question_id")
        source_ranks = list(
            ((evaluation.get("source_diagnostics") or {}).get("source_ranks") or [])
        )
        rank_values = _source_rank_values(source_ranks)
        boundary_ranks = [rank for rank in rank_values if 11 <= rank <= 20]
        deeper_ranks = [rank for rank in rank_values if rank > 20]
        target_type = _boundary_target_type(evaluation, boundary_ranks, deeper_ranks)
        if not target_type:
            continue

        ordered_ranks = _ordered_ranks_for_boundary_diagnostics(
            replay_rows_by_id.get(question_id, {}),
            evaluation,
            answer_window,
        )
        feature_matrix = _candidate_feature_matrix(
            evaluation,
            ordered_ranks,
            {
                "inserted_ranks": boundary_ranks,
                "top_ranks": boundary_ranks + deeper_ranks,
            },
            source_ranks,
            answer_window,
        )
        pairwise_discriminator = _pairwise_boundary_discriminator(
            feature_matrix,
            boundary_ranks,
        )
        replay_row = replay_rows_by_id.get(question_id, {})
        verdict = _boundary_discriminator_verdict(
            target_type,
            pairwise_discriminator,
        )
        by_target_type[target_type] += 1
        by_verdict[verdict] += 1
        targets.append(
            {
                "question_id": question_id,
                "target_type": target_type,
                "current": _compact_cutoff(evaluation, "top_10"),
                "top20": _compact_cutoff(evaluation, "top_20"),
                "top50": _compact_cutoff(evaluation, "top_50"),
                "all": _compact_cutoff(evaluation, "all"),
                "boundary_source_ranks": boundary_ranks,
                "deeper_source_ranks": deeper_ranks,
                "feature_matrix": feature_matrix,
                "pairwise_discriminator": pairwise_discriminator,
                "source_pressure_attempt_trace": _boundary_source_pressure_attempt_trace(
                    replay_row,
                    boundary_ranks,
                ),
                "verdict": verdict,
            }
        )

    targets.sort(key=lambda row: str(row.get("question_id", "")))
    return {
        "enabled": True,
        "target_count": len(targets),
        "primary_boundary_count": by_target_type.get("primary_boundary", 0),
        "mixed_boundary_regression_count": by_target_type.get(
            "mixed_boundary_regression",
            0,
        ),
        "by_target_type": dict(sorted(by_target_type.items())),
        "by_verdict": dict(sorted(by_verdict.items())),
        "target_question_ids": [str(target.get("question_id", "")) for target in targets],
        "targets": targets,
    }


def _ranked_below_target_type(missing_ranks: list[int]) -> str:
    near_boundary = [rank for rank in missing_ranks if 11 <= rank <= 20]
    deep = [rank for rank in missing_ranks if rank > 20]
    if near_boundary and deep:
        return "mixed_boundary_and_deep_ranked_below"
    if near_boundary:
        return "near_boundary_ranked_below"
    if deep:
        return "deep_ranked_below"
    return ""


def _ranked_below_verdict(
    target_type: str,
    attempt_trace: list[dict[str, Any]],
    current: dict[str, Any],
    final: dict[str, Any],
) -> str:
    if not target_type:
        return "not_ranked_below_target"
    if not attempt_trace:
        return "source_pressure_trace_missing"
    if any(row.get("accepted") for row in attempt_trace):
        if final.get("complete"):
            return "source_pressure_accepted_with_complete_recovery"
        if int(final.get("hits", 0) or 0) > int(current.get("hits", 0) or 0):
            return "source_pressure_accepted_with_partial_recovery"
        return "source_pressure_accepted_without_complete_recovery"
    if any(row.get("attempted") for row in attempt_trace):
        return "source_pressure_attempted_without_complete_recovery"
    if any(row.get("considered") for row in attempt_trace):
        return "source_pressure_unattempted_due_limit"
    return "source_pressure_not_considered"


def _ranked_below_missing_source_ranks(
    evaluation: dict[str, Any],
) -> list[int]:
    source_ranks = list(
        ((evaluation.get("source_diagnostics") or {}).get("source_ranks") or [])
    )
    missing_ranks: list[int] = []
    for source in source_ranks:
        if source.get("state") != "ranked_below_answer_cutoff":
            continue
        rank = _optional_int(source.get("rank"))
        if rank is not None and rank > 10:
            missing_ranks.append(rank)
    return sorted(set(missing_ranks))


def _compact_replay_after(row: dict[str, Any]) -> dict[str, Any]:
    after = row.get("after") or {}
    return {
        "hits": int(after.get("source_hits", 0) or 0),
        "total": int(after.get("source_total", 0) or 0),
        "complete": bool(after.get("complete")),
    }


def _accepted_target_summary(
    targets: list[dict[str, Any]],
    verdict: str,
) -> dict[str, Any]:
    accepted_targets = [
        target
        for target in targets
        if target.get("verdict") == verdict
    ]
    by_reason: Counter[str] = Counter()
    target_ranks_by_question: dict[str, list[int]] = {}
    accepted_attempt_count = 0
    zero_metric_delta_accept_count = 0
    high_confidence_displacement_accept_count = 0
    source_identity_nonpositive_delta_accept_count = 0

    for target in accepted_targets:
        question_id = str(target.get("question_id", ""))
        target_ranks: set[int] = set()
        for trace in target.get("source_pressure_attempt_trace") or []:
            target_rank = _optional_int(trace.get("target_rank"))
            if target_rank is not None:
                target_ranks.add(target_rank)
            for attempt in trace.get("attempts") or []:
                if not attempt.get("accepted"):
                    continue
                accepted_attempt_count += 1
                by_reason[str(attempt.get("reason", ""))] += 1
                metric_delta = attempt.get("metric_delta") or {}
                if all(float(value or 0) == 0.0 for value in metric_delta.values()):
                    zero_metric_delta_accept_count += 1
                if float(metric_delta.get("displaced_high_confidence_count", 0) or 0) > 0:
                    high_confidence_displacement_accept_count += 1
                if float(metric_delta.get("source_identity_count", 0) or 0) <= 0:
                    source_identity_nonpositive_delta_accept_count += 1
        if question_id and target_ranks:
            target_ranks_by_question[question_id] = sorted(target_ranks)

    return {
        "target_count": len(accepted_targets),
        "accepted_attempt_count": accepted_attempt_count,
        "by_reason": dict(sorted(by_reason.items())),
        "zero_metric_delta_accept_count": zero_metric_delta_accept_count,
        "high_confidence_displacement_accept_count": (
            high_confidence_displacement_accept_count
        ),
        "source_identity_nonpositive_delta_accept_count": (
            source_identity_nonpositive_delta_accept_count
        ),
        "target_question_ids": sorted(
            str(target.get("question_id", ""))
            for target in accepted_targets
            if target.get("question_id")
        ),
        "target_ranks_by_question": dict(sorted(target_ranks_by_question.items())),
    }


def _accepted_recovery_summary(
    targets: list[dict[str, Any]],
) -> dict[str, Any]:
    accepted_verdicts = [
        "source_pressure_accepted_with_complete_recovery",
        "source_pressure_accepted_with_partial_recovery",
        "source_pressure_accepted_without_complete_recovery",
    ]
    by_verdict = {
        verdict: _accepted_target_summary(targets, verdict)
        for verdict in accepted_verdicts
    }
    return {
        "target_count": sum(row["target_count"] for row in by_verdict.values()),
        "accepted_attempt_count": sum(
            row["accepted_attempt_count"] for row in by_verdict.values()
        ),
        "by_verdict": by_verdict,
    }


def _unresolved_ranked_below_summary(
    targets: list[dict[str, Any]],
    *,
    include_contract_partition: bool = True,
) -> dict[str, Any]:
    unresolved_targets = [
        target
        for target in targets
        if not str(target.get("verdict", "")).startswith("source_pressure_accepted_")
    ]
    by_verdict: Counter[str] = Counter()
    attempt_state_counts: Counter[str] = Counter()
    reject_reason_counts: Counter[str] = Counter()
    target_question_ids_by_verdict: dict[str, list[str]] = {}
    target_ranks_by_question: dict[str, list[int]] = {}
    current_by_question: dict[str, dict[str, Any]] = {}
    final_by_question: dict[str, dict[str, Any]] = {}

    for target in unresolved_targets:
        question_id = str(target.get("question_id", ""))
        verdict = str(target.get("verdict", "") or "")
        by_verdict[verdict] += 1
        if question_id:
            target_question_ids_by_verdict.setdefault(verdict, []).append(question_id)
            target_ranks_by_question[question_id] = list(
                target.get("ranked_below_source_ranks") or []
            )
            current_by_question[question_id] = dict(target.get("current") or {})
            final_by_question[question_id] = dict(target.get("final") or {})

        for trace in target.get("source_pressure_attempt_trace") or []:
            for state in trace.get("limit_states") or []:
                attempt_state_counts[str(state)] += 1
            for attempt in trace.get("attempts") or []:
                if attempt.get("accepted"):
                    continue
                reason = str(attempt.get("reason", "") or "")
                if reason:
                    reject_reason_counts[reason] += 1

    summary = {
        "target_count": len(unresolved_targets),
        "by_verdict": dict(sorted(by_verdict.items())),
        "target_question_ids_by_verdict": {
            verdict: sorted(question_ids)
            for verdict, question_ids in sorted(
                target_question_ids_by_verdict.items()
            )
        },
        "target_ranks_by_question": dict(sorted(target_ranks_by_question.items())),
        "attempt_state_counts": dict(sorted(attempt_state_counts.items())),
        "reject_reason_counts": dict(sorted(reject_reason_counts.items())),
        "current_by_question": dict(sorted(current_by_question.items())),
        "final_by_question": dict(sorted(final_by_question.items())),
    }
    if include_contract_partition:
        summary["by_source_contract"] = _unresolved_ranked_below_contract_partition(
            unresolved_targets
        )
    return summary


def _unresolved_ranked_below_contract_partition(
    unresolved_targets: list[dict[str, Any]],
) -> dict[str, Any]:
    partitions = {
        "review_required": [
            target
            for target in unresolved_targets
            if target.get("source_contract_review_state") == "review_required"
        ],
        "behavior_candidate": [
            target
            for target in unresolved_targets
            if target.get("source_contract_review_state") != "review_required"
        ],
    }
    return {
        name: _unresolved_ranked_below_summary(
            partition_targets,
            include_contract_partition=False,
        )
        for name, partition_targets in partitions.items()
    }


_SWAP_PROBE_METRIC_KEYS = (
    "covered_required_slots",
    "required_relation_bundle_count",
    "source_identity_count",
    "source_group_count",
    "source_marker_count",
    "anchor_hit_count",
    "displaced_high_confidence_count",
)


def _compact_swap_probe_metrics(metrics: dict[str, Any]) -> dict[str, int]:
    return {key: int(metrics.get(key, 0) or 0) for key in _SWAP_PROBE_METRIC_KEYS}


def _swap_probe_delta(
    before_metrics: dict[str, Any],
    after_metrics: dict[str, Any],
) -> dict[str, int]:
    before = _compact_swap_probe_metrics(before_metrics)
    after = _compact_swap_probe_metrics(after_metrics)
    return {key: int(after.get(key, 0) - before.get(key, 0)) for key in before}


def _replace_rank_for_probe(
    selected_ranks: list[int],
    removed_rank: int,
    added_rank: int,
) -> list[int]:
    replaced = [
        int(added_rank) if int(rank) == int(removed_rank) else int(rank)
        for rank in selected_ranks
    ]
    seen: set[int] = set()
    deduped: list[int] = []
    for rank in replaced:
        if rank in seen:
            continue
        seen.add(rank)
        deduped.append(rank)
    return deduped


def _swap_probe_class(delta: dict[str, int]) -> str:
    if delta.get("covered_required_slots", 0) < 0:
        return "required_slot_regression"
    if delta.get("required_relation_bundle_count", 0) < 0:
        return "required_relation_bundle_regression"
    core_preserved = (
        delta.get("source_identity_count", 0) >= 0
        and delta.get("source_group_count", 0) >= 0
        and delta.get("anchor_hit_count", 0) >= 0
        and delta.get("displaced_high_confidence_count", 0) <= 0
    )
    if not core_preserved:
        return "core_metric_regression"
    if delta.get("source_marker_count", 0) < 0:
        return "source_marker_only_regression"
    return "strict_core_metrics_preserved"


def _target_swap_probe_summary(
    evaluation: dict[str, Any],
    replay_row: dict[str, Any],
    target_ranks: list[int],
    answer_window: int,
) -> dict[str, Any]:
    candidates, _source_ranks, _surface = replay_candidate_surface(evaluation)
    selected = _ordered_ranks_for_boundary_diagnostics(
        replay_row,
        evaluation,
        answer_window,
    )[:answer_window]
    if not candidates or not selected:
        return {"enabled": False, "reason": "candidate_surface_missing"}

    question = str(evaluation.get("question", "") or "")
    question_type = str(evaluation.get("question_type", "unknown") or "unknown")

    def metrics_for(ranks: list[int]) -> dict[str, Any]:
        return evaluate_beam_answer_window_metrics_for_candidates(
            candidates,
            question,
            question_type,
            ranks,
            answer_window,
        )

    before_metrics = metrics_for(selected)
    by_class: Counter[str] = Counter()
    target_rows: list[dict[str, Any]] = []
    for target_rank in target_ranks:
        if int(target_rank) in selected:
            continue
        class_counts: Counter[str] = Counter()
        preserved_removed_ranks: list[int] = []
        marker_only_removed_ranks: list[int] = []
        for removed_rank in selected:
            proposed = _replace_rank_for_probe(selected, int(removed_rank), int(target_rank))
            after_metrics = metrics_for(proposed)
            delta = _swap_probe_delta(before_metrics, after_metrics)
            swap_class = _swap_probe_class(delta)
            by_class[swap_class] += 1
            class_counts[swap_class] += 1
            if swap_class == "strict_core_metrics_preserved":
                preserved_removed_ranks.append(int(removed_rank))
            if swap_class == "source_marker_only_regression":
                marker_only_removed_ranks.append(int(removed_rank))
        target_rows.append(
            {
                "target_rank": int(target_rank),
                "by_class": dict(sorted(class_counts.items())),
                "strict_core_preserved_removed_ranks": sorted(preserved_removed_ranks),
                "source_marker_only_regression_removed_ranks": sorted(
                    marker_only_removed_ranks
                ),
            }
        )

    return {
        "enabled": True,
        "target_count": len(target_rows),
        "by_class": dict(sorted(by_class.items())),
        "targets": target_rows,
    }


def _build_ranked_below_source_window_diagnostics(
    replay_result: dict[str, Any],
    evaluations: list[dict[str, Any]],
    answer_window: int,
    review_required_question_ids: set[str] | None = None,
) -> dict[str, Any]:
    replay_rows_by_id = {
        row.get("question_id"): row
        for row in replay_result.get("questions", [])
        if row.get("question_id") is not None
    }
    targets: list[dict[str, Any]] = []
    by_target_type: Counter[str] = Counter()
    by_verdict: Counter[str] = Counter()
    review_required_questions = set(review_required_question_ids or set())

    for evaluation in evaluations:
        top10 = _compact_cutoff(evaluation, "top_10")
        top50 = _compact_cutoff(evaluation, "top_50")
        all_cutoff = _compact_cutoff(evaluation, "all")
        if top10.get("complete") or not (
            top50.get("complete") or all_cutoff.get("complete")
        ):
            continue

        missing_ranks = _ranked_below_missing_source_ranks(evaluation)
        target_type = _ranked_below_target_type(missing_ranks)
        if not target_type:
            continue

        question_id = evaluation.get("question_id")
        replay_row = replay_rows_by_id.get(question_id, {})
        source_ranks = list(
            ((evaluation.get("source_diagnostics") or {}).get("source_ranks") or [])
        )
        ordered_ranks = _ordered_ranks_for_boundary_diagnostics(
            replay_row,
            evaluation,
            answer_window,
        )
        feature_matrix = _candidate_feature_matrix(
            evaluation,
            ordered_ranks,
            {
                "inserted_ranks": missing_ranks,
                "top_ranks": missing_ranks,
            },
            source_ranks,
            answer_window,
        )
        attempt_trace = _source_pressure_attempt_trace_for_ranks(
            replay_row,
            missing_ranks,
        )
        final = _compact_replay_after(replay_row)
        verdict = _ranked_below_verdict(target_type, attempt_trace, top10, final)
        contract_review_state = (
            "review_required"
            if str(question_id or "") in review_required_questions
            else "behavior_candidate"
        )

        by_target_type[target_type] += 1
        by_verdict[verdict] += 1
        targets.append(
            {
                "question_id": question_id,
                "source_contract_review_state": contract_review_state,
                "target_type": target_type,
                "current": top10,
                "final": final,
                "top20": _compact_cutoff(evaluation, "top_20"),
                "top50": top50,
                "all": all_cutoff,
                "ranked_below_source_ranks": missing_ranks,
                "feature_matrix": feature_matrix,
                "source_pressure_attempt_trace": attempt_trace,
                "target_swap_probe_summary": _target_swap_probe_summary(
                    evaluation,
                    replay_row,
                    missing_ranks,
                    answer_window,
                ),
                "verdict": verdict,
            }
        )

    targets.sort(key=lambda row: str(row.get("question_id", "")))
    near_boundary_count = sum(
        1
        for target in targets
        if target.get("target_type") == "near_boundary_ranked_below"
    )
    deep_count = sum(
        1 for target in targets if target.get("target_type") == "deep_ranked_below"
    )
    mixed_count = sum(
        1
        for target in targets
        if target.get("target_type") == "mixed_boundary_and_deep_ranked_below"
    )
    review_required_targets = [
        target
        for target in targets
        if target.get("source_contract_review_state") == "review_required"
    ]
    behavior_candidate_targets = [
        target
        for target in targets
        if target.get("source_contract_review_state") != "review_required"
    ]
    return {
        "enabled": True,
        "target_count": len(targets),
        "source_contract_partition": {
            "review_required_target_count": len(review_required_targets),
            "behavior_candidate_target_count": len(behavior_candidate_targets),
            "review_required_question_ids": sorted(
                str(target.get("question_id", ""))
                for target in review_required_targets
                if target.get("question_id")
            ),
            "behavior_candidate_question_ids": sorted(
                str(target.get("question_id", ""))
                for target in behavior_candidate_targets
                if target.get("question_id")
            ),
        },
        "near_boundary_count": near_boundary_count,
        "deep_count": deep_count,
        "mixed_count": mixed_count,
        "by_target_type": dict(sorted(by_target_type.items())),
        "by_verdict": dict(sorted(by_verdict.items())),
        "target_question_ids": [str(target.get("question_id", "")) for target in targets],
        "accepted_recovery_summary": _accepted_recovery_summary(targets),
        "accepted_without_recovery_summary": _accepted_target_summary(
            targets,
            "source_pressure_accepted_without_complete_recovery",
        ),
        "unresolved_ranked_below_summary": _unresolved_ranked_below_summary(targets),
        "targets": targets,
    }


def build_output_chain_diagnostics(
    replay_result: dict[str, Any],
    evaluations: list[dict[str, Any]],
    answer_window: int,
) -> dict[str, Any]:
    """Build compact replay-only diagnostics for BEAM source-window residuals."""
    eval_by_id = {
        evaluation.get("question_id"): evaluation
        for evaluation in evaluations
        if evaluation.get("question_id") is not None
    }
    targets: list[dict[str, Any]] = []
    by_category: Counter[str] = Counter()
    by_verdict: Counter[str] = Counter()
    oracle_hits_delta = 0
    oracle_complete_delta = 0

    for row in replay_result.get("questions", []):
        evaluation = eval_by_id.get(row.get("question_id"), {})
        category = classify_source_set_replay_category(row, evaluation)
        if category not in OUTPUT_CHAIN_TARGET_CATEGORIES:
            continue
        debug = row.get("debug") or {}
        source_ranks = list(
            ((evaluation.get("source_diagnostics") or {}).get("source_ranks") or [])
        )
        ordered_ranks = [
            int(rank)
            for rank in (debug.get("ordered_original_ranks") or [])
            if isinstance(rank, int) or str(rank).isdigit()
        ]
        oracle = _oracle_insert_source_ranks(
            source_ranks,
            ordered_ranks,
            answer_window,
        )
        current = row.get("after") or {}
        top50 = _compact_cutoff(evaluation, "top_50")
        challenger = debug.get("answer_window_challenger") or {}
        pressure = debug.get("source_pressure_merge") or {}
        source_set = debug.get("challenger_metrics") or {}
        verdict = _diagnostic_verdict(category, top50, oracle, debug)
        source_ranks_within_cutoff = _source_ranks_within_cutoff(source_ranks, 50)
        source_identity_diagnostics = _source_diagnostic_records_within_cutoff(
            source_ranks,
            50,
        )
        feature_matrix = _candidate_feature_matrix(
            evaluation,
            ordered_ranks,
            oracle,
            source_ranks,
            answer_window,
        )
        source_contract = _source_contract_diagnostics(
            source_identity_diagnostics,
            feature_matrix,
        )

        by_category[category] += 1
        by_verdict[verdict] += 1
        oracle_hits_delta += int(oracle["hits"]) - int(current.get("source_hits", 0) or 0)
        oracle_complete_delta += int(bool(oracle["complete"])) - int(
            bool(current.get("complete"))
        )
        targets.append(
            {
                "question_id": row.get("question_id"),
                "category": category,
                "current": {
                    "hits": int(current.get("source_hits", 0) or 0),
                    "total": int(current.get("source_total", 0) or 0),
                    "complete": bool(current.get("complete")),
                },
                "top50": top50,
                "source_ranks": source_ranks_within_cutoff,
                "source_set": {
                    "decision": source_set.get("decision"),
                    "top_ranks": debug.get("compiled_top_ranks", [])[:answer_window],
                },
                "challenger": {
                    "decision": challenger.get("decision"),
                    "reason": challenger.get("reason"),
                },
                "pressure": {
                    "decision": pressure.get("decision"),
                    "accepted_swaps": int(pressure.get("accepted_swaps", 0) or 0),
                    "rejected_reasons": dict(Counter(pressure.get("rejected_reasons") or [])),
                },
                "oracle": oracle,
                "source_identity_diagnostics": source_identity_diagnostics,
                "feature_matrix": feature_matrix,
                "source_contract": source_contract,
                "verdict": verdict,
            }
        )

    review_required_question_ids = {
        str(target.get("question_id", "") or "")
        for target in targets
        if (target.get("source_contract") or {}).get("review_required")
    }

    return {
        "enabled": True,
        "target_count": len(targets),
        "by_category": dict(sorted(by_category.items())),
        "by_verdict": dict(sorted(by_verdict.items())),
        "oracle_hits_delta": oracle_hits_delta,
        "oracle_complete_delta": oracle_complete_delta,
        "source_contract_summary": _source_contract_summary(targets),
        "targets": targets,
        "boundary_discriminator_diagnostics": _build_boundary_discriminator_diagnostics(
            replay_result,
            evaluations,
            answer_window,
        ),
        "ranked_below_source_window_diagnostics": (
            _build_ranked_below_source_window_diagnostics(
                replay_result,
                evaluations,
                answer_window,
                review_required_question_ids,
            )
        ),
    }


def summarize_replay_category_deltas(
    replay_result: dict[str, Any],
    evaluations: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Summarize category-level after-state deltas for source-set replay gates."""
    eval_by_id = {
        evaluation.get("question_id"): evaluation
        for evaluation in (evaluations or [])
        if evaluation.get("question_id") is not None
    }
    categories = {
        category: {
            "questions": 0,
            "after_hits": 0,
            "source_total": 0,
            "question_ids": [],
        }
        for category in SOURCE_SET_REPLAY_CATEGORIES
    }
    for row in replay_result.get("questions", []):
        category = classify_source_set_replay_category(
            row,
            eval_by_id.get(row.get("question_id"), {}),
        )
        bucket = categories[category]
        after = row.get("after") or {}
        bucket["questions"] += 1
        bucket["after_hits"] += int(after.get("source_hits", 0) or 0)
        bucket["source_total"] += int(after.get("source_total", 0) or 0)
        bucket["question_ids"].append(row.get("question_id"))

    missing_focus_categories = [
        category
        for category in SOURCE_SET_REPLAY_FOCUS_CATEGORIES
        if categories[category]["questions"] == 0
    ]
    return {
        "categories": categories,
        "missing_focus_categories": missing_focus_categories,
        "focus_category_delta_complete": not missing_focus_categories,
    }


def replay_file(
    path: Path,
    answer_window: int,
    use_source_set_assembly: bool = False,
    use_source_pressure_merge: bool = True,
    emit_output_chain_diagnostics: bool = False,
    emit_same_pool_diagnostics: bool = False,
    emit_same_pool_answer_contexts: bool = False,
    same_pool_prior_input: Path | None = None,
    same_pool_target_ids: list[str] | None = None,
    same_pool_control_ids: list[str] | None = None,
    source_pressure_primary_arbitration: str = "first_accepted",
) -> dict[str, Any]:
    data = json.loads(path.read_text())
    evaluations = data.get("evaluations") or []
    replayed = [
        replay_evaluation(
            evaluation,
            answer_window,
            use_source_set_assembly=use_source_set_assembly,
            use_source_pressure_merge=use_source_pressure_merge,
            emit_source_pressure_attempt_trace=emit_output_chain_diagnostics,
            source_pressure_primary_arbitration=source_pressure_primary_arbitration,
        )
        for evaluation in evaluations
    ]
    metadata = data.get("metadata") if isinstance(data.get("metadata"), dict) else {}
    result = {
        "input": str(path),
        "metadata": metadata,
        "answer_window": answer_window,
        "strategy": "source_set_assembly" if use_source_set_assembly else "source_context_pack",
        "source_pressure_merge": bool(use_source_set_assembly and use_source_pressure_merge),
        "source_pressure_primary_arbitration": source_pressure_primary_arbitration,
        "evaluations": len(replayed),
        "summary": summarize_replay(replayed),
        "fallback_count": sum(
            1
            for row in replayed
            if (row.get("debug") or {}).get("fallback_reason")
            == "NO_BUNDLE_FORMED_FALLBACK"
        ),
        "questions": replayed,
    }
    result["source_set_category_delta"] = summarize_replay_category_deltas(
        result,
        evaluations,
    )
    if emit_output_chain_diagnostics:
        result["output_chain_diagnostics"] = build_output_chain_diagnostics(
            result,
            evaluations,
            answer_window,
        )
    if emit_same_pool_diagnostics:
        prior_data = (
            json.loads(same_pool_prior_input.read_text())
            if same_pool_prior_input is not None
            else None
        )
        result["same_pool_artifact_replay_diagnostics"] = (
            build_same_pool_artifact_replay_diagnostics(
                data,
                prior_data=prior_data,
                answer_window=answer_window,
                target_question_ids=same_pool_target_ids,
                control_question_ids=same_pool_control_ids,
                emit_answer_contexts=emit_same_pool_answer_contexts,
            )
        )
    return result


def evaluate_replay_acceptance(
    replay_result: dict[str, Any],
    min_after_hits: int | None = None,
    min_after_complete: int | None = None,
    require_no_complete_regression: bool = False,
    require_predict_only: bool = False,
    fail_on_fallback: bool = False,
) -> dict[str, Any]:
    """Evaluate replay acceptance gates for fresh candidate artifacts."""
    summary = replay_result.get("summary") or {}
    before = summary.get("before") or {}
    after = summary.get("after") or {}
    failures: list[str] = []
    after_hits = int(after.get("hits", 0) or 0)
    after_complete = int(after.get("complete_questions", 0) or 0)
    before_complete = int(before.get("complete_questions", 0) or 0)
    metadata = replay_result.get("metadata") or {}

    if min_after_hits is not None and after_hits <= min_after_hits:
        failures.append(f"after_hits={after_hits} <= min_after_hits={min_after_hits}")
    if min_after_complete is not None and after_complete < min_after_complete:
        failures.append(
            f"after_complete={after_complete} < min_after_complete={min_after_complete}"
        )
    if require_no_complete_regression and after_complete < before_complete:
        failures.append(f"complete_regression={before_complete}->{after_complete}")
    if require_predict_only:
        if metadata.get("mode") != "predict_only_candidates":
            failures.append(f"metadata.mode={metadata.get('mode')} != predict_only_candidates")
        if not metadata.get("benchmark_protocol"):
            failures.append("metadata.benchmark_protocol missing")
    fallback_count = int(replay_result.get("fallback_count", 0) or 0)
    if fail_on_fallback and fallback_count:
        failures.append(f"source_set_fallback_count={fallback_count} > 0")

    return {
        "passed": not failures,
        "failures": failures,
        "after_hits": after_hits,
        "after_complete_questions": after_complete,
        "before_complete_questions": before_complete,
        "fallback_count": fallback_count,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--answer-window", default=10, type=int)
    parser.add_argument("--source-set-assembly", action="store_true")
    parser.add_argument("--disable-beam-source-pressure-merge", action="store_true")
    parser.add_argument(
        "--source-pressure-primary-arbitration",
        choices=(
            "first_accepted",
            "best_primary_once",
            "best_primary_once_guarded",
            "best_primary_once_guarded_late_rank_rescue",
        ),
        default="first_accepted",
    )
    parser.add_argument("--min-after-hits", default=None, type=int)
    parser.add_argument("--min-after-complete", default=None, type=int)
    parser.add_argument("--no-complete-regression", action="store_true")
    parser.add_argument("--require-predict-only", action="store_true")
    parser.add_argument("--fail-on-fallback", action="store_true")
    parser.add_argument("--emit-output-chain-diagnostics", action="store_true")
    parser.add_argument("--emit-same-pool-diagnostics", action="store_true")
    parser.add_argument("--emit-same-pool-answer-contexts", action="store_true")
    parser.add_argument("--same-pool-prior-input", default=None, type=Path)
    parser.add_argument(
        "--same-pool-target-id",
        action="append",
        default=None,
        help="Question id to include as a same-pool diagnostic target. Repeatable.",
    )
    parser.add_argument(
        "--same-pool-control-id",
        action="append",
        default=None,
        help="Question id to include as a same-pool diagnostic control. Repeatable.",
    )
    args = parser.parse_args()
    result = replay_file(
        args.input,
        args.answer_window,
        use_source_set_assembly=args.source_set_assembly,
        use_source_pressure_merge=not args.disable_beam_source_pressure_merge,
        emit_output_chain_diagnostics=args.emit_output_chain_diagnostics,
        emit_same_pool_diagnostics=args.emit_same_pool_diagnostics,
        emit_same_pool_answer_contexts=args.emit_same_pool_answer_contexts,
        same_pool_prior_input=args.same_pool_prior_input,
        same_pool_target_ids=args.same_pool_target_id,
        same_pool_control_ids=args.same_pool_control_id,
        source_pressure_primary_arbitration=args.source_pressure_primary_arbitration,
    )
    result["acceptance"] = evaluate_replay_acceptance(
        result,
        min_after_hits=args.min_after_hits,
        min_after_complete=args.min_after_complete,
        require_no_complete_regression=args.no_complete_regression,
        require_predict_only=args.require_predict_only,
        fail_on_fallback=args.fail_on_fallback,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    if not result["acceptance"]["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
