from __future__ import annotations

import argparse
import json
from collections import Counter
from itertools import combinations
from pathlib import Path
from typing import Any

from benchmarks.beam.replay_source_context_pack import replay_candidate_surface
from benchmarks.beam.source_pressure_feature_discovery import (
    _candidate_feature_row,
    _coverage_by_index,
)


MODE_FIRST = "first_accepted"
MODE_BEST = "best_primary_once"
MODE_GUARDED = "best_primary_once_guarded"
MODE_NAMES = (MODE_FIRST, MODE_BEST, MODE_GUARDED)

COHORT_KEYS = {
    "positive_complete_loss": "guard_complete_losses_vs_best",
    "recovery_control": "guard_recovers_best_hit_losses_vs_first",
    "blocked_best_win_boundary": "guard_loses_best_hit_wins_vs_first",
}


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def _question_map(result: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {str(row["question_id"]): row for row in result.get("questions", [])}


def _selected_ranks(question: dict[str, Any], answer_window: int) -> set[int]:
    merge_debug = (question.get("debug") or {}).get("source_pressure_merge") or {}
    ranks = merge_debug.get("selected_ordered_original_ranks") or []
    return {int(rank) for rank in ranks[:answer_window]}


def _stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    features = [row.get("features") or {} for row in rows]
    ranks = [int(row.get("rank") or 999999) for row in rows]
    source_like = [float(feature.get("source_like_score") or 0.0) for feature in features]
    anchors = [int(feature.get("anchor_count") or 0) for feature in features]
    required_slots = [
        int(feature.get("required_slot_count") or 0) for feature in features
    ]
    return {
        "count": len(rows),
        "expected_count": sum(1 for row in rows if row.get("expected_source")),
        "identity_count": sum(
            1 for feature in features if feature.get("has_source_identity")
        ),
        "marker_count": sum(
            1 for feature in features if feature.get("has_source_marker")
        ),
        "required_slot_count_max": max(required_slots or [0]),
        "source_like_max": max(source_like or [0.0]),
        "source_like_min": min(source_like or [0.0]),
        "anchor_max": max(anchors or [0]),
        "rank_min": min(ranks or [0]),
    }


def _guard_comparison(question: dict[str, Any]) -> dict[str, Any]:
    merge_debug = (question.get("debug") or {}).get("source_pressure_merge") or {}
    decision = merge_debug.get("guarded_best_decision") or {}
    return decision.get("comparison") or {}


def _guard_reason(question: dict[str, Any]) -> str:
    merge_debug = (question.get("debug") or {}).get("source_pressure_merge") or {}
    decision = merge_debug.get("guarded_best_decision") or {}
    return str(decision.get("reason") or "")


def _predicate_values(row: dict[str, Any]) -> dict[str, bool]:
    best_only = row["best_only_stats"]
    regressions = set(row["regression_keys"])
    rank_min = int(best_only["rank_min"])
    source_like_max = float(best_only["source_like_max"])
    marker_count = int(best_only["marker_count"])
    identity_count = int(best_only["identity_count"])
    count = int(best_only["count"])
    no_required_regression = not (
        {"covered_required_slots", "required_relation_bundle_count"} & regressions
    )
    return {
        "best_only_has_marker": marker_count > 0,
        "best_only_all_marker": count > 0 and marker_count == count,
        "best_only_any_identity": identity_count > 0,
        "best_only_all_identity": count > 0 and identity_count == count,
        "best_only_source_like_ge_09": source_like_max >= 0.9,
        "best_only_source_like_ge_08": source_like_max >= 0.8,
        "best_only_rank_gt_25": 999999 > rank_min > 25,
        "best_only_rank_le_20": rank_min <= 20,
        "no_required_regression": no_required_regression,
        "anchor_only_metric_regression": regressions == {"anchor_hit_count"},
        "not_source_identity_regression": "source_identity_count" not in regressions,
        "marker_replacement_nonnegative": (
            float(row.get("marker_replacement_delta") or 0.0) >= 0.0
        ),
        "final_source_like_nonnegative": (
            float(row.get("final_source_like_delta") or 0.0) >= 0.0
        ),
        "displaced_high_confidence_nonpositive": (
            float(row.get("displaced_high_confidence_delta") or 0.0) <= 0.0
        ),
    }


def _primary_class(cohorts: list[str]) -> str:
    for row_class in (
        "positive_complete_loss",
        "recovery_control",
        "blocked_best_win_boundary",
    ):
        if row_class in cohorts:
            return row_class
    return "other"


def _build_row(
    question_id: str,
    cohorts: list[str],
    evaluation: dict[str, Any],
    questions_by_mode: dict[str, dict[str, dict[str, Any]]],
    answer_window: int,
) -> dict[str, Any]:
    candidates, source_ranks, _ = replay_candidate_surface(evaluation)
    expected_keys = {str(source.get("source_key")) for source in source_ranks}
    coverage = _coverage_by_index(
        candidates,
        str(evaluation.get("question", "")),
        str(evaluation.get("question_type", "unknown")),
        answer_window,
    )
    selected_by_mode = {
        mode: _selected_ranks(questions_by_mode[mode][question_id], answer_window)
        for mode in MODE_NAMES
    }
    best_only_ranks = sorted(selected_by_mode[MODE_BEST] - selected_by_mode[MODE_GUARDED])
    guarded_only_ranks = sorted(
        selected_by_mode[MODE_GUARDED] - selected_by_mode[MODE_BEST]
    )
    best_only_rows = [
        _candidate_feature_row(candidates, coverage, rank, expected_keys)
        for rank in best_only_ranks
    ]
    guarded_only_rows = [
        _candidate_feature_row(candidates, coverage, rank, expected_keys)
        for rank in guarded_only_ranks
    ]
    guarded_question = questions_by_mode[MODE_GUARDED][question_id]
    comparison = _guard_comparison(guarded_question)
    regressions = comparison.get("regressions") or {}
    row = {
        "question_id": question_id,
        "question_type": evaluation.get("question_type"),
        "class": _primary_class(cohorts),
        "cohorts": cohorts,
        "guard_reason": _guard_reason(guarded_question),
        "first_after": questions_by_mode[MODE_FIRST][question_id].get("after") or {},
        "best_after": questions_by_mode[MODE_BEST][question_id].get("after") or {},
        "guarded_after": guarded_question.get("after") or {},
        "best_only_ranks": best_only_ranks,
        "guarded_only_ranks": guarded_only_ranks,
        "best_only_stats": _stats(best_only_rows),
        "guarded_only_stats": _stats(guarded_only_rows),
        "regression_keys": sorted(str(key) for key in regressions),
        "displaced_high_confidence_delta": comparison.get(
            "displaced_high_confidence_delta"
        ),
        "marker_replacement_delta": comparison.get("marker_replacement_delta"),
        "final_source_like_delta": comparison.get("final_source_like_delta"),
    }
    row["predicates"] = _predicate_values(row)
    return row


def _cohort_lookup(row_delta_summary: dict[str, Any]) -> dict[str, list[str]]:
    lookup: dict[str, list[str]] = {}
    for row_class, summary_key in COHORT_KEYS.items():
        for row in row_delta_summary.get(summary_key, []):
            lookup.setdefault(str(row.get("question_id")), []).append(row_class)
    return lookup


def _predicate_coverage(rows: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    predicate_names = sorted(rows[0]["predicates"]) if rows else []
    coverage: dict[str, dict[str, int]] = {}
    for predicate in predicate_names:
        counts: Counter[str] = Counter()
        for row in rows:
            if not row["predicates"].get(predicate):
                continue
            counts.update(row["cohorts"])
        coverage[predicate] = dict(counts)
    return coverage


def _zero_control_combinations(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    predicate_names = sorted(rows[0]["predicates"]) if rows else []
    no_recovery: list[dict[str, Any]] = []
    for size in range(1, 4):
        for predicates in combinations(predicate_names, size):
            matched = [
                row
                for row in rows
                if all(row["predicates"].get(predicate) for predicate in predicates)
            ]
            counts: Counter[str] = Counter()
            for row in matched:
                counts.update(row["cohorts"])
            if counts["positive_complete_loss"] and counts["recovery_control"] == 0:
                no_recovery.append(
                    {
                        "predicates": list(predicates),
                        "cohort_counts": dict(counts),
                    }
                )
    no_recovery.sort(
        key=lambda item: (
            item["cohort_counts"].get("positive_complete_loss", 0),
            item["cohort_counts"].get("blocked_best_win_boundary", 0),
            -len(item["predicates"]),
        ),
        reverse=True,
    )
    return {
        "zero_recovery_control": no_recovery[:25],
    }


def _simulate_predicate(
    rows: list[dict[str, Any]],
    predicate: str,
    baseline_total: int,
) -> dict[str, Any]:
    hits = 0
    complete = 0
    partial = 0
    switches = 0
    hit_wins = 0
    hit_losses = 0
    complete_wins = 0
    complete_losses = 0
    switched_questions: list[str] = []
    for row in rows:
        use_best = bool(row["predicates"].get(predicate))
        guarded_after = row["guarded_after"]
        best_after = row["best_after"]
        chosen = best_after if use_best else guarded_after
        hits += int(chosen.get("source_hits") or 0)
        complete += int(bool(chosen.get("complete")))
        partial += int(bool(chosen.get("partial")))
        if not use_best:
            continue
        switches += 1
        switched_questions.append(str(row["question_id"]))
        if int(best_after.get("source_hits") or 0) > int(guarded_after.get("source_hits") or 0):
            hit_wins += 1
        if int(best_after.get("source_hits") or 0) < int(guarded_after.get("source_hits") or 0):
            hit_losses += 1
        if best_after.get("complete") and not guarded_after.get("complete"):
            complete_wins += 1
        if guarded_after.get("complete") and not best_after.get("complete"):
            complete_losses += 1
    return {
        "predicate": predicate,
        "switches": switches,
        "after": {
            "hits": hits,
            "complete_questions": complete,
            "partial_questions": partial,
            "total": baseline_total,
        },
        "delta_vs_guarded": {
            "hit_wins": hit_wins,
            "hit_losses": hit_losses,
            "complete_wins": complete_wins,
            "complete_losses": complete_losses,
        },
        "switched_questions": switched_questions,
    }


def build_matrix(replay_dir: Path, answer_window: int) -> dict[str, Any]:
    results = {mode: _read_json(replay_dir / f"{mode}.json") for mode in MODE_NAMES}
    row_delta_summary = _read_json(replay_dir / "row_delta_summary.json")
    input_path = Path(results[MODE_FIRST]["input"])
    input_payload = _read_json(input_path)
    evaluations = {
        str(evaluation["question_id"]): evaluation
        for evaluation in input_payload.get("evaluations", [])
    }
    questions_by_mode = {
        mode: _question_map(result) for mode, result in results.items()
    }
    cohort_lookup = _cohort_lookup(row_delta_summary)
    rows = [
        _build_row(
            question_id,
            cohort_lookup.get(question_id, []),
            evaluation,
            questions_by_mode,
            answer_window,
        )
        for question_id, evaluation in evaluations.items()
    ]
    cohort_rows = [row for row in rows if row["cohorts"]]
    cohort_membership_counts: Counter[str] = Counter()
    for row in cohort_rows:
        cohort_membership_counts.update(row["cohorts"])
    predicate_names = sorted(rows[0]["predicates"]) if rows else []
    simulations = {
        predicate: _simulate_predicate(
            rows,
            predicate,
            int(results[MODE_GUARDED]["summary"]["after"]["total"]),
        )
        for predicate in predicate_names
    }
    return {
        "replay_dir": str(replay_dir),
        "input": str(input_path),
        "answer_window": answer_window,
        "row_count": len(rows),
        "cohort_unique_row_count": len(cohort_rows),
        "cohort_membership_counts": dict(cohort_membership_counts),
        "primary_class_counts": dict(Counter(row["class"] for row in cohort_rows)),
        "baselines": {
            mode: results[mode]["summary"]["after"] for mode in MODE_NAMES
        },
        "predicate_coverage": _predicate_coverage(cohort_rows),
        "zero_control_combinations": _zero_control_combinations(cohort_rows),
        "simulations": simulations,
        "rows": rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build BEAM source-pressure positive/control discriminator matrix."
    )
    parser.add_argument("--replay-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--answer-window", type=int, default=10)
    args = parser.parse_args()

    matrix = build_matrix(args.replay_dir, answer_window=args.answer_window)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(matrix, indent=2, sort_keys=True))
    summary = {
        "cohort_membership_counts": matrix["cohort_membership_counts"],
        "primary_class_counts": matrix["primary_class_counts"],
        "baselines": matrix["baselines"],
        "best_candidate_simulation": matrix["simulations"].get("best_only_rank_gt_25"),
        "zero_recovery_control_top": matrix["zero_control_combinations"][
            "zero_recovery_control"
        ][:5],
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
