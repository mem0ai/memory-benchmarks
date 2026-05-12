from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from typing import Any

from benchmarks.beam.replay_source_context_pack import replay_candidate_surface


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def _as_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _saved_rows(saved_review: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {str(row["question_id"]): row for row in saved_review.get("rows", [])}


def _fresh_rows(fresh_comparison: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {str(row["question_id"]): row for row in fresh_comparison.get("rows", [])}


def _fresh_evaluations(fresh_candidates: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {
        str(evaluation["question_id"]): evaluation
        for evaluation in fresh_candidates.get("evaluations", [])
    }


def _fresh_source_positions(evaluation: dict[str, Any] | None) -> list[dict[str, Any]]:
    if not evaluation:
        return []
    _, translated_sources, _ = replay_candidate_surface(evaluation)
    raw_sources = list((evaluation.get("source_diagnostics") or {}).get("source_ranks") or [])
    rows: list[dict[str, Any]] = []
    for index, source in enumerate(translated_sources):
        raw = raw_sources[index] if index < len(raw_sources) else {}
        rank = source.get("rank")
        rows.append(
            {
                "source_key": source.get("source_key"),
                "source_id": source.get("source_id"),
                "original_rank": rank,
                "raw_rank": raw.get("rank"),
                "state": raw.get("state") or source.get("state"),
                "in_answer_cutoff": bool(raw.get("in_answer_cutoff")),
                "late_rank_eligible": rank is not None and _as_int(rank) > 25,
            }
        )
    return rows


def _source_position_summary(positions: list[dict[str, Any]]) -> dict[str, Any]:
    states = Counter(str(row.get("state") or "unknown") for row in positions)
    ranks = [_as_int(row.get("original_rank")) for row in positions if row.get("original_rank") is not None]
    return {
        "source_count": len(positions),
        "state_counts": dict(states),
        "original_ranks": ranks,
        "late_rank_eligible_count": sum(1 for row in positions if row.get("late_rank_eligible")),
        "answer_window_count": sum(1 for row in positions if row.get("in_answer_cutoff")),
    }


def classify_stability(
    saved_row: dict[str, Any] | None,
    fresh_row: dict[str, Any] | None,
    fresh_positions: list[dict[str, Any]],
) -> str:
    if fresh_row is None:
        return "fresh_row_missing"
    saved_delta = _as_int((saved_row or {}).get("delta_hit_vs_guard"))
    fresh_delta = _as_int(fresh_row.get("delta_hits"))
    fresh_switched = bool(fresh_row.get("rescue_switched"))
    fresh_guard_hits = _as_int(fresh_row.get("guard_hits"))
    saved_guard_hits = _as_int(((saved_row or {}).get("guarded") or {}).get("source_hits"))
    saved_late_hits = _as_int(((saved_row or {}).get("late") or {}).get("source_hits"))
    saved_had_expected_late = (
        _as_int(((saved_row or {}).get("best_only_stats") or {}).get("expected_count")) > 0
    )
    position_summary = _source_position_summary(fresh_positions)

    if fresh_delta > 0:
        return "fresh_reproduced_or_new_win"
    if saved_delta > 0 and fresh_guard_hits >= max(saved_late_hits, saved_guard_hits + saved_delta):
        return "fresh_baseline_already_covered_saved_gain"
    if saved_delta > 0 and position_summary["state_counts"].get("absent_from_retrieval", 0):
        return "fresh_expected_source_absent_or_unavailable"
    if saved_delta > 0 and saved_had_expected_late and position_summary["late_rank_eligible_count"] == 0:
        return "fresh_expected_source_not_late_rank_eligible"
    if saved_delta > 0 and not fresh_switched:
        return "fresh_rescue_not_eligible_or_guarded_out"
    if fresh_switched:
        return "fresh_neutral_source_like_switch"
    return "stable_neutral"


def build_report(
    saved_review: dict[str, Any],
    fresh_comparison: dict[str, Any],
    fresh_candidates: dict[str, Any],
) -> dict[str, Any]:
    saved_by_id = _saved_rows(saved_review)
    fresh_by_id = _fresh_rows(fresh_comparison)
    evaluations_by_id = _fresh_evaluations(fresh_candidates)
    saved_win_ids = set((saved_review.get("summary") or {}).get("hit_win_rows") or [])
    fresh_win_ids = set(fresh_comparison.get("hit_wins") or [])
    all_ids = sorted(set(saved_by_id) | set(fresh_by_id))
    rows: list[dict[str, Any]] = []
    for question_id in all_ids:
        saved_row = saved_by_id.get(question_id)
        fresh_row = fresh_by_id.get(question_id)
        positions = _fresh_source_positions(evaluations_by_id.get(question_id))
        classification = classify_stability(saved_row, fresh_row, positions)
        rows.append(
            {
                "question_id": question_id,
                "question_type": (fresh_row or saved_row or {}).get("question_type"),
                "classification": classification,
                "saved_hit_win": question_id in saved_win_ids,
                "fresh_hit_win": question_id in fresh_win_ids,
                "saved": {
                    "guarded": (saved_row or {}).get("guarded"),
                    "late": (saved_row or {}).get("late"),
                    "delta_hit_vs_guard": (saved_row or {}).get("delta_hit_vs_guard"),
                    "delta_complete_vs_guard": (saved_row or {}).get("delta_complete_vs_guard"),
                    "late_rank_rescue": (saved_row or {}).get("late_rank_rescue"),
                    "best_only_stats": (saved_row or {}).get("best_only_stats"),
                },
                "fresh": {
                    "guard_hits": (fresh_row or {}).get("guard_hits"),
                    "late_hits": (fresh_row or {}).get("late_hits"),
                    "delta_hits": (fresh_row or {}).get("delta_hits"),
                    "guard_complete": (fresh_row or {}).get("guard_complete"),
                    "late_complete": (fresh_row or {}).get("late_complete"),
                    "delta_complete": (fresh_row or {}).get("delta_complete"),
                    "rescue_switched": (fresh_row or {}).get("rescue_switched"),
                    "late_rank_rescue_decision": (fresh_row or {}).get(
                        "late_rank_rescue_decision"
                    ),
                    "accepted_swap_details": (fresh_row or {}).get("accepted_swap_details"),
                },
                "fresh_expected_source_positions": positions,
                "fresh_expected_source_position_summary": _source_position_summary(positions),
            }
        )

    classification_counts = Counter(row["classification"] for row in rows)
    saved_win_rows = [row for row in rows if row["saved_hit_win"]]
    return {
        "saved_review": saved_review.get("run_root") or saved_review.get("summary"),
        "fresh_run_root": fresh_comparison.get("run_root"),
        "row_count": len(rows),
        "classification_counts": dict(classification_counts),
        "saved_hit_win_stability_counts": dict(
            Counter(row["classification"] for row in saved_win_rows)
        ),
        "fresh_hit_wins": sorted(fresh_win_ids),
        "saved_hit_wins": sorted(saved_win_ids),
        "verdict": _verdict(rows),
        "rows": rows,
    }


def _verdict(rows: list[dict[str, Any]]) -> str:
    saved_win_rows = [row for row in rows if row["saved_hit_win"]]
    if not saved_win_rows:
        return "no_saved_wins_to_compare"
    reproduced = sum(
        1
        for row in saved_win_rows
        if row["classification"]
        in {"fresh_reproduced_or_new_win", "fresh_baseline_already_covered_saved_gain"}
    )
    if reproduced == len(saved_win_rows):
        return "saved_wins_stable_or_already_covered"
    if reproduced:
        return "saved_wins_partially_stable_candidate_pool_shift"
    return "saved_wins_not_stable_candidate_pool_shift"


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Compare saved and fresh BEAM late-rank rescue candidate-pool stability."
    )
    parser.add_argument("--saved-review", required=True, type=Path)
    parser.add_argument("--fresh-comparison", required=True, type=Path)
    parser.add_argument("--fresh-candidates", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    report = build_report(
        _read_json(args.saved_review),
        _read_json(args.fresh_comparison),
        _read_json(args.fresh_candidates),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True))
    print(
        json.dumps(
            {
                "row_count": report["row_count"],
                "classification_counts": report["classification_counts"],
                "saved_hit_win_stability_counts": report[
                    "saved_hit_win_stability_counts"
                ],
                "fresh_hit_wins": report["fresh_hit_wins"],
                "verdict": report["verdict"],
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
