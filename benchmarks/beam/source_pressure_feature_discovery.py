from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from benchmarks.beam.replay_source_context_pack import replay_candidate_surface, replay_evaluation
from benchmarks.beam.source_set_assembly import (
    _source_pressure_rank_features,
    build_beam_retrieval_plan,
    build_evidence_slots,
    compute_all_candidate_coverage,
    extract_evidence_atoms,
    extract_query_anchors,
)


FEATURES: tuple[str, ...] = (
    "anchor_count",
    "source_like_score",
    "score",
    "rank_preference",
)


def _candidate_key(candidate: dict[str, Any]) -> str:
    return str(candidate.get("beam_source_key") or "")


def _candidate_feature_row(
    candidates: list[dict[str, Any]],
    coverage_by_index: dict[int, Any],
    rank: int | None,
    expected_keys: set[str],
) -> dict[str, Any]:
    if rank is None or rank < 1 or rank > len(candidates):
        return {"rank": rank, "missing_candidate": True}
    candidate = candidates[rank - 1]
    pressure_features = _source_pressure_rank_features(
        candidate,
        coverage_by_index.get(rank - 1),
    )
    key = _candidate_key(candidate)
    return {
        "rank": rank,
        "beam_source_key": key,
        "expected_source": key in expected_keys,
        "score": round(float(candidate.get("score", 0.0) or 0.0), 6),
        "rank_preference": -rank,
        "features": pressure_features,
    }


def _feature_value(row: dict[str, Any], feature: str) -> float:
    if feature in {"score", "rank_preference"}:
        return float(row.get(feature, 0.0) or 0.0)
    return float((row.get("features") or {}).get(feature, 0.0) or 0.0)


def _compare_feature(lost: dict[str, Any], added: dict[str, Any], feature: str) -> str:
    lost_value = _feature_value(lost, feature)
    added_value = _feature_value(added, feature)
    if lost_value > added_value:
        return "lost_expected_beats_added"
    if lost_value < added_value:
        return "added_beats_lost_expected"
    return "tie"


def _coverage_by_index(candidates: list[dict[str, Any]], question: str, question_type: str, answer_window: int) -> dict[int, Any]:
    plan = build_beam_retrieval_plan(question, question_type, answer_window)
    slots = build_evidence_slots(plan, extract_query_anchors(question))
    atoms = extract_evidence_atoms(candidates, question)
    return {
        item.candidate_index: item
        for item in compute_all_candidate_coverage(atoms, slots)
        if item.candidate_index < len(candidates)
    }


def analyze_evaluation(evaluation: dict[str, Any], answer_window: int = 10) -> dict[str, Any]:
    candidates, source_ranks, replay_surface = replay_candidate_surface(evaluation)
    expected_rank_by_key = {
        str(source.get("source_key")): source.get("rank")
        for source in source_ranks
    }
    expected_keys = set(expected_rank_by_key)
    coverage = _coverage_by_index(
        candidates,
        str(evaluation.get("question", "")),
        str(evaluation.get("question_type", "unknown")),
        answer_window,
    )

    modes = ("first_accepted", "best_primary_once", "best_primary_once_guarded")
    replays = {
        mode: replay_evaluation(
            evaluation,
            answer_window,
            use_source_set_assembly=True,
            use_source_pressure_merge=True,
            emit_source_pressure_attempt_trace=True,
            source_pressure_primary_arbitration=mode,
        )
        for mode in modes
    }
    selected_by_mode: dict[str, set[int]] = {}
    for mode, replay in replays.items():
        selected_by_mode[mode] = {
            int(rank)
            for rank in (
                (replay.get("debug") or {})
                .get("source_pressure_merge", {})
                .get("selected_ordered_original_ranks", [])[:answer_window]
            )
        }

    lost_expected: list[dict[str, Any]] = []
    gained_expected: list[dict[str, Any]] = []
    for source_key, rank_value in expected_rank_by_key.items():
        rank = int(rank_value) if isinstance(rank_value, int) else None
        first_has = rank in selected_by_mode["first_accepted"]
        best_has = rank in selected_by_mode["best_primary_once"]
        if first_has and not best_has:
            lost_expected.append(
                _candidate_feature_row(candidates, coverage, rank, expected_keys)
            )
        elif best_has and not first_has:
            gained_expected.append(
                _candidate_feature_row(candidates, coverage, rank, expected_keys)
            )

    best_added = []
    best_pressure = (replays["best_primary_once"].get("debug") or {}).get(
        "source_pressure_merge",
        {},
    )
    for swap in best_pressure.get("accepted_swap_details") or []:
        added_rank = int(swap.get("added_rank") or 0)
        row = _candidate_feature_row(candidates, coverage, added_rank, expected_keys)
        if not row.get("expected_source"):
            best_added.append(row)

    pairwise = []
    for lost in lost_expected:
        for added in best_added:
            pairwise.append(
                {
                    "lost_expected": lost,
                    "added_non_expected": added,
                    "feature_results": {
                        feature: _compare_feature(lost, added, feature)
                        for feature in FEATURES
                    },
                }
            )

    return {
        "question_id": evaluation.get("question_id"),
        "question_type": evaluation.get("question_type"),
        "replay_surface": replay_surface,
        "first_after": replays["first_accepted"]["after"],
        "best_after": replays["best_primary_once"]["after"],
        "guarded_after": replays["best_primary_once_guarded"]["after"],
        "delta_hits": int(replays["best_primary_once"]["after"]["source_hits"])
        - int(replays["first_accepted"]["after"]["source_hits"]),
        "guarded_delta_hits": int(
            replays["best_primary_once_guarded"]["after"]["source_hits"]
        )
        - int(replays["first_accepted"]["after"]["source_hits"]),
        "guarded_best_decision": (
            (replays["best_primary_once_guarded"].get("debug") or {})
            .get("source_pressure_merge", {})
            .get("guarded_best_decision", {})
        ),
        "lost_expected": lost_expected,
        "gained_expected": gained_expected,
        "best_added_non_expected": best_added,
        "pairwise_comparisons": pairwise,
    }


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    pair_count = 0
    feature_totals = {
        feature: {
            "lost_expected_beats_added": 0,
            "added_beats_lost_expected": 0,
            "tie": 0,
        }
        for feature in FEATURES
    }
    for row in rows:
        for pair in row["pairwise_comparisons"]:
            pair_count += 1
            for feature, result in pair["feature_results"].items():
                feature_totals[feature][result] += 1

    features_that_separate_all_losses = [
        feature
        for feature, totals in feature_totals.items()
        if pair_count and totals["lost_expected_beats_added"] == pair_count
    ]
    return {
        "row_count": len(rows),
        "pairwise_loss_pair_count": pair_count,
        "delta_hits_total": sum(int(row["delta_hits"]) for row in rows),
        "guarded_delta_hits_total": sum(
            int(row.get("guarded_delta_hits", 0)) for row in rows
        ),
        "feature_totals": feature_totals,
        "features_that_separate_all_losses": features_that_separate_all_losses,
        "verdict": (
            "candidate_feature_found"
            if features_that_separate_all_losses
            else "no_simple_runtime_visible_candidate_feature_separates_losses"
        ),
    }


def analyze_file(path: Path, question_ids: set[str] | None = None, answer_window: int = 10) -> dict[str, Any]:
    payload = json.loads(path.read_text())
    evaluations = payload.get("evaluations") or []
    rows = [
        analyze_evaluation(evaluation, answer_window=answer_window)
        for evaluation in evaluations
        if question_ids is None or str(evaluation.get("question_id")) in question_ids
    ]
    return {
        "input": str(path),
        "answer_window": answer_window,
        "question_ids": [row["question_id"] for row in rows],
        "rows": rows,
        "summary": summarize(rows),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="BEAM source-pressure feature discovery diagnostic.")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--question-id", action="append", default=[])
    parser.add_argument("--answer-window", type=int, default=10)
    args = parser.parse_args()

    question_ids = set(args.question_id) if args.question_id else None
    report = analyze_file(args.input, question_ids=question_ids, answer_window=args.answer_window)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True))
    print(json.dumps(report["summary"], indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
