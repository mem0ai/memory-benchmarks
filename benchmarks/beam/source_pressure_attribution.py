"""Attribute BEAM source-pressure all-candidate deltas.

This CLI compares a source-pressure enabled BEAM result JSON with a comparison
result JSON, then emits a durable attribution artifact for all-candidate source
coverage deltas.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any


BLOCKING_LABELS = {
    "source_pressure_swap_displacement",
    "protocol_invalid",
    "unclassified",
}


def _load_result(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def _evaluations_by_question(result: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {
        str(row.get("question_id")): row
        for row in result.get("evaluations", [])
        if row.get("question_id") is not None
    }


def _source_records(evaluation: dict[str, Any]) -> dict[tuple[str, int], dict[str, Any]]:
    diagnostics = evaluation.get("source_diagnostics") or {}
    records: dict[tuple[str, int], dict[str, Any]] = {}
    for index, record in enumerate(diagnostics.get("source_ranks") or []):
        source_key = str(record.get("source_key") or "")
        ref_index = int(record.get("ref_index", index) or 0)
        records[(source_key, ref_index)] = dict(record)
    return records


def _source_state(record: dict[str, Any] | None) -> dict[str, Any]:
    if not record:
        return {
            "state": "unknown",
            "rank": None,
            "present_all_candidates": False,
        }
    rank = record.get("rank")
    return {
        "state": str(record.get("state") or "unknown"),
        "rank": rank,
        "present_all_candidates": rank is not None,
    }


def _source_pressure_debug(evaluation: dict[str, Any]) -> dict[str, Any]:
    retrieval = evaluation.get("retrieval") or {}
    query_debug = retrieval.get("query_debug") or {}
    assembly = query_debug.get("source_set_assembly") or {}
    debug = assembly.get("source_pressure_merge") or {}
    return debug if isinstance(debug, dict) else {}


def _classify_delta(
    *,
    enabled_state: dict[str, Any],
    comparison_state: dict[str, Any],
    source_pressure: dict[str, Any],
) -> tuple[str, bool, bool | str]:
    decision = source_pressure.get("decision")
    accepted_swaps = int(source_pressure.get("accepted_swaps", 0) or 0)
    used_gold = bool(source_pressure.get("used_gold", False))
    enabled_present = bool(enabled_state["present_all_candidates"])
    comparison_present = bool(comparison_state["present_all_candidates"])

    if used_gold or not source_pressure:
        return "protocol_invalid", True, "unknown"
    if enabled_present == comparison_present:
        return "unclassified", True, "unknown"
    if enabled_present and not comparison_present:
        return "source_pressure_enabled_gain", False, True
    if enabled_state["state"] == "absent_from_retrieval":
        if decision == "source_pressure_preserved" and accepted_swaps == 0:
            return "source_pressure_preserved_retrieval_variance", False, False
        if accepted_swaps > 0:
            return "retrieval_surface_variance_with_merge", False, False
    if accepted_swaps > 0:
        return "source_pressure_swap_displacement", True, True
    return "unclassified", True, "unknown"


def build_attribution(
    enabled_result: dict[str, Any],
    comparison_result: dict[str, Any],
    *,
    enabled_path: Path,
    comparison_path: Path,
) -> dict[str, Any]:
    enabled_rows = _evaluations_by_question(enabled_result)
    comparison_rows = _evaluations_by_question(comparison_result)
    rows: list[dict[str, Any]] = []

    for question_id in sorted(set(enabled_rows) & set(comparison_rows)):
        enabled_eval = enabled_rows[question_id]
        comparison_eval = comparison_rows[question_id]
        enabled_sources = _source_records(enabled_eval)
        comparison_sources = _source_records(comparison_eval)
        source_pressure = _source_pressure_debug(enabled_eval)

        for key in sorted(set(enabled_sources) | set(comparison_sources)):
            source_key, ref_index = key
            enabled_state = _source_state(enabled_sources.get(key))
            comparison_state = _source_state(comparison_sources.get(key))
            if enabled_state["present_all_candidates"] == comparison_state[
                "present_all_candidates"
            ]:
                continue
            label, blocking, present_before = _classify_delta(
                enabled_state=enabled_state,
                comparison_state=comparison_state,
                source_pressure=source_pressure,
            )
            rows.append(
                {
                    "question_id": question_id,
                    "source_key": source_key,
                    "ref_index": ref_index,
                    "left_arm": str(enabled_path),
                    "right_arm": str(comparison_path),
                    "left_state": enabled_state["state"],
                    "left_rank": enabled_state["rank"],
                    "right_state": comparison_state["state"],
                    "right_rank": comparison_state["rank"],
                    "source_pressure_decision": source_pressure.get("decision"),
                    "accepted_swaps": int(source_pressure.get("accepted_swaps", 0) or 0),
                    "missing_ref_present_before_selection": present_before,
                    "label": label,
                    "blocking": blocking,
                    "evidence_path": f"{enabled_path}#evaluations[{question_id}]",
                }
            )

    label_counts = Counter(str(row["label"]) for row in rows)
    blocking_count = sum(1 for row in rows if row["blocking"])
    return {
        "schema_version": 1,
        "enabled_result": str(enabled_path),
        "comparison_result": str(comparison_path),
        "summary": {
            "delta_count": len(rows),
            "blocking_count": blocking_count,
            "nonblocking_count": len(rows) - blocking_count,
            "label_counts": dict(sorted(label_counts.items())),
            "passed": blocking_count == 0,
        },
        "rows": rows,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--enabled-result", required=True, type=Path)
    parser.add_argument("--comparison-result", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--pretty", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    artifact = build_attribution(
        _load_result(args.enabled_result),
        _load_result(args.comparison_result),
        enabled_path=args.enabled_result,
        comparison_path=args.comparison_result,
    )
    indent = 2 if args.pretty else None
    payload = json.dumps(artifact, indent=indent, sort_keys=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + "\n")
    print(payload)


if __name__ == "__main__":
    main()
