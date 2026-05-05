from pathlib import Path

from benchmarks.beam.source_pressure_attribution import build_attribution


def _evaluation(question_id, source_ranks, source_pressure):
    return {
        "question_id": question_id,
        "retrieval": {
            "query_debug": {
                "source_set_assembly": {
                    "source_pressure_merge": source_pressure,
                }
            }
        },
        "source_diagnostics": {
            "source_ranks": source_ranks,
        },
    }


def test_attribution_labels_no_swap_absent_ref_as_nonblocking_variance():
    enabled = {
        "evaluations": [
            _evaluation(
                "100K_9_q3_contradiction_resolution",
                [
                    {
                        "source_key": "100K_9:174",
                        "ref_index": 1,
                        "state": "absent_from_retrieval",
                        "rank": None,
                    }
                ],
                {
                    "enabled": True,
                    "decision": "source_pressure_preserved",
                    "accepted_swaps": 0,
                    "used_gold": False,
                },
            )
        ]
    }
    comparison = {
        "evaluations": [
            _evaluation(
                "100K_9_q3_contradiction_resolution",
                [
                    {
                        "source_key": "100K_9:174",
                        "ref_index": 1,
                        "state": "present_in_answer_window",
                        "rank": 3,
                    }
                ],
                {"enabled": False},
            )
        ]
    }

    artifact = build_attribution(
        enabled,
        comparison,
        enabled_path=Path("enabled.json"),
        comparison_path=Path("disabled.json"),
    )

    assert artifact["summary"] == {
        "delta_count": 1,
        "blocking_count": 0,
        "nonblocking_count": 1,
        "label_counts": {"source_pressure_preserved_retrieval_variance": 1},
        "passed": True,
    }
    row = artifact["rows"][0]
    assert row["label"] == "source_pressure_preserved_retrieval_variance"
    assert row["blocking"] is False
    assert row["missing_ref_present_before_selection"] is False


def test_attribution_blocks_missing_source_pressure_telemetry():
    enabled = {
        "evaluations": [
            _evaluation(
                "row",
                [
                    {
                        "source_key": "100K_0:1",
                        "ref_index": 0,
                        "state": "absent_from_retrieval",
                        "rank": None,
                    }
                ],
                {},
            )
        ]
    }
    comparison = {
        "evaluations": [
            _evaluation(
                "row",
                [
                    {
                        "source_key": "100K_0:1",
                        "ref_index": 0,
                        "state": "present_in_answer_window",
                        "rank": 1,
                    }
                ],
                {"enabled": False},
            )
        ]
    }

    artifact = build_attribution(
        enabled,
        comparison,
        enabled_path=Path("enabled.json"),
        comparison_path=Path("disabled.json"),
    )

    assert artifact["summary"]["passed"] is False
    assert artifact["summary"]["blocking_count"] == 1
    assert artifact["rows"][0]["label"] == "protocol_invalid"
