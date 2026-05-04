from __future__ import annotations

import asyncio

from benchmarks.beam.run import (
    evaluate_source_recall_gate,
    process_question,
    score_question_candidates,
)


def _evaluation(
    question_id: str,
    *,
    hits: int,
    total: int,
    complete: bool,
    fallback_source_hits: int = 0,
    source_set_debug: dict | None = None,
) -> dict:
    retrieval: dict = {"search_results": []}
    if source_set_debug is not None:
        retrieval["query_debug"] = {"source_set_assembly": source_set_debug}
    return {
        "question_id": question_id,
        "question_type": "multi_session_reasoning",
        "retrieval": retrieval,
        "source_diagnostics": {
            "retrieval_root_cause": (
                "COMPLETE_IN_ANSWER_CONTEXT"
                if complete
                else "RANKED_BELOW_ANSWER_CUTOFF"
            ),
            "cutoffs": {
                "top_10": {
                    "source_hits": hits,
                    "source_total": total,
                    "complete": complete,
                    "partial": 0 < hits < total,
                    "fallback_source_hits": fallback_source_hits,
                }
            },
        },
    }


def test_source_recall_gate_passes_at_explicit_threshold() -> None:
    evaluations = [
        _evaluation(
            f"q{i}",
            hits=5,
            total=5,
            complete=True,
            source_set_debug={"strategy": "beam_source_set_assembly_v1"},
        )
        for i in range(5)
    ]

    gate = evaluate_source_recall_gate(
        evaluations,
        min_source_hits_top_10=24,
        min_complete_source_questions_top_10=5,
        max_source_set_fallbacks=0,
        require_source_set_assembly=True,
    )

    assert gate["status"] == "PASSED"
    assert gate["actuals"]["source_hits_top_10"] == 25
    assert gate["actuals"]["complete_questions_top_10"] == 5


def test_source_recall_gate_fails_below_hit_threshold() -> None:
    evaluations = [
        _evaluation(
            f"q{i}",
            hits=5 if i < 4 else 3,
            total=5,
            complete=i < 4,
            source_set_debug={"strategy": "beam_source_set_assembly_v1"},
        )
        for i in range(5)
    ]

    gate = evaluate_source_recall_gate(
        evaluations,
        min_source_hits_top_10=24,
        min_complete_source_questions_top_10=4,
        max_source_set_fallbacks=0,
        require_source_set_assembly=True,
    )

    assert gate["status"] == "FAILED"
    assert "source_hits_top_10=23 < 24" in gate["failures"]


def test_source_recall_gate_fails_missing_diagnostics() -> None:
    gate = evaluate_source_recall_gate(
        [
            {
                "question_id": "q0",
                "retrieval": {"query_debug": {"source_set_assembly": {}}},
            }
        ],
        min_source_hits_top_10=1,
        min_complete_source_questions_top_10=1,
        max_source_set_fallbacks=0,
        require_source_set_assembly=True,
    )

    assert gate["status"] == "FAILED"
    assert "top_10 source diagnostics missing" in gate["failures"]


def test_source_recall_gate_fails_unknown_source_set_debug_in_strict_mode() -> None:
    gate = evaluate_source_recall_gate(
        [_evaluation("q0", hits=1, total=1, complete=True, source_set_debug=None)],
        min_source_hits_top_10=1,
        min_complete_source_questions_top_10=1,
        max_source_set_fallbacks=0,
        require_source_set_assembly=True,
    )

    assert gate["status"] == "FAILED"
    assert gate["actuals"]["fallback_status"] == "UNKNOWN"
    assert "q0: source_set_assembly debug missing" in gate["failures"]


def test_source_recall_gate_fails_on_source_set_fallback() -> None:
    gate = evaluate_source_recall_gate(
        [
            _evaluation(
                "q0",
                hits=1,
                total=1,
                complete=True,
                source_set_debug={"fallback_reason": "NO_BUNDLE_FORMED_FALLBACK"},
            )
        ],
        min_source_hits_top_10=1,
        min_complete_source_questions_top_10=1,
        max_source_set_fallbacks=0,
        require_source_set_assembly=True,
    )

    assert gate["status"] == "FAILED"
    assert "source_set_fallbacks=1 > 0" in gate["failures"]


def test_source_recall_gate_fails_on_fallback_source_hits() -> None:
    gate = evaluate_source_recall_gate(
        [
            _evaluation(
                "q0",
                hits=1,
                total=1,
                complete=True,
                fallback_source_hits=1,
                source_set_debug={"strategy": "beam_source_set_assembly_v1"},
            )
        ],
        min_source_hits_top_10=1,
        min_complete_source_questions_top_10=1,
        max_source_set_fallbacks=0,
        require_source_set_assembly=True,
    )

    assert gate["status"] == "FAILED"
    assert gate["actuals"]["fallback_source_hits_top_10"] == 1
    assert gate["per_question"][0]["fallback_source_hits_top_10"] == 1
    assert "fallback_source_hits_top_10=1 > 0" in gate["failures"]


class _FakeMem0:
    async def search(self, *args, **kwargs):
        return [{"memory": "alpha source evidence", "score": 1.0, "id": "m1"}]


class _NoPaidAnswerer:
    async def generate(self, *args, **kwargs):
        raise AssertionError("answerer should not be called")


class _NoPaidJudge:
    async def generate_structured(self, *args, **kwargs):
        raise AssertionError("judge should not be called")


class _RecordingAnswerer:
    def __init__(self) -> None:
        self.prompts: list[str] = []

    async def generate(self, *, system: str, user: str) -> str:
        self.prompts.append(user)
        return "ANSWER: stored candidate answer"


def test_predict_only_process_question_makes_no_paid_calls() -> None:
    result = asyncio.run(
        process_question(
            question_data={
                "question_type": "multi_session_reasoning",
                "question_text": "What happened?",
                "source_chat_ids": ["turn-1"],
            },
            qi=0,
            chat_size="100K",
            conv_idx=0,
            user_id="user",
            mem0=_FakeMem0(),
            answerer=_NoPaidAnswerer(),
            judge_llm=_NoPaidJudge(),
            cutoffs=[10],
            top_k=10,
            predict_only=True,
            logger=None,
            expected_sources=[
                {
                    "source_key": "100K_0:turn-1",
                    "source_id": "turn-1",
                    "snippet": "alpha source evidence",
                }
            ],
        )
    )

    assert result["question_id"] == "100K_0_q0_multi_session_reasoning"
    assert "cutoff_results" not in result
    assert result["source_diagnostics"]["cutoffs"]["top_10"]["complete"] is True


def test_score_question_candidates_uses_stored_retrieval_surface() -> None:
    answerer = _RecordingAnswerer()
    result = {
        "question_id": "q0",
        "question_type": "multi_session_reasoning",
        "question": "What happened?",
        "rubric": [],
        "retrieval": {
            "search_results": [
                {
                    "memory": "stored sentinel candidate",
                    "score": 1.0,
                    "created_at": "2024-01-01T00:00:00Z",
                }
            ]
        },
        "source_diagnostics": {
            "answer_cutoff": "top_10",
            "retrieval_root_cause": "COMPLETE_IN_ANSWER_CONTEXT",
        },
    }

    scored = asyncio.run(
        score_question_candidates(
            result,
            answerer,
            _NoPaidJudge(),
            [10],
            logger=None,
        )
    )

    assert "stored sentinel candidate" in answerer.prompts[0]
    assert scored["cutoff_results"]["top_10"]["generated_answer"] == (
        "stored candidate answer"
    )
