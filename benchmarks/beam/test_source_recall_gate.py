from __future__ import annotations

import asyncio

from benchmarks.beam.run import (
    evaluate_source_recall_gate,
    process_question,
    retrieve_question_candidates,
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


class _StaticMem0:
    def __init__(self, results: list[dict]) -> None:
        self.results = results

    async def search(self, *args, **kwargs):
        return list(self.results)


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


class _SequenceAnswerer:
    def __init__(self, answers: list[str]) -> None:
        self.answers = list(answers)
        self.prompts: list[str] = []

    async def generate(self, *, system: str, user: str) -> str:
        self.prompts.append(user)
        return self.answers.pop(0)


class _FixedJudge:
    async def generate_structured(self, *args, **kwargs):
        return {"score": 1.0, "reason": "ok"}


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


def test_temporal_terminal_support_admission_moves_duration_support_into_answer_window() -> None:
    distractors = [
        {
            "memory": f"Reading-planning distractor {idx} about winter evenings.",
            "score": 1.0 - (idx * 0.01),
            "id": f"d{idx}",
            "beam_source_key": f"100K_12:d{idx}",
            "beam_source_turn_id": f"d{idx}",
            "created_at": "2024-01-01T00:00:00Z",
        }
        for idx in range(10)
    ]
    terminal_support = {
        "memory": (
            'I finished "The Poppy War" trilogy with 1,150 pages in 12 days, '
            "what's a good next series to read for my winter evenings?"
        ),
        "score": 0.1,
        "id": "terminal",
        "beam_source_key": "100K_12:154",
        "beam_source_turn_id": "154",
        "created_at": "2024-01-20T00:00:00Z",
    }
    result = asyncio.run(
        retrieve_question_candidates(
            question_data={
                "question_type": "temporal_reasoning",
                "question_text": (
                    "How many days did it take me to finish reading the trilogy "
                    "after I downloaded it?"
                ),
            },
            qi=18,
            chat_size="100K",
            conv_idx=12,
            user_id="user",
            mem0=_StaticMem0(distractors + [terminal_support]),
            cutoffs=[10],
            top_k=11,
            expected_sources=[
                {
                    "source_key": "100K_12:154",
                    "source_id": "154",
                    "snippet": "finished \"the poppy war\" trilogy with 1,150 pages in 12 days",
                }
            ],
        )
    )

    top10_keys = [
        item.get("beam_source_key")
        for item in result["retrieval"]["search_results"][:10]
    ]
    assert "100K_12:154" in top10_keys
    assert result["source_diagnostics"]["source_ranks"][0]["rank"] == 10
    assert result["retrieval"]["query_debug"]["temporal_terminal_support_admission"] == {
        "strategy": "temporal_terminal_support_admission_v1",
        "candidate_pool": "retrieval_candidates",
        "answer_cutoff": 10,
        "admitted_retrieval_rank": 11,
        "admitted_prompt_rank": 10,
        "admitted_duration_days": "12",
        "matched_anchor_tokens": ["trilogy"],
        "admitted_beam_source_key": "100K_12:154",
        "admitted_beam_source_turn_id": "154",
        "replaced_retrieval_rank": 10,
        "replaced_beam_source_key": "100K_12:d9",
        "replaced_beam_source_turn_id": "d9",
    }


def test_temporal_terminal_support_admission_does_not_fire_for_instruction_question() -> None:
    results = [
        {
            "memory": f"Reading-planning distractor {idx} about winter evenings.",
            "score": 1.0 - (idx * 0.01),
            "id": f"d{idx}",
            "beam_source_key": f"100K_12:d{idx}",
            "beam_source_turn_id": f"d{idx}",
            "created_at": "2024-01-01T00:00:00Z",
        }
        for idx in range(10)
    ] + [
        {
            "memory": 'I finished "The Poppy War" trilogy in 12 days.',
            "score": 0.1,
            "id": "terminal",
            "beam_source_key": "100K_12:154",
            "beam_source_turn_id": "154",
            "created_at": "2024-01-20T00:00:00Z",
        }
    ]

    result = asyncio.run(
        retrieve_question_candidates(
            question_data={
                "question_type": "instruction_following",
                "question_text": "Who should I invite to the book club meeting?",
            },
            qi=8,
            chat_size="100K",
            conv_idx=12,
            user_id="user",
            mem0=_StaticMem0(results),
            cutoffs=[10],
            top_k=11,
            expected_sources=[],
        )
    )

    top10_keys = [
        item.get("beam_source_key")
        for item in result["retrieval"]["search_results"][:10]
    ]
    assert "100K_12:154" not in top10_keys
    assert "query_debug" not in result["retrieval"]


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


def test_knowledge_update_scoring_runs_second_pass_arbitration() -> None:
    answerer = _SequenceAnswerer(
        [
            "ANSWER: 10 books by March 1.",
            "ANSWER: 12 books by March 1.",
        ]
    )
    result = {
        "question_id": "q10",
        "question_type": "knowledge_update",
        "question": "How many books am I aiming to read in my winter reading challenge?",
        "rubric": ["LLM response should state: 12 books by March 1"],
        "retrieval": {
            "search_results": [
                {
                    "memory": "I am aiming for 10 books by March 1.",
                    "score": 0.97,
                    "created_at": "2023-12-12T00:00:00Z",
                    "beam_source_key": "100K_12:126",
                    "beam_source_turn_id": "126",
                },
                {
                    "memory": "I extended my reading challenge goal to 12 books by March 1.",
                    "score": 0.96,
                    "created_at": "2023-12-12T00:00:00Z",
                    "beam_source_key": "100K_12:136",
                    "beam_source_turn_id": "136",
                },
                {
                    "memory": "I finished 11 books on March 10.",
                    "score": 0.98,
                    "created_at": "2024-03-15T00:00:00Z",
                    "beam_source_key": "100K_12:266",
                    "beam_source_turn_id": "266",
                },
            ]
        },
        "source_diagnostics": {
            "answer_cutoff": "top_10",
            "retrieval_root_cause": "COMPLETE_IN_ANSWER_CONTEXT",
        },
    }

    scored = asyncio.run(
        score_question_candidates(result, answerer, _FixedJudge(), [10], logger=None)
    )
    cutoff = scored["cutoff_results"]["top_10"]

    assert len(answerer.prompts) == 2
    assert "QUESTION TYPE: knowledge_update" in answerer.prompts[0]
    assert "PROPOSED ANSWER:\n10 books by March 1." in answerer.prompts[1]
    assert cutoff["generated_answer"] == "12 books by March 1."
    assert cutoff["answer_trace"]["knowledge_update_arbitration"]["initial_answer"] == (
        "10 books by March 1."
    )


def test_knowledge_update_scoring_applies_explicit_direct_update_extractor() -> None:
    answerer = _SequenceAnswerer(
        [
            "ANSWER: 10 books.",
            "ANSWER: 10 books.",
        ]
    )
    result = {
        "question_id": "q10",
        "question_type": "knowledge_update",
        "question": "How many books am I aiming to read in my winter reading challenge?",
        "rubric": ["LLM response should state: 12 books by March 1"],
        "retrieval": {
            "search_results": [
                {
                    "memory": "I am aiming for 10 books by March 1.",
                    "score": 0.97,
                    "created_at": "2023-12-12T00:00:00Z",
                    "beam_source_key": "100K_12:126",
                    "beam_source_turn_id": "126",
                },
                {
                    "memory": "I extended my reading challenge goal to 12 books by March 1.",
                    "score": 0.96,
                    "created_at": "2023-12-12T00:00:00Z",
                    "beam_source_key": "100K_12:136",
                    "beam_source_turn_id": "136",
                },
            ]
        },
        "source_diagnostics": {
            "answer_cutoff": "top_10",
            "retrieval_root_cause": "COMPLETE_IN_ANSWER_CONTEXT",
        },
    }

    scored = asyncio.run(
        score_question_candidates(result, answerer, _FixedJudge(), [10], logger=None)
    )
    cutoff = scored["cutoff_results"]["top_10"]

    assert cutoff["generated_answer"] == "12 books by March 1"
    assert cutoff["answer_trace"]["knowledge_update_direct_update_extractor"] == {
        "strategy": "explicit_update_verb_scope_matched_v2",
        "pre_extractor_answer": "10 books.",
        "postprocessed_answer": "12 books by March 1",
        "candidate_pool": "retrieval_candidates",
        "question_scope": "reading_challenge",
        "retrieval_rank": 2,
        "beam_source_key": "100K_12:136",
        "beam_source_turn_id": "136",
    }


def test_knowledge_update_extractor_rejects_cross_scope_monthly_budget_false_positive() -> None:
    # ADVERSARIAL-FP: a naive latest-budget extractor picks the April-June
    # allocation even though the question asks for the monthly budget.
    answerer = _SequenceAnswerer(
        [
            "ANSWER: $35 per month.",
            "ANSWER: $35 per month.",
        ]
    )
    result = {
        "question_id": "q11",
        "question_type": "knowledge_update",
        "question": "What is my monthly budget for books and subscriptions?",
        "rubric": ["LLM response should state: $50"],
        "retrieval": {
            "search_results": [
                {
                    "memory": (
                        "I've increased my April-June book budget to $75, "
                        "which is a bit more than my previous budgets."
                    ),
                    "score": 0.99,
                    "created_at": "2024-03-15T00:00:00Z",
                    "beam_source_key": "100K_12:304",
                    "beam_source_turn_id": "304",
                },
                {
                    "memory": (
                        "I'm looking to spend my increased January book budget "
                        "of $50 on a new series."
                    ),
                    "score": 0.50,
                    "created_at": "2024-01-20T00:00:00Z",
                    "beam_source_key": "100K_12:204",
                    "beam_source_turn_id": "204",
                },
            ]
        },
        "source_diagnostics": {
            "answer_cutoff": "top_10",
            "retrieval_root_cause": "RANKED_BELOW_ANSWER_CUTOFF",
        },
    }

    scored = asyncio.run(
        score_question_candidates(result, answerer, _FixedJudge(), [10], logger=None)
    )
    cutoff = scored["cutoff_results"]["top_10"]

    assert cutoff["generated_answer"] == "$50"
    assert cutoff["answer_trace"]["knowledge_update_direct_update_extractor"] == {
        "strategy": "explicit_update_verb_scope_matched_v2",
        "pre_extractor_answer": "$35 per month.",
        "postprocessed_answer": "$50",
        "candidate_pool": "retrieval_candidates",
        "question_scope": "monthly_budget",
        "retrieval_rank": 2,
        "beam_source_key": "100K_12:204",
        "beam_source_turn_id": "204",
    }
