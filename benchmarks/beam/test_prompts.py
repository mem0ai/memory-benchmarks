from __future__ import annotations

from benchmarks.beam.prompts import (
    ANSWER_GENERATION_PROMPT,
    BEAM_ANSWER_PROMPT_VERSION,
    BEAM_KNOWLEDGE_UPDATE_ARBITRATION_PROMPT_VERSION,
    get_beam_answer_generation_prompt,
    get_beam_knowledge_update_arbitration_prompt,
)


def test_answer_prompt_surfaces_direct_contradictions() -> None:
    prompt = get_beam_answer_generation_prompt(
        "Have I ever worked on triangle classification problems before?",
        [
            {
                "memory": "I recently completed 15 triangle classification problems.",
                "created_at": "2024-03-03T00:00:00+00:00",
            },
            {
                "memory": "I have never attempted any triangle classification problems before.",
                "created_at": "2024-03-03T00:00:00+00:00",
            },
        ],
    )

    assert "state that there is contradictory information" in prompt
    assert "summarize both sides" in prompt
    assert 'ask: "Which statement is correct?"' in prompt
    assert "do not hide a direct contradiction" in prompt


def test_extractable_answer_prompt_matches_live_contradiction_contract() -> None:
    assert BEAM_ANSWER_PROMPT_VERSION == "beam_answer_generation_v4"
    assert "state that there is contradictory information" in ANSWER_GENERATION_PROMPT
    assert "do not hide a direct contradiction" in ANSWER_GENERATION_PROMPT


def test_knowledge_update_prompt_prefers_latest_direct_target_update() -> None:
    prompt = get_beam_answer_generation_prompt(
        "How many books am I aiming to read in my winter reading challenge?",
        [
            {
                "memory": (
                    "I've joined a 2024 winter reading challenge on Goodreads "
                    "aiming for 10 books by March 1."
                ),
                "created_at": "2023-12-12T00:00:00+00:00",
            },
            {
                "memory": (
                    "I extended my reading challenge goal to 12 books by March 1."
                ),
                "created_at": "2023-12-16T00:00:00+00:00",
            },
            {
                "memory": (
                    "I just surpassed my Goodreads winter challenge by finishing "
                    "11 books on March 10."
                ),
                "created_at": "2024-03-15T00:00:00+00:00",
            },
        ],
        question_type="knowledge_update",
    )

    assert "QUESTION TYPE: knowledge_update" in prompt
    assert "latest direct update to that same target" in prompt
    assert "do not replace the target with that status" in prompt


def test_knowledge_update_arbitration_prompt_catches_stale_answers() -> None:
    prompt = get_beam_knowledge_update_arbitration_prompt(
        "How many books am I aiming to read in my winter reading challenge?",
        [
            {
                "memory": "I am aiming for 10 books by March 1.",
                "created_at": "2023-12-12T00:00:00+00:00",
                "beam_source_key": "100K_12:126",
                "beam_source_turn_id": "126",
            },
            {
                "memory": "I extended my reading challenge goal to 12 books by March 1.",
                "created_at": "2023-12-12T00:00:00+00:00",
                "beam_source_key": "100K_12:136",
                "beam_source_turn_id": "136",
            },
            {
                "memory": "I finished 11 books on March 10.",
                "created_at": "2024-03-15T00:00:00+00:00",
                "beam_source_key": "100K_12:266",
                "beam_source_turn_id": "266",
            },
        ],
        "10 books by March 1.",
    )

    assert BEAM_KNOWLEDGE_UPDATE_ARBITRATION_PROMPT_VERSION.endswith("_v1")
    assert "PROPOSED ANSWER:\n10 books by March 1." in prompt
    assert "replace it with the later direct update" in prompt
    assert "100K_12:136" in prompt
