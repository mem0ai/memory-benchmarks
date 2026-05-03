from __future__ import annotations

from benchmarks.beam.prompts import (
    ANSWER_GENERATION_PROMPT,
    BEAM_ANSWER_PROMPT_VERSION,
    get_beam_answer_generation_prompt,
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
    assert BEAM_ANSWER_PROMPT_VERSION == "beam_answer_generation_v2"
    assert "state that there is contradictory information" in ANSWER_GENERATION_PROMPT
    assert "do not hide a direct contradiction" in ANSWER_GENERATION_PROMPT
