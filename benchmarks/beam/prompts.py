"""
BEAM Benchmark Prompt Templates
================================

Prompts for:
- Answer generation from retrieved memories
- Rubric nugget judging (LLM-as-judge, 0/0.5/1.0 scoring)
- Event ordering evaluation
"""

# ─── Question type descriptions ──────────────────────────────────

BEAM_QUESTION_TYPES = {
    "abstention": "Withholding answers when evidence is absent from the conversation",
    "contradiction_resolution": "Detecting and reconciling inconsistent statements across dialogue turns",
    "event_ordering": "Reconstructing the chronological sequence of events and developments",
    "information_extraction": "Recalling specific entities, dates, numbers, and factual details",
    "instruction_following": "Sustained adherence to user-specified constraints and formatting preferences",
    "knowledge_update": "Revising stored facts when new or corrected information appears",
    "multi_session_reasoning": "Integrating evidence scattered across non-adjacent dialogue segments",
    "preference_following": "Adapting responses to evolving user preferences and personal choices",
    "summarization": "Abstracting and compressing dialogue content into concise summaries",
    "temporal_reasoning": "Reasoning about explicit and implicit time relations, durations, and sequences",
}

BEAM_ANSWER_PROMPT_VERSION = "beam_answer_generation_v4"
BEAM_KNOWLEDGE_UPDATE_ARBITRATION_PROMPT_VERSION = (
    "beam_knowledge_update_answer_arbitration_v1"
)


# ─── Extractable prompt constants (used by EvalsManager Prompt Playground) ────

ANSWER_GENERATION_PROMPT = """You are an AI assistant with access to stored memories from prior conversations with a user.
Use these memories to answer the following question as accurately and completely as possible.

IMPORTANT RULES:
1. Scan ALL provided memories before answering — do not stop after the first relevant one.
2. If multiple memories contain relevant information, combine and cross-reference them.
3. If the memories contain contradictory information about the question, state that there is contradictory information, summarize both sides, and ask: "Which statement is correct?"
4. Use recency to resolve normal fact updates and preferences, but do not hide a direct contradiction unless the question is specifically asking for the latest/current preference or value.
5. If the memories don't contain enough information to answer, say exactly: "I don't have enough information to answer this question."
6. For temporal questions: pay attention to dates and relative time references.
7. For ordering questions: present events in chronological order.
8. For preference questions: use the most recently stated preference unless there is a direct contradiction about the preference.
9. Be specific and direct — include exact names, dates, numbers, and details from the memories.
10. Do NOT invent or assume information that isn't in the memories.
11. For update questions about a goal, target, plan, budget, deadline, or preference: use the latest direct update to that same target. Do not answer with an older target just because it appears first, and do not treat a later status report as the target unless it directly changes the target.

QUESTION: {question}

RETRIEVED MEMORIES:
{memories}

ANSWER:"""

JUDGE_PROMPT = """Evaluate whether the following LLM response demonstrates compliance with the specified RUBRIC CRITERION.

QUESTION:
{question}

LLM RESPONSE:
{response}

RUBRIC CRITERION:
{answer}

SCORING GUIDELINES:

First, determine whether the rubric criterion is a POSITIVE requirement (the response SHOULD include something) or a NEGATIVE constraint (the response SHOULD NOT include something).

**For POSITIVE requirements** (response should contain, mention, or demonstrate something):
- **1.0 (Complete Compliance)**: The required element is present, accurate, and complete. The response fully and clearly satisfies the rubric criterion.
- **0.5 (Partial Compliance)**: The required element is partially present, has minor inaccuracies, or is incomplete. The core intent is present but not fully realized.
- **0.0 (No Compliance)**: The required element is missing, incorrect, or the response is entirely off-topic / non-responsive.

**For NEGATIVE constraints** (response should NOT contain or should avoid something):
- **1.0 (Complete Compliance)**: The response is responsive to the question AND the prohibited element is absent.
- **0.5 (Partial Compliance)**: The response is responsive but contains a borderline or ambiguous reference to the prohibited element.
- **0.0 (No Compliance)**: The prohibited element is present in the response, OR the response is non-responsive (off-topic, refusal, empty).

**Compound statement handling**: If the rubric criterion contains "and" or commas connecting multiple required elements:
- All elements present and correct = 1.0
- Some (but not all) elements present and correct = 0.5
- No elements present or correct = 0.0

EVALUATION RULES:
1. **Semantic tolerance**: Paraphrases and synonyms are acceptable. The response does not need to use the exact same words as the rubric.
2. **Numeric and date equivalence**: Treat equivalent representations as identical. "$68,000" = "68k" = "sixty-eight thousand dollars". "2 years" = "24 months". Prefer normalized comparison for numbers, currencies, dates, and durations.
3. **Case / punctuation / whitespace tolerance**: Differences in capitalization, punctuation, and whitespace must be ignored when comparing content.
4. **Hedging tolerance**: Do not penalize hedging language ("I think", "probably", "it seems"), passive voice, or verbosity if the substantive content satisfies the rubric criterion.
5. **Style neutrality**: Do not penalize for tone, formatting, or length unless the rubric criterion specifically requires a particular format.
6. **Responsiveness**: If the LLM response is completely off-topic or refuses to answer, score 0.0.
7. **Independence**: Evaluate this criterion in isolation — do not consider other rubric items.
8. **Specificity matters**: Vague or generic answers that could apply to any question score lower than specific, detailed answers.

STEP-BY-STEP EVALUATION:
Follow these steps in order:
1. **Understand the Requirement**: Read the rubric criterion and classify it as a positive requirement or a negative constraint.
2. **Parse Compound Statements**: If the criterion contains multiple sub-requirements joined by "and" or commas, identify each element separately.
3. **Check Compliance**: Compare the LLM response against each element, applying the tolerance rules above (semantic, numeric, case, hedging).
4. **Assign Score**: Use the appropriate scoring table (positive or negative) and compound-statement rule to determine the score.
5. **Provide Reasoning**: Write a concise explanation referencing which elements were or were not satisfied.

Return your evaluation as a JSON object with exactly two fields:
{{"score": <0.0 or 0.5 or 1.0>, "reason": "<one concise sentence explaining your score>"}}"""


# ─── Answer generation ───────────────────────────────────────────

def get_beam_answer_generation_prompt(
    question: str,
    memories: list,
    top_k: int = None,
    question_type: str | None = None,
) -> str:
    """Build the prompt for generating an answer from retrieved memories.

    Memories are sorted chronologically (oldest first) and include timestamps.

    Args:
        question: The probing question to answer.
        memories: List of memory dicts with at least 'memory' key.
        top_k: If set, only use the top-k memories.
    """
    if top_k is not None:
        memories = memories[:top_k]

    if not memories:
        memories_text = "(No memories available)"
    else:
        # Sort chronologically by created_at (oldest first)
        def sort_key(m):
            if isinstance(m, dict):
                return m.get("created_at", "") or ""
            return ""
        sorted_mems = sorted(memories, key=sort_key)

        lines = []
        for i, mem in enumerate(sorted_mems, 1):
            text = mem.get("memory", mem) if isinstance(mem, dict) else str(mem)
            created_at = mem.get("created_at", "") if isinstance(mem, dict) else ""
            if created_at:
                # Format: "[2024-03-15] memory text"
                date_str = created_at[:10] if len(created_at) >= 10 else created_at
                lines.append(f"{i}. [{date_str}] {text}")
            else:
                lines.append(f"{i}. {text}")
        memories_text = "\n".join(lines)

    type_specific_rule = ""
    if question_type == "knowledge_update":
        type_specific_rule = (
            "\nQUESTION TYPE: knowledge_update\n"
            "For this question type, identify earlier and later statements about the same fact, "
            "goal, plan, budget, deadline, or preference. Answer with the latest direct update "
            "to that same target. If a later memory only reports progress or completion status "
            "without changing the target, do not replace the target with that status."
        )

    return f"""You are an AI assistant with access to stored memories from prior conversations with a user.
Use these memories to answer the following question as accurately and completely as possible.

IMPORTANT RULES:
1. Scan ALL provided memories before answering — do not stop after the first relevant one.
2. If multiple memories contain relevant information, combine and cross-reference them.
3. If the memories contain contradictory information about the question, state that there is contradictory information, summarize both sides, and ask: "Which statement is correct?"
4. Use recency to resolve normal fact updates and preferences, but do not hide a direct contradiction unless the question is specifically asking for the latest/current preference or value.
5. If the memories don't contain enough information to answer, say exactly: "I don't have enough information to answer this question."
6. For temporal questions: pay attention to dates and relative time references.
7. For ordering questions: present events in chronological order.
8. For preference questions: use the most recently stated preference unless there is a direct contradiction about the preference.
9. Be specific and direct — include exact names, dates, numbers, and details from the memories.
10. Do NOT invent or assume information that isn't in the memories.
11. For update questions about a goal, target, plan, budget, deadline, or preference: use the latest direct update to that same target. Do not answer with an older target just because it appears first, and do not treat a later status report as the target unless it directly changes the target.
{type_specific_rule}

QUESTION: {question}

RETRIEVED MEMORIES:
{memories_text}

ANSWER:"""


def get_beam_knowledge_update_arbitration_prompt(
    question: str,
    memories: list,
    initial_answer: str,
) -> str:
    """Build a bounded second-pass prompt for knowledge-update answers."""
    def sort_key(m):
        if isinstance(m, dict):
            created = m.get("created_at", "") or ""
            turn_id = m.get("beam_source_turn_id") or m.get("source_turn_id") or ""
            try:
                turn_order = int(str(turn_id))
            except ValueError:
                turn_order = -1
            return (created, turn_order)
        return ("", -1)

    lines = []
    for i, mem in enumerate(sorted(memories, key=sort_key), 1):
        text = mem.get("memory", mem) if isinstance(mem, dict) else str(mem)
        created_at = mem.get("created_at", "") if isinstance(mem, dict) else ""
        source_key = mem.get("beam_source_key", "") if isinstance(mem, dict) else ""
        date_str = created_at[:10] if created_at else "unknown-date"
        source_label = f" {source_key}" if source_key else ""
        lines.append(f"{i}. [{date_str}{source_label}] {text}")
    memories_text = "\n".join(lines) if lines else "(No memories available)"

    return f"""You are checking a proposed answer to a knowledge-update question.
Use only the memories below. Your job is to catch stale answers.

QUESTION:
{question}

PROPOSED ANSWER:
{initial_answer}

MEMORIES IN CHRONOLOGICAL ORDER:
{memories_text}

ARBITRATION RULES:
1. If the same goal, target, plan, budget, deadline, or preference appears with earlier and later direct values, answer with the latest direct value for that same target.
2. A later progress, completion, or status report does not replace the target unless it directly changes the target.
3. If the proposed answer uses an older direct value and a later direct update exists, replace it with the later direct update.
4. If the proposed answer already matches the latest direct update, repeat it.
5. Return only the final answer, with no explanation.

ANSWER:"""


# ─── Rubric nugget judge (ported from BEAM's unified_llm_judge_base_prompt) ──

BEAM_JUDGE_SYSTEM_PROMPT = (
    "You are an expert evaluator assessing whether an AI assistant's response satisfies "
    "specific rubric criteria. You must be objective, fair, and consistent. "
    "Return ONLY valid JSON with the exact format requested."
)


def get_beam_nugget_judge_prompt(question: str, nugget: str, llm_response: str) -> str:
    """Build the prompt for judging a single rubric nugget.

    This follows BEAM's unified_llm_judge_base_prompt methodology.
    Each nugget is evaluated independently on a 3-point scale.

    Args:
        question: The probing question that was asked.
        nugget: The rubric criterion (nugget description) to evaluate.
        llm_response: The LLM's generated answer to evaluate.

    Returns JSON format:
        {"score": 0.0|0.5|1.0, "reason": "one-sentence explanation"}
    """
    return f"""Evaluate whether the following LLM response demonstrates compliance with the specified RUBRIC CRITERION.

QUESTION:
{question}

LLM RESPONSE:
{llm_response}

RUBRIC CRITERION:
{nugget}

SCORING GUIDELINES:

First, determine whether the rubric criterion is a POSITIVE requirement (the response SHOULD include something) or a NEGATIVE constraint (the response SHOULD NOT include something).

**For POSITIVE requirements** (response should contain, mention, or demonstrate something):
- **1.0 (Complete Compliance)**: The required element is present, accurate, and complete. The response fully and clearly satisfies the rubric criterion.
- **0.5 (Partial Compliance)**: The required element is partially present, has minor inaccuracies, or is incomplete. The core intent is present but not fully realized.
- **0.0 (No Compliance)**: The required element is missing, incorrect, or the response is entirely off-topic / non-responsive.

**For NEGATIVE constraints** (response should NOT contain or should avoid something):
- **1.0 (Complete Compliance)**: The response is responsive to the question AND the prohibited element is absent.
- **0.5 (Partial Compliance)**: The response is responsive but contains a borderline or ambiguous reference to the prohibited element.
- **0.0 (No Compliance)**: The prohibited element is present in the response, OR the response is non-responsive (off-topic, refusal, empty).

**Compound statement handling**: If the rubric criterion contains "and" or commas connecting multiple required elements:
- All elements present and correct = 1.0
- Some (but not all) elements present and correct = 0.5
- No elements present or correct = 0.0

EVALUATION RULES:
1. **Semantic tolerance**: Paraphrases and synonyms are acceptable. The response does not need to use the exact same words as the rubric.
2. **Numeric and date equivalence**: Treat equivalent representations as identical. "$68,000" = "68k" = "sixty-eight thousand dollars". "2 years" = "24 months". Prefer normalized comparison for numbers, currencies, dates, and durations.
3. **Case / punctuation / whitespace tolerance**: Differences in capitalization, punctuation, and whitespace must be ignored when comparing content.
4. **Hedging tolerance**: Do not penalize hedging language ("I think", "probably", "it seems"), passive voice, or verbosity if the substantive content satisfies the rubric criterion.
5. **Style neutrality**: Do not penalize for tone, formatting, or length unless the rubric criterion specifically requires a particular format.
6. **Responsiveness**: If the LLM response is completely off-topic or refuses to answer, score 0.0 for all criteria.
7. **Independence**: Evaluate this criterion in isolation — do not consider other rubric items.
8. **Specificity matters**: Vague or generic answers that could apply to any question score lower than specific, detailed answers.

STEP-BY-STEP EVALUATION:
Follow these steps in order:
1. **Understand the Requirement**: Read the rubric criterion and classify it as a positive requirement or a negative constraint.
2. **Parse Compound Statements**: If the criterion contains multiple sub-requirements joined by "and" or commas, identify each element separately.
3. **Check Compliance**: Compare the LLM response against each element, applying the tolerance rules above (semantic, numeric, case, hedging).
4. **Assign Score**: Use the appropriate scoring table (positive or negative) and compound-statement rule to determine the score.
5. **Provide Reasoning**: Write a concise explanation referencing which elements were or were not satisfied.

Return your evaluation as a JSON object with exactly two fields:
{{"score": <0.0 or 0.5 or 1.0>, "reason": "<one concise sentence explaining your score>"}}"""


# ─── Event ordering evaluation ───────────────────────────────────

def get_beam_fact_extraction_prompt(response: str) -> str:
    """Extract ordered facts/events from a response for Kendall tau-b computation.

    Returns a JSON list of event strings in the order they appear in the response.
    """
    return f"""Extract all distinct events or facts mentioned in the following response,
in the exact order they are presented. Return ONLY a JSON array of short event descriptions.

RESPONSE:
{response}

Return format: ["event 1 description", "event 2 description", ...]"""


def get_beam_event_alignment_prompt(extracted_event: str, rubric_events: list) -> str:
    """Align an extracted event to the closest rubric event (for Kendall tau-b).

    Returns the index (0-based) of the best matching rubric event, or -1 if no match.
    """
    events_list = "\n".join(f"{i}. {e}" for i, e in enumerate(rubric_events))
    return f"""Given the following extracted event from an LLM response, determine which
reference event it best corresponds to. Return ONLY a JSON object.

EXTRACTED EVENT:
{extracted_event}

REFERENCE EVENTS:
{events_list}

If the extracted event matches one of the reference events (even approximately or paraphrased),
return the 0-based index. If it doesn't match any, return -1.

Return format: {{"index": <integer>, "reason": "<brief explanation>"}}"""
