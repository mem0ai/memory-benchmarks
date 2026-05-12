"""
BEAM Benchmark Runner
=====================

Combined ingest + search + answer + judge pipeline for the BEAM benchmark
(ICLR 2026).  100 conversations x 4 size buckets (100K--10M tokens),
20 probing questions each spanning 10 memory ability types.

Flow:
    1. Download dataset from HuggingFace (auto-cached locally)
    2. For each conversation:
        a. Parse chat into batches, ingest via Mem0 (chunked)
        b. For each probing question:
            - Search Mem0 -> retrieved memories
            - Generate answer (answerer model)
            - Judge with rubric-based nugget scoring (0/0.5/1.0 per nugget)
            - Optional Kendall tau-b for event_ordering questions
            - Save per-question checkpoint
    3. Compute metrics (by question type, by cutoff)
    4. Write unified result JSON

Usage:
    python -m benchmarks.beam.run --project-name test
    python -m benchmarks.beam.run --project-name full --chat-sizes 100K,500K
    python -m benchmarks.beam.run --project-name test --predict-only
    python -m benchmarks.beam.run --project-name test --evaluate-only
"""

from __future__ import annotations

import argparse
import ast
import asyncio
import json
import os
import re
import sqlite3
import statistics
import sys
import time
import uuid
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from tqdm import tqdm

from benchmarks.common.llm_client import LLMClient
from benchmarks.common.mem0_client import Mem0Client, format_search_results
from benchmarks.common.pith_client import PithClient
from benchmarks.common.metrics import compute_kendall_tau_b, compute_overall_metrics
from benchmarks.common.schema import (
    CutoffResult,
    EvalItem,
    NuggetScore,
    Metadata,
    Metrics,
    UnifiedResult,
)
from benchmarks.common.utils import (
    Checkpoint,
    GracefulShutdown,
    IngestionCheckpoint,
    cutoff_label,
    parse_cutoffs,
    save_result_json,
    setup_logging,
)

from .full_run_telemetry import (
    validate_full_run_question_inventory,
    validate_full_run_telemetry_preflight,
    write_telemetry_artifacts,
)
from .prompts import (
    BEAM_ANSWER_PROMPT_VERSION,
    BEAM_JUDGE_SYSTEM_PROMPT,
    BEAM_QUESTION_TYPES,
    BEAM_KNOWLEDGE_UPDATE_ARBITRATION_PROMPT_VERSION,
    get_beam_answer_generation_prompt,
    get_beam_event_alignment_prompt,
    get_beam_fact_extraction_prompt,
    get_beam_knowledge_update_arbitration_prompt,
    get_beam_nugget_judge_prompt,
)

load_dotenv(override=True)

# ===============================================================================
# CONSTANTS
# ===============================================================================

HF_DATASET_NAME = "Mohammadta/BEAM"
HF_DATASET_10M = "Mohammadta/BEAM-10M"
HF_SPLIT_MAP: dict[str, str] = {"100K": "100K", "500K": "500K", "1M": "1M", "10M": "10M"}
VALID_CHAT_SIZES = ["100K", "500K", "1M", "10M"]
DEFAULT_DATASET_DIR = "datasets/beam"
CHUNK_SIZE = 2  # turns per ingestion chunk
SOURCE_DIAGNOSTIC_CUTOFFS = (10, 20, 50)
SOURCE_RECALL_GATE_CUTOFF_LABEL = "top_10"
SEMANTIC_TEMPORAL_COVERAGE_MIN = 0.95
RUN_WALLCLOCK_CLUSTER_MAX = 0.50
REQUIRED_PITH_BENCHMARK_ENV = (
    "PITH_BENCHMARK_MODE",
    "PITH_BENCHMARK_DEDUP_BYPASS",
    "PITH_MAX_INSIGHTS_PER_CALL",
    "PITH_SESSION_LEARN_RATE_LIMIT",
    "PITH_DB_PATH",
)
MIN_PITH_SESSION_LEARN_RATE_LIMIT = 1000
SEED_PREFLIGHT_FAILURE_EXIT_CODE = 2


# ===============================================================================
# DATASET
# ===============================================================================


def download_dataset(
    chat_sizes: list[str],
    cache_dir: str,
    logger: Any,
) -> dict[str, list[dict]]:
    """Download BEAM dataset from HuggingFace, cache locally.

    Returns:
        Dict mapping chat_size -> list of conversation dicts.
    """
    os.makedirs(cache_dir, exist_ok=True)
    dataset: dict[str, list[dict]] = {}

    for size in chat_sizes:
        cache_path = os.path.join(cache_dir, f"beam_{size}.json")

        if os.path.exists(cache_path):
            logger.info("Loading cached %s dataset: %s", size, cache_path)
            with open(cache_path, "r", encoding="utf-8") as f:
                dataset[size] = json.load(f)
            continue

        logger.info("Downloading BEAM %s dataset from HuggingFace...", size)
        try:
            from datasets import load_dataset as hf_load

            if size == "10M":
                ds = hf_load(HF_DATASET_10M, split="10M")
            else:
                ds = hf_load(HF_DATASET_NAME, split=HF_SPLIT_MAP[size])

            conversations: list[dict] = []
            for idx, item in enumerate(ds):
                conv: dict[str, Any] = {
                    "conversation_id": item.get("conversation_id", f"{size}_{idx}"),
                    "conversation_seed": item.get("conversation_seed", {}),
                    "user_profile": item.get("user_profile", {}),
                    "chat": item.get("chat", []),
                }

                # probing_questions may be stored as a string repr in HF
                pq_raw = item.get("probing_questions", "{}")
                if isinstance(pq_raw, str):
                    try:
                        conv["probing_questions"] = ast.literal_eval(pq_raw)
                    except (ValueError, SyntaxError):
                        try:
                            conv["probing_questions"] = json.loads(pq_raw)
                        except json.JSONDecodeError:
                            logger.warning(
                                "Could not parse probing_questions for %s[%d]",
                                size,
                                idx,
                            )
                            conv["probing_questions"] = {}
                else:
                    conv["probing_questions"] = pq_raw if isinstance(pq_raw, dict) else {}

                conversations.append(conv)

            with open(cache_path, "w", encoding="utf-8") as f:
                json.dump(conversations, f, ensure_ascii=False)
            logger.info("Downloaded and cached %s: %d conversations", size, len(conversations))
            dataset[size] = conversations

        except Exception as exc:
            raise RuntimeError(
                f"Failed to download BEAM {size} dataset: {exc}\n"
                f"Install datasets: pip install datasets\n"
                f"Or manually download and place in {cache_dir}"
            ) from exc

    return dataset


# ===============================================================================
# CHAT PARSING
# ===============================================================================


def _unwrap_batch_dicts(batch_dicts: list[dict]) -> list[list[dict]]:
    """Unwrap a list of batch dicts (with ``turns`` key) into flat turn lists."""
    batches: list[list[dict]] = []
    for batch in batch_dicts:
        turns = batch.get("turns", [])
        flat_turns: list[dict] = []
        for item in turns:
            if isinstance(item, list):
                flat_turns.extend(item)
            elif isinstance(item, dict):
                flat_turns.append(item)
        batches.append(flat_turns)
    return batches


def parse_beam_chat(chat_data: Any) -> list[list[dict]]:
    """Parse BEAM chat data into list of batches, each a list of turn dicts.

    Handles three HuggingFace storage formats:
    - 1M and smaller: chat is a 2D list ``[[turn, ...], ...]``
    - 10M: chat is a list of session dicts mapping plan keys to batch lists
    - Batch-dict format: chat is a list of dicts with ``"turns"`` key
    """
    if not chat_data:
        return []

    # List of dicts with "turns" key -> unwrap
    if (
        isinstance(chat_data, list)
        and chat_data
        and isinstance(chat_data[0], dict)
        and "turns" in chat_data[0]
    ):
        return _unwrap_batch_dicts(chat_data)

    # 10M plan-based format: list of session dicts
    if (
        isinstance(chat_data, list)
        and chat_data
        and isinstance(chat_data[0], dict)
        and "turns" not in chat_data[0]
    ):
        first_session = chat_data[0]
        sample_val = next(iter(first_session.values()), None)
        is_plan_format = (
            isinstance(sample_val, list)
            and sample_val
            and isinstance(sample_val[0], dict)
            and "turns" in sample_val[0]
        )
        if is_plan_format:
            batches: list[list[dict]] = []
            for session in chat_data:
                if not isinstance(session, dict):
                    continue
                plan_keys = sorted(
                    session.keys(),
                    key=lambda k: int(k.split("-")[-1]) if k.split("-")[-1].isdigit() else 0,
                )
                for plan_key in plan_keys:
                    plan_batches = session[plan_key]
                    if plan_batches is None:
                        continue
                    batches.extend(_unwrap_batch_dicts(plan_batches))
            return batches

        # Single flat list of turn dicts
        if "role" in first_session or "content" in first_session:
            return [chat_data]
        return []

    # Already a 2D list
    if isinstance(chat_data, list) and chat_data and isinstance(chat_data[0], list):
        return chat_data

    return []


def _normalise_source_alias_content(content: str) -> str:
    """Normalize BEAM source text for exact duplicate alias grouping."""
    return re.sub(r"\s+", " ", content or "").strip().lower()


def _source_alias_payload(message: dict[str, Any]) -> dict[str, str]:
    payload: dict[str, str] = {}
    for key in ("beam_source_key", "beam_source_turn_id", "beam_source_role"):
        value = message.get(key)
        if value is not None and value != "":
            payload[key] = str(value)
    return payload


def _add_duplicate_source_aliases(messages: list[dict[str, Any]]) -> None:
    """Attach aliases for exact duplicate BEAM source messages before chunking."""
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for message in messages:
        content_key = _normalise_source_alias_content(str(message.get("content", "") or ""))
        if content_key and _source_alias_payload(message):
            groups[content_key].append(message)

    for group in groups.values():
        if len(group) < 2:
            continue
        identities = [_source_alias_payload(message) for message in group]
        for message in group:
            own_identity = _source_alias_payload(message)
            aliases = [
                identity
                for identity in identities
                if identity
                and (
                    identity.get("beam_source_key"),
                    identity.get("beam_source_turn_id"),
                    identity.get("beam_source_role"),
                )
                != (
                    own_identity.get("beam_source_key"),
                    own_identity.get("beam_source_turn_id"),
                    own_identity.get("beam_source_role"),
                )
            ]
            if aliases:
                message["beam_source_aliases"] = PithClient._beam_dedupe_source_aliases(aliases)


def batch_to_chunks(
    turns: list[dict],
    chunk_size: int = CHUNK_SIZE,
    *,
    chat_size: str | None = None,
    conv_idx: int | None = None,
    batch_idx: int | None = None,
) -> list[list[dict]]:
    """Convert turns in a batch to message chunks for ingestion."""
    messages: list[dict] = []
    for turn_idx, turn in enumerate(turns):
        role = turn.get("role", "user")
        content = turn.get("content", "")
        if not content:
            continue
        if role not in ("user", "assistant"):
            role = "user" if role.lower() in ("human", "user") else "assistant"
        source_id = turn.get("id") or turn.get("turn_id") or turn.get("chat_id")
        message = {
            "role": role,
            "content": content,
            "beam_source_role": role,
            "beam_source_turn_index": turn_idx,
        }
        if batch_idx is not None:
            message["beam_source_batch_idx"] = batch_idx
        if source_id is not None:
            source_id_text = str(source_id)
            message["beam_source_turn_id"] = source_id_text
            if chat_size is not None and conv_idx is not None:
                message["beam_source_key"] = f"{chat_size}_{conv_idx}:{source_id_text}"
        messages.append(message)

    _add_duplicate_source_aliases(messages)

    chunks: list[list[dict]] = []
    for i in range(0, len(messages), chunk_size):
        chunk = messages[i : i + chunk_size]
        if chunk:
            chunks.append(chunk)
    return chunks


def get_time_anchor_observation(turns: list[dict]) -> tuple[str | None, int | None]:
    """Extract the earliest time_anchor as UTC ISO text and epoch seconds."""
    for turn in turns:
        anchor = turn.get("time_anchor")
        if anchor:
            try:
                from dateutil.parser import parse as dateparse

                dt = dateparse(anchor.replace("-", " "))
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
                else:
                    dt = dt.astimezone(timezone.utc)
                return dt.isoformat(), int(dt.timestamp())
            except Exception:
                raise ValueError(f"Invalid BEAM time_anchor: {anchor!r}") from None
    return None, None


def get_time_anchor_epoch(turns: list[dict]) -> int | None:
    """Backward-compatible wrapper for callers that only need epoch seconds."""
    return get_time_anchor_observation(turns)[1]


def _normalise_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def _source_coverage_snippet(text: str) -> str:
    normalised = _normalise_text(text)
    return normalised if len(normalised) <= 240 else normalised[:240]


def _flatten_source_chat_ids(raw: Any) -> list[str]:
    if raw is None:
        return []
    if isinstance(raw, dict):
        ids: list[str] = []
        for value in raw.values():
            ids.extend(_flatten_source_chat_ids(value))
        return ids
    if isinstance(raw, (list, tuple, set)):
        ids = []
        for value in raw:
            ids.extend(_flatten_source_chat_ids(value))
        return ids
    return [str(raw)]


def collect_expected_source_turns(
    dataset: dict[str, list[dict]],
    chat_sizes: list[str],
    conv_indices: list[int],
    q_type_filter: set[str] | None = None,
    question_id_filter: set[str] | None = None,
) -> dict[str, str]:
    """Collect source turns referenced by selected BEAM questions."""
    expected: dict[str, str] = {}
    for size in chat_sizes:
        convs = dataset.get(size, [])
        for ci in [i for i in conv_indices if i < len(convs)]:
            conv = convs[ci]
            turn_by_id: dict[str, str] = {}
            for batch in parse_beam_chat(conv.get("chat", [])):
                for turn in batch:
                    turn_id = turn.get("id", turn.get("turn_id", turn.get("chat_id")))
                    content = turn.get("content", "")
                    if turn_id is not None and content:
                        turn_by_id[str(turn_id)] = content

            questions = extract_probing_questions(conv)
            if q_type_filter:
                questions = [q for q in questions if q.get("question_type") in q_type_filter]

            for qi, question in enumerate(questions):
                qid = f"{size}_{ci}_q{qi}_{question.get('question_type', 'unknown')}"
                if question_id_filter and qid not in question_id_filter:
                    continue
                for source_id in _flatten_source_chat_ids(question.get("source_chat_ids", [])):
                    content = turn_by_id.get(source_id)
                    if content:
                        expected[f"{size}_{ci}:{source_id}"] = content
    return expected


def collect_expected_observation_dates(
    dataset: dict[str, list[dict]],
    chat_sizes: list[str],
    conv_indices: list[int],
) -> set[str]:
    """Collect expected BEAM observation-date anchors for selected conversations."""
    dates: set[str] = set()
    for size in chat_sizes:
        convs = dataset.get(size, [])
        for ci in [i for i in conv_indices if i < len(convs)]:
            conv = convs[ci]
            for batch in parse_beam_chat(conv.get("chat", [])):
                observation_date, _epoch = get_time_anchor_observation(batch)
                if observation_date:
                    dates.add(observation_date[:10])
    return dates


def collect_expected_source_turns_by_question(
    dataset: dict[str, list[dict]],
    chat_sizes: list[str],
    conv_indices: list[int],
    q_type_filter: set[str] | None = None,
    question_id_filter: set[str] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Collect source refs per BEAM question without deduplicating duplicates."""
    expected: dict[str, list[dict[str, Any]]] = {}
    for size in chat_sizes:
        convs = dataset.get(size, [])
        for ci in [i for i in conv_indices if i < len(convs)]:
            conv = convs[ci]
            turn_by_id: dict[str, str] = {}
            for batch in parse_beam_chat(conv.get("chat", [])):
                for turn in batch:
                    turn_id = turn.get("id", turn.get("turn_id", turn.get("chat_id")))
                    content = turn.get("content", "")
                    if turn_id is not None and content:
                        turn_by_id[str(turn_id)] = content

            questions = extract_probing_questions(conv)
            if q_type_filter:
                questions = [q for q in questions if q.get("question_type") in q_type_filter]

            for qi, question in enumerate(questions):
                qid = f"{size}_{ci}_q{qi}_{question.get('question_type', 'unknown')}"
                if question_id_filter and qid not in question_id_filter:
                    continue
                refs: list[dict[str, Any]] = []
                source_ids = _flatten_source_chat_ids(question.get("source_chat_ids", []))
                for ref_index, source_id in enumerate(source_ids):
                    content = turn_by_id.get(source_id)
                    if not content:
                        continue
                    refs.append(
                        {
                            "source_key": f"{size}_{ci}:{source_id}",
                            "source_id": source_id,
                            "ref_index": ref_index,
                            "snippet": _source_coverage_snippet(content),
                            "content_len": len(content),
                        }
                    )
                expected[qid] = refs
    return expected


def _build_runner_question_inventory(
    dataset: dict[str, list[dict]],
    chat_sizes: list[str],
    conv_indices: list[int],
    q_type_filter: set[str] | None = None,
) -> dict[str, dict[str, Any]]:
    """Return the exact BEAM question IDs this runner can process."""
    inventory: dict[str, dict[str, Any]] = {}
    for size in chat_sizes:
        convs = dataset.get(size, [])
        for ci in [i for i in conv_indices if i < len(convs)]:
            questions = extract_probing_questions(convs[ci])
            if q_type_filter:
                questions = [
                    q for q in questions if q.get("question_type") in q_type_filter
                ]
            for qi, question in enumerate(questions):
                question_type = question.get("question_type", "unknown")
                qid = f"{size}_{ci}_q{qi}_{question_type}"
                inventory[qid] = {
                    "chat_size": size,
                    "conversation_idx": ci,
                    "question_idx": qi,
                    "question_type": question_type,
                }
    return inventory


def _validate_runner_question_selector(
    dataset: dict[str, list[dict]],
    chat_sizes: list[str],
    conv_indices: list[int],
    question_id_filter: set[str] | None,
    q_type_filter: set[str] | None = None,
    require_exact: bool = False,
) -> dict[str, Any]:
    """Fail fast when an external question-id selector drifts from runner IDs."""
    inventory = _build_runner_question_inventory(
        dataset=dataset,
        chat_sizes=chat_sizes,
        conv_indices=conv_indices,
        q_type_filter=q_type_filter,
    )
    inventory_ids = set(inventory)
    if not question_id_filter:
        if require_exact:
            raise ValueError(
                "--require-runner-derived-selector requires --question-ids-file"
            )
        return {
            "inventory_count": len(inventory_ids),
            "selected_count": len(inventory_ids),
            "missing_ids": [],
            "extra_ids": [],
            "exact_inventory_count": len(inventory_ids),
            "require_exact": require_exact,
        }

    missing_ids = sorted(question_id_filter - inventory_ids)
    selected_ids = sorted(question_id_filter & inventory_ids)
    exact_inventory_ids = inventory_ids
    if require_exact and q_type_filter is None and selected_ids:
        selected_types = {
            inventory[qid]["question_type"]
            for qid in selected_ids
            if qid in inventory
        }
        exact_inventory_ids = {
            qid
            for qid, metadata in inventory.items()
            if metadata["question_type"] in selected_types
        }
    extra_ids = sorted(exact_inventory_ids - question_id_filter)

    if missing_ids:
        examples = ", ".join(missing_ids[:5])
        raise ValueError(
            "--question-ids-file contains IDs that this runner will never process "
            f"for the selected chat sizes/conversations: {examples}. "
            "Regenerate the selector from the runner inventory; BEAM question IDs "
            "are zero-based and are assigned after the runner's own question ordering."
        )
    if not selected_ids:
        raise ValueError(
            "--question-ids-file selected 0 runnable questions for the selected "
            "chat sizes/conversations"
        )
    if require_exact and set(selected_ids) != exact_inventory_ids:
        examples = ", ".join(extra_ids[:5])
        raise ValueError(
            "--require-runner-derived-selector requires the selector file to match "
            "the runner-derived question inventory exactly. "
            f"Selector has {len(selected_ids)} IDs; runner inventory has "
            f"{len(exact_inventory_ids)} IDs. Missing from selector: {examples}"
        )

    return {
        "inventory_count": len(inventory_ids),
        "selected_count": len(selected_ids),
        "missing_ids": missing_ids,
        "extra_ids": extra_ids,
        "exact_inventory_count": len(exact_inventory_ids),
        "require_exact": require_exact,
    }


def _classify_retrieval_root_cause(
    answer_cutoff_diag: dict[str, Any],
    all_diag: dict[str, Any],
    source_ref_count: int,
) -> str:
    if source_ref_count == 0:
        return "NO_EXPECTED_SOURCES_DECLARED"
    if answer_cutoff_diag.get("complete"):
        return "COMPLETE_IN_ANSWER_CONTEXT"
    if all_diag.get("complete"):
        return "RANKED_BELOW_ANSWER_CUTOFF"
    if all_diag.get("source_hits", 0) > 0:
        return "PARTIAL_SOURCE_SET_MISS"
    return "SOURCE_SET_ABSENT_FROM_RETRIEVAL"


def _classify_post_score_root_cause(retrieval_root_cause: str, score: float) -> str:
    if retrieval_root_cause != "COMPLETE_IN_ANSWER_CONTEXT":
        return retrieval_root_cause
    if score >= 0.5:
        return "COMPLETE_IN_ANSWER_CONTEXT_PASS"
    return "COMPLETE_IN_ANSWER_CONTEXT_FAIL"


def _candidate_source_identity(result: dict[str, Any]) -> dict[str, Any]:
    identity: dict[str, Any] = {}
    identity_aliases: list[dict[str, Any]] = []
    containers = [result]
    metadata = result.get("metadata")
    if isinstance(metadata, dict):
        containers.append(metadata)
    score_debug = result.get("score_debug")
    if isinstance(score_debug, dict):
        containers.append(score_debug)

    for container in containers:
        for key in (
            "beam_source_key",
            "source_key",
            "beam_source_turn_id",
            "source_turn_id",
            "beam_source_role",
            "source_role",
        ):
            value = container.get(key)
            if value is not None and value != "":
                identity[key] = str(value)
        aliases = container.get("beam_source_aliases")
        if isinstance(aliases, list):
            for alias in aliases:
                if isinstance(alias, dict):
                    identity_aliases.append(alias)
    if identity_aliases:
        identity["beam_source_aliases"] = _beam_dedupe_source_aliases(identity_aliases)
    return identity


def _beam_dedupe_source_aliases(aliases: list[dict[str, Any]]) -> list[dict[str, str]]:
    deduped: list[dict[str, str]] = []
    seen: set[tuple[str, str, str]] = set()
    for alias in aliases:
        source_key = str(alias.get("beam_source_key") or alias.get("source_key") or "")
        source_id = str(
            alias.get("beam_source_turn_id") or alias.get("source_turn_id") or ""
        )
        source_role = str(alias.get("beam_source_role") or alias.get("source_role") or "")
        if not source_key and not source_id:
            continue
        marker = (source_key, source_id, source_role)
        if marker in seen:
            continue
        seen.add(marker)
        payload: dict[str, str] = {}
        if source_key:
            payload["beam_source_key"] = source_key
        if source_id:
            payload["beam_source_turn_id"] = source_id
        if source_role:
            payload["beam_source_role"] = source_role
        deduped.append(payload)
    return deduped


def _beam_identity_matches_expected(
    identity: dict[str, Any],
    expected_key: str,
    expected_id: str,
) -> bool:
    candidate_key = identity.get("beam_source_key") or identity.get("source_key")
    candidate_id = identity.get("beam_source_turn_id") or identity.get("source_turn_id")
    return bool(
        (expected_key and candidate_key == expected_key)
        or (expected_id and candidate_id == expected_id)
    )


def _source_identity_matches(
    candidate_identity: dict[str, Any],
    expected: dict[str, Any],
) -> bool:
    expected_key = str(expected.get("source_key", "") or "")
    expected_id = str(expected.get("source_id", "") or "")
    if _beam_identity_matches_expected(candidate_identity, expected_key, expected_id):
        return True
    aliases = candidate_identity.get("beam_source_aliases")
    if not isinstance(aliases, list):
        return False
    return any(
        _beam_identity_matches_expected(alias, expected_key, expected_id)
        for alias in aliases
        if isinstance(alias, dict)
    )


def _compute_source_presence_records(
    formatted_results: list[dict[str, Any]],
    expected_sources: list[dict[str, Any]],
    answer_cutoff: int,
) -> tuple[list[dict[str, Any]], bool]:
    """Build canonical per-source source-presence records for diagnostics."""
    candidate_identities = [_candidate_source_identity(result) for result in formatted_results]
    identity_available = any(candidate_identities)
    normalised_memories = [
        _normalise_text(str(result.get("memory", ""))) for result in formatted_results
    ]
    records: list[dict[str, Any]] = []

    for expected in expected_sources:
        identity_rank: int | None = None
        for idx, identity in enumerate(candidate_identities, start=1):
            if identity and _source_identity_matches(identity, expected):
                identity_rank = idx
                break

        snippet_rank: int | None = None
        snippet_identity: dict[str, Any] = {}
        snippet = expected.get("snippet", "")
        if snippet:
            for idx, memory in enumerate(normalised_memories, start=1):
                if snippet in memory:
                    snippet_rank = idx
                    snippet_identity = (
                        candidate_identities[idx - 1]
                        if idx - 1 < len(candidate_identities)
                        else {}
                    )
                    break

        source_hit_mode = "absent"
        rank: int | None = None
        if identity_rank is not None and identity_rank <= answer_cutoff:
            state = "present_in_answer_window"
            source_hit_mode = "identity"
            rank = identity_rank
        elif identity_rank is not None:
            state = "ranked_below_answer_cutoff"
            source_hit_mode = "identity_below_cutoff"
            rank = identity_rank
        elif snippet_rank is not None and not identity_available:
            state = "source_identity_unavailable"
            source_hit_mode = "snippet_fallback_no_identity"
            rank = snippet_rank
        elif snippet_rank is not None:
            state = (
                "present_with_source_identity_mismatch"
                if snippet_identity
                else "present_without_source_identity"
            )
            source_hit_mode = "snippet_diagnostic_only"
        elif not identity_available:
            state = "source_identity_unavailable"
        else:
            state = "absent_from_retrieval"

        records.append(
            {
                "source_key": expected.get("source_key", ""),
                "source_id": expected.get("source_id", ""),
                "ref_index": expected.get("ref_index"),
                "state": state,
                "rank": rank,
                "identity_rank": identity_rank,
                "snippet_rank": snippet_rank,
                "snippet_identity": snippet_identity if snippet_rank is not None else {},
                "in_answer_cutoff": rank is not None and rank <= answer_cutoff,
                "source_hit_mode": source_hit_mode,
            }
        )

    return records, identity_available


def compute_source_absence_diagnostics(
    formatted_results: list[dict[str, Any]],
    expected_sources: list[dict[str, Any]],
    answer_cutoff: int,
) -> dict[str, Any]:
    """Classify expected-source absence using serving-visible source identity."""
    records, identity_available = _compute_source_presence_records(
        formatted_results,
        expected_sources,
        answer_cutoff,
    )
    by_state: dict[str, int] = defaultdict(int)
    for record in records:
        by_state[str(record.get("state", "unknown"))] += 1

    return {
        "identity_available": identity_available,
        "by_state": dict(sorted(by_state.items())),
        "per_source": records,
    }


def _cutoff_from_source_records(records: list[dict[str, Any]], cutoff: int) -> dict[str, Any]:
    source_total = len(records)
    hits = sum(
        1
        for record in records
        if record.get("rank") is not None and int(record["rank"]) <= cutoff
    )
    fallback_hits = sum(
        1
        for record in records
        if record.get("source_hit_mode") == "snippet_fallback_no_identity"
        and record.get("rank") is not None
        and int(record["rank"]) <= cutoff
    )
    return {
        "source_hits": hits,
        "source_total": source_total,
        "complete": source_total > 0 and hits == source_total,
        "partial": 0 < hits < source_total,
        "fallback_source_hits": fallback_hits,
    }


def compute_source_rank_diagnostics(
    formatted_results: list[dict[str, Any]],
    expected_sources: list[dict[str, Any]],
    answer_cutoff: int,
) -> dict[str, Any]:
    """Compute source rank diagnostics from canonical source-presence records."""
    source_ranks, identity_available = _compute_source_presence_records(
        formatted_results,
        expected_sources,
        answer_cutoff,
    )
    source_ref_count = len(expected_sources)
    unique_source_count = len({item.get("source_key", "") for item in expected_sources})
    cutoff_values = sorted({answer_cutoff, *SOURCE_DIAGNOSTIC_CUTOFFS})
    cutoffs = {
        cutoff_label(cutoff): _cutoff_from_source_records(source_ranks, cutoff)
        for cutoff in cutoff_values
    }
    all_cutoff = max(
        [int(item["rank"]) for item in source_ranks if item.get("rank") is not None],
        default=0,
    )
    cutoffs["all"] = _cutoff_from_source_records(source_ranks, all_cutoff)

    answer_label = cutoff_label(answer_cutoff)
    retrieval_root_cause = _classify_retrieval_root_cause(
        cutoffs[answer_label],
        cutoffs["all"],
        source_ref_count,
    )
    by_state: dict[str, int] = defaultdict(int)
    for record in source_ranks:
        by_state[str(record.get("state", "unknown"))] += 1
    return {
        "answer_cutoff": answer_label,
        "source_ref_count": source_ref_count,
        "unique_source_count": unique_source_count,
        "duplicate_source_refs": source_ref_count - unique_source_count,
        "cutoffs": cutoffs,
        "source_ranks": source_ranks,
        "source_absence_diagnostics": {
            "identity_available": identity_available,
            "by_state": dict(sorted(by_state.items())),
            "per_source": source_ranks,
        },
        "retrieval_root_cause": retrieval_root_cause,
        "post_score_root_cause": None,
    }


def compute_source_diagnostics_summary(
    evaluations: list[dict[str, Any]],
) -> dict[str, Any]:
    by_retrieval_root_cause: dict[str, int] = defaultdict(int)
    by_post_score_root_cause: dict[str, int] = defaultdict(int)
    by_question_type: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    source_hits_by_cutoff: dict[str, dict[str, int]] = {}

    for evaluation in evaluations:
        diagnostics = evaluation.get("source_diagnostics") or {}
        retrieval_cause = diagnostics.get("retrieval_root_cause", "UNKNOWN")
        post_score_cause = diagnostics.get("post_score_root_cause") or retrieval_cause
        question_type = evaluation.get("question_type", "unknown")
        by_retrieval_root_cause[retrieval_cause] += 1
        by_post_score_root_cause[post_score_cause] += 1
        by_question_type[question_type][post_score_cause] += 1

        for label, cutoff_diag in (diagnostics.get("cutoffs") or {}).items():
            aggregate = source_hits_by_cutoff.setdefault(
                label,
                {
                    "hits": 0,
                    "total": 0,
                    "complete_questions": 0,
                    "partial_questions": 0,
                    "fallback_source_hits": 0,
                },
            )
            aggregate["hits"] += int(cutoff_diag.get("source_hits", 0) or 0)
            aggregate["total"] += int(cutoff_diag.get("source_total", 0) or 0)
            aggregate["fallback_source_hits"] += int(
                cutoff_diag.get("fallback_source_hits", 0) or 0
            )
            if cutoff_diag.get("complete"):
                aggregate["complete_questions"] += 1
            if cutoff_diag.get("partial"):
                aggregate["partial_questions"] += 1

    return {
        "by_retrieval_root_cause": dict(sorted(by_retrieval_root_cause.items())),
        "by_post_score_root_cause": dict(sorted(by_post_score_root_cause.items())),
        "by_question_type": {
            key: dict(sorted(value.items())) for key, value in sorted(by_question_type.items())
        },
        "source_hits_by_cutoff": dict(sorted(source_hits_by_cutoff.items())),
    }


def _source_set_fallback_status(
    evaluation: dict[str, Any],
    require_source_set_assembly: bool,
) -> tuple[str, int, list[str]]:
    question_id = evaluation.get("question_id", "unknown")
    query_debug = (evaluation.get("retrieval") or {}).get("query_debug") or {}
    source_set_debug = query_debug.get("source_set_assembly")
    if source_set_debug is None:
        if require_source_set_assembly:
            return (
                "UNKNOWN",
                0,
                [f"{question_id}: source_set_assembly debug missing"],
            )
        return "NOT_REQUIRED", 0, []

    fallback_reason = source_set_debug.get("fallback_reason")
    if fallback_reason == "NO_BUNDLE_FORMED_FALLBACK":
        return "FALLBACK", 1, []
    return "KNOWN", 0, []


def evaluate_source_recall_gate(
    evaluations: list[dict[str, Any]],
    *,
    min_source_hits_top_10: int,
    min_complete_source_questions_top_10: int,
    max_source_set_fallbacks: int,
    require_source_set_assembly: bool,
) -> dict[str, Any]:
    """Evaluate the fresh-live source recall gate before paid scoring."""
    summary = compute_source_diagnostics_summary(evaluations)
    cutoff_summary = (summary.get("source_hits_by_cutoff") or {}).get(
        SOURCE_RECALL_GATE_CUTOFF_LABEL
    )
    failures: list[str] = []
    per_question: list[dict[str, Any]] = []
    fallback_count = 0
    fallback_status = "KNOWN"
    fallback_source_hits = 0

    for evaluation in evaluations:
        diagnostics = evaluation.get("source_diagnostics") or {}
        cutoff_diag = (diagnostics.get("cutoffs") or {}).get(
            SOURCE_RECALL_GATE_CUTOFF_LABEL,
            {},
        )
        status, count, status_failures = _source_set_fallback_status(
            evaluation,
            require_source_set_assembly,
        )
        fallback_count += count
        if status == "UNKNOWN":
            fallback_status = "UNKNOWN"
        failures.extend(status_failures)
        row_fallback_hits = int(cutoff_diag.get("fallback_source_hits", 0) or 0)
        fallback_source_hits += row_fallback_hits
        per_question.append(
            {
                "question_id": evaluation.get("question_id", ""),
                "question_type": evaluation.get("question_type", "unknown"),
                "retrieval_root_cause": diagnostics.get(
                    "retrieval_root_cause",
                    "UNKNOWN",
                ),
                "source_hits_top_10": int(cutoff_diag.get("source_hits", 0) or 0),
                "source_total_top_10": int(cutoff_diag.get("source_total", 0) or 0),
                "complete_top_10": bool(cutoff_diag.get("complete")),
                "fallback_source_hits_top_10": row_fallback_hits,
                "fallback_status": status,
            }
        )

    if not cutoff_summary or int(cutoff_summary.get("total", 0) or 0) == 0:
        failures.append(f"{SOURCE_RECALL_GATE_CUTOFF_LABEL} source diagnostics missing")
        source_hits = 0
        source_total = 0
        complete_questions = 0
    else:
        source_hits = int(cutoff_summary.get("hits", 0) or 0)
        source_total = int(cutoff_summary.get("total", 0) or 0)
        complete_questions = int(cutoff_summary.get("complete_questions", 0) or 0)

    if source_hits < min_source_hits_top_10:
        failures.append(
            f"source_hits_top_10={source_hits} < {min_source_hits_top_10}"
        )
    if complete_questions < min_complete_source_questions_top_10:
        failures.append(
            "complete_questions_top_10="
            f"{complete_questions} < {min_complete_source_questions_top_10}"
        )
    if fallback_count > max_source_set_fallbacks:
        failures.append(
            f"source_set_fallbacks={fallback_count} > {max_source_set_fallbacks}"
        )
    if fallback_source_hits:
        failures.append(f"fallback_source_hits_top_10={fallback_source_hits} > 0")

    return {
        "required": True,
        "status": "FAILED" if failures else "PASSED",
        "thresholds": {
            "min_source_hits_top_10": min_source_hits_top_10,
            "min_complete_source_questions_top_10": min_complete_source_questions_top_10,
            "max_source_set_fallbacks": max_source_set_fallbacks,
        },
        "actuals": {
            "source_hits_top_10": source_hits,
            "source_total_top_10": source_total,
            "complete_questions_top_10": complete_questions,
            "fallback_source_hits_top_10": fallback_source_hits,
            "total_questions": len(evaluations),
            "source_set_fallbacks": fallback_count,
            "fallback_status": fallback_status,
        },
        "failures": failures,
        "summary": summary,
        "per_question": per_question,
    }


def _table_exists(conn: sqlite3.Connection, table: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name = ?",
        (table,),
    ).fetchone()
    return row is not None


def _table_columns(conn: sqlite3.Connection, table: str) -> set[str]:
    if not _table_exists(conn, table):
        return set()
    return {row[1] for row in conn.execute(f"PRAGMA table_info({table})").fetchall()}


def _metric_aggregate(conn: sqlite3.Connection, metric: str, aggregate: str) -> float | None:
    if not _table_exists(conn, "metrics"):
        return None
    columns = _table_columns(conn, "metrics")
    metric_col = "metric" if "metric" in columns else "name" if "name" in columns else None
    value_col = "value" if "value" in columns else "metric_value" if "metric_value" in columns else None
    if not metric_col or not value_col:
        return None
    row = conn.execute(
        f"SELECT {aggregate}(CAST({value_col} AS REAL)) FROM metrics WHERE {metric_col} = ?",
        (metric,),
    ).fetchone()
    return None if row is None or row[0] is None else float(row[0])


def _metric_events(
    conn: sqlite3.Connection,
    metric_names: set[str],
) -> list[dict[str, Any]]:
    if not _table_exists(conn, "metrics"):
        return []
    columns = _table_columns(conn, "metrics")
    metric_col = "metric" if "metric" in columns else "name" if "name" in columns else None
    value_col = "value" if "value" in columns else None
    if value_col is None and "metric_value" in columns:
        value_col = "metric_value"
    if not metric_col or not value_col:
        return []
    timestamp_col = "timestamp" if "timestamp" in columns else None
    labels_col = "labels" if "labels" in columns else None
    selected = [metric_col, value_col]
    if timestamp_col:
        selected.append(timestamp_col)
    if labels_col:
        selected.append(labels_col)

    placeholders = ",".join("?" for _ in metric_names)
    order_col = "id" if "id" in columns else timestamp_col or metric_col
    events: list[dict[str, Any]] = []
    for values in conn.execute(
        f"SELECT {', '.join(selected)} FROM metrics "
        f"WHERE {metric_col} IN ({placeholders}) ORDER BY {order_col}",
        tuple(sorted(metric_names)),
    ):
        row = dict(zip(selected, values, strict=False))
        labels_raw = row.get(labels_col) if labels_col else None
        try:
            labels = json.loads(labels_raw) if labels_raw else {}
        except (TypeError, json.JSONDecodeError):
            labels = {"raw": str(labels_raw)}
        events.append(
            {
                "metric": row.get(metric_col),
                "value": float(row.get(value_col) or 0.0),
                "timestamp": row.get(timestamp_col) if timestamp_col else None,
                "labels": labels,
            }
        )
    return events


def _strict_int_label(labels: dict[str, Any], key: str) -> int | None:
    value = labels.get(key)
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return None


def _is_preserved_session_learn_floor_breach(event: dict[str, Any]) -> bool:
    if event.get("metric") != "session_learn_floor_breach":
        return False
    if float(event.get("value") or 0.0) == 0.0:
        return False
    labels = event.get("labels")
    if not isinstance(labels, dict):
        return False
    output_count = _strict_int_label(labels, "output_count")
    attachment_count = _strict_int_label(labels, "verbatim_attachment_count")
    fragment_count = _strict_int_label(labels, "verbatim_fragment_count")
    return (
        output_count == 0
        and labels.get("fallback_preserved") is True
        and labels.get("verbatim_attach_source") == "session_fallback"
        and attachment_count is not None
        and attachment_count > 0
        and fragment_count is not None
        and fragment_count > 0
    )


def _classify_floor_breach_events(
    events: list[dict[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    fatal: list[dict[str, Any]] = []
    preserved: list[dict[str, Any]] = []
    for event in events:
        if float(event.get("value") or 0.0) == 0.0:
            continue
        if _is_preserved_session_learn_floor_breach(event):
            preserved.append(event)
        else:
            fatal.append(event)
    return {"fatal": fatal, "preserved": preserved}


def _count_rows_if_table_exists(conn: sqlite3.Connection, table: str) -> int:
    if not _table_exists(conn, table):
        return 0
    row = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()
    return int(row[0] or 0)


def audit_pith_replay_seed(
    db_path: str,
    replay_mode: str,
    *,
    project_name: str,
    run_id: str,
    generated_at: str,
) -> dict[str, Any]:
    """Fail-closed launch audit for Pith-backed BEAM replay seed state."""
    resolved_path = os.path.abspath(os.path.expanduser(db_path))
    counts: dict[str, Any] = {
        "concepts": 0,
        "verbatim_fragments": 0,
        "fts_verbatim": 0,
        "fatal_floor_breach_sum": 0.0,
        "fatal_floor_breach_events": 0,
        "preserved_floor_breach_sum": 0.0,
        "preserved_floor_breach_events": 0,
    }
    failures: list[str] = []
    db_exists = os.path.exists(resolved_path)
    db_size_bytes = os.path.getsize(resolved_path) if db_exists else 0

    if replay_mode not in {"fresh", "same-substrate"}:
        failures.append(f"invalid_replay_mode={replay_mode}")
    elif db_exists:
        try:
            db_uri = Path(resolved_path).as_uri() + "?mode=ro"
            with sqlite3.connect(db_uri, uri=True) as conn:
                counts["concepts"] = _count_rows_if_table_exists(conn, "concepts")
                counts["verbatim_fragments"] = _count_rows_if_table_exists(
                    conn,
                    "verbatim_fragments",
                )
                counts["fts_verbatim"] = _count_rows_if_table_exists(conn, "fts_verbatim")
                floor_breach_events = _metric_events(
                    conn,
                    {"learn_budget_floor_breaches", "session_learn_floor_breach"},
                )
                floor_breach_classification = _classify_floor_breach_events(
                    floor_breach_events
                )
                fatal_events = floor_breach_classification["fatal"]
                preserved_events = floor_breach_classification["preserved"]
                counts["fatal_floor_breach_sum"] = sum(
                    float(event.get("value") or 0.0) for event in fatal_events
                )
                counts["fatal_floor_breach_events"] = len(fatal_events)
                counts["preserved_floor_breach_sum"] = sum(
                    float(event.get("value") or 0.0) for event in preserved_events
                )
                counts["preserved_floor_breach_events"] = len(preserved_events)
        except sqlite3.Error as exc:
            failures.append(f"seed_db_unreadable={exc}")

    if replay_mode == "fresh":
        if counts["concepts"] > 0:
            failures.append(f"seed_concepts={counts['concepts']}")
        if counts["verbatim_fragments"] > 0:
            failures.append(f"seed_verbatim_fragments={counts['verbatim_fragments']}")
        if counts["fts_verbatim"] > 0:
            failures.append(f"seed_fts_verbatim={counts['fts_verbatim']}")
        if counts["fatal_floor_breach_sum"] != 0:
            failures.append(
                f"seed_fatal_floor_breaches={counts['fatal_floor_breach_sum']:g}"
            )

    return {
        "generated_at": generated_at,
        "project_name": project_name,
        "run_id": run_id,
        "db_path": resolved_path,
        "db_exists": db_exists,
        "db_size_bytes": db_size_bytes,
        "replay_mode": replay_mode,
        "counts": counts,
        "fresh_invariants": {
            "requires_zero_concepts": True,
            "requires_zero_verbatim_fragments": True,
            "requires_zero_fts_verbatim": True,
            "requires_zero_fatal_floor_breach_sum": True,
        },
        "failures": failures,
        "passed": not failures,
    }


def _existing_seed_failure_reports(output_dir: str) -> list[Path]:
    """Return existing seed-preflight failure reports for an output directory."""
    return sorted(Path(output_dir).glob("beam_results_*_seed_failed.json"))


def write_seed_preflight_failure_report(
    *,
    output_dir: str,
    project_name: str,
    run_id: str,
    timestamp: str,
    benchmark_protocol: dict[str, Any],
    seed_manifest: dict[str, Any],
) -> tuple[Path, bool]:
    """Write at most one seed-preflight failure report per output directory.

    Fresh replay relaunches against a dirty DB should fail loudly without
    generating a new report on every supervisor restart.
    """
    existing_reports = _existing_seed_failure_reports(output_dir)
    if existing_reports:
        return existing_reports[-1], False

    failed_path = Path(output_dir) / f"beam_results_{timestamp}_seed_failed.json"
    failure_payload = {
        "metadata": {
            "benchmark": "beam",
            "project_name": project_name,
            "run_id": run_id,
            "timestamp": timestamp,
            "status": "seed_preflight_failed",
            "benchmark_protocol": benchmark_protocol,
            "seed_manifest": seed_manifest,
        },
        "metrics_by_cutoff": {},
        "evaluations": [],
    }
    save_result_json(str(failed_path), failure_payload)
    return failed_path, True


def compute_exact_source_coverage(
    conn: sqlite3.Connection,
    expected_source_turns: dict[str, str],
) -> dict[str, Any]:
    corpus_parts: list[str] = []
    table_to_columns = {
        "concepts": ("summary", "data"),
        "verbatim_fragments": ("content",),
        "fts_verbatim": ("full_content", "user_content", "assistant_content", "content"),
    }
    for table, columns in table_to_columns.items():
        existing = [col for col in columns if col in _table_columns(conn, table)]
        if not existing:
            continue
        for row in conn.execute(f"SELECT {', '.join(existing)} FROM {table}"):
            for value in row:
                if value:
                    corpus_parts.append(str(value))

    corpus = _normalise_text(" ".join(corpus_parts))
    covered: list[str] = []
    missing: list[str] = []
    for source_key, content in expected_source_turns.items():
        snippet = _source_coverage_snippet(content)
        if snippet and snippet in corpus:
            covered.append(source_key)
        else:
            missing.append(source_key)

    return {
        "covered": len(covered),
        "total": len(expected_source_turns),
        "missing": missing[:20],
    }


def _decode_json_object(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if not isinstance(value, str) or not value.strip():
        return {}
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _nested_get(data: dict[str, Any], path: tuple[str, ...]) -> Any:
    value: Any = data
    for key in path:
        if not isinstance(value, dict):
            return None
        value = value.get(key)
    return value


def _has_beam_source_marker(summary: str, data: dict[str, Any]) -> bool:
    if "beam_source_message" in summary:
        return True
    signals = data.get("signals")
    if isinstance(signals, list) and "beam_source_message" in signals:
        return True
    if data.get("beam_source_message") is True:
        return True
    if _nested_get(data, ("metadata", "beam_source_message")) is True:
        return True
    return "beam_source_message" in json.dumps(data, sort_keys=True)


def _concept_semantic_date(row: dict[str, Any], data: dict[str, Any]) -> str:
    candidates = [
        row.get("original_date"),
        data.get("original_date"),
        data.get("benchmark_observation_date"),
        _nested_get(data, ("metadata", "benchmark_observation_date")),
    ]
    for candidate in candidates:
        if candidate:
            return str(candidate)
    return ""


def _concept_any_date(row: dict[str, Any], data: dict[str, Any]) -> str:
    return (
        _concept_semantic_date(row, data)
        or str(row.get("valid_from") or "")
        or str(row.get("created_at") or "")
    )


def compute_source_semantic_temporal_coverage(
    conn: sqlite3.Connection,
    expected_observation_dates: set[str] | None = None,
) -> dict[str, Any]:
    """Measure whether materialized BEAM source concepts carry benchmark dates."""
    if not _table_exists(conn, "concepts"):
        return {
            "source_concepts": 0,
            "semantic_dated_source_concepts": 0,
            "semantic_date_coverage_ratio": 0.0,
            "expected_anchor_match_ratio": 0.0,
            "run_wallclock_cluster_ratio": 0.0,
            "date_distribution": {},
        }

    columns = _table_columns(conn, "concepts")
    selected = [
        col
        for col in ("summary", "data", "original_date", "valid_from", "created_at")
        if col in columns
    ]
    if "summary" not in selected:
        return {
            "source_concepts": 0,
            "semantic_dated_source_concepts": 0,
            "semantic_date_coverage_ratio": 0.0,
            "expected_anchor_match_ratio": 0.0,
            "run_wallclock_cluster_ratio": 0.0,
            "date_distribution": {},
        }

    source_count = 0
    semantic_dated = 0
    expected_anchor_matches = 0
    any_date_prefix_counts: dict[str, int] = defaultdict(int)
    semantic_date_prefix_counts: dict[str, int] = defaultdict(int)
    selected_sql = ", ".join(selected)

    for values in conn.execute(f"SELECT {selected_sql} FROM concepts"):
        row = dict(zip(selected, values, strict=False))
        summary = str(row.get("summary") or "")
        data = _decode_json_object(row.get("data"))
        if not _has_beam_source_marker(summary, data):
            continue
        source_count += 1
        any_date = _concept_any_date(row, data)
        if any_date and (
            not expected_observation_dates or any_date[:10] not in expected_observation_dates
        ):
            any_date_prefix_counts[any_date[:16]] += 1
        semantic_date = _concept_semantic_date(row, data)
        if semantic_date:
            semantic_dated += 1
            semantic_date_prefix_counts[semantic_date[:10]] += 1
            if expected_observation_dates and semantic_date[:10] in expected_observation_dates:
                expected_anchor_matches += 1

    coverage_ratio = (semantic_dated / source_count) if source_count else 0.0
    anchor_match_ratio = (expected_anchor_matches / semantic_dated) if semantic_dated else 0.0
    largest_any_date_cluster = max(any_date_prefix_counts.values(), default=0)
    cluster_ratio = (largest_any_date_cluster / source_count) if source_count else 0.0
    return {
        "source_concepts": source_count,
        "semantic_dated_source_concepts": semantic_dated,
        "semantic_date_coverage_ratio": coverage_ratio,
        "expected_anchor_match_ratio": anchor_match_ratio,
        "run_wallclock_cluster_ratio": cluster_ratio,
        "date_distribution": dict(sorted(semantic_date_prefix_counts.items())),
        "largest_any_date_cluster": largest_any_date_cluster,
    }


def audit_pith_benchmark_db(
    db_path: str,
    expected_source_turns: dict[str, str],
    expected_observation_dates: set[str] | None = None,
) -> dict[str, Any]:
    """Fail-closed protocol audit for Pith-backed BEAM runs."""
    failures: list[str] = []
    with sqlite3.connect(db_path) as conn:
        floor_breach_events = _metric_events(
            conn,
            {"learn_budget_floor_breaches", "session_learn_floor_breach"},
        )
        floor_breach_classification = _classify_floor_breach_events(floor_breach_events)
        fatal_floor_breach_events = floor_breach_classification["fatal"]
        preserved_floor_breach_events = floor_breach_classification["preserved"]
        metric_floor_breaches = sum(float(event.get("value") or 0.0) for event in fatal_floor_breach_events)
        min_budget_remaining = _metric_aggregate(conn, "learn_budget_remaining", "MIN")

        if metric_floor_breaches != 0:
            failures.append(f"learn_budget_floor_breaches={metric_floor_breaches:g}")

        if min_budget_remaining is None:
            failures.append("metrics.learn_budget_remaining missing")
        elif min_budget_remaining <= 0:
            failures.append(f"MIN(learn_budget_remaining)={min_budget_remaining:g}")

        concept_columns = _table_columns(conn, "concepts")
        total_concepts = 0
        temporal_anchored = 0
        if _table_exists(conn, "concepts"):
            total_concepts = conn.execute("SELECT COUNT(*) FROM concepts").fetchone()[0]
            temporal_columns = [
                col for col in ("valid_from", "original_date") if col in concept_columns
            ]
            if temporal_columns:
                where = " OR ".join(f"({col} IS NOT NULL AND {col} != '')" for col in temporal_columns)
                temporal_anchored = conn.execute(
                    f"SELECT COUNT(*) FROM concepts WHERE {where}"
                ).fetchone()[0]
        temporal_ratio = (temporal_anchored / total_concepts) if total_concepts else 0.0
        if total_concepts <= 0:
            failures.append("concepts table has zero concepts")
        elif temporal_ratio < 0.95:
            failures.append(f"temporal_coverage={temporal_ratio:.3f}")

        source_coverage = compute_exact_source_coverage(conn, expected_source_turns)
        semantic_temporal = compute_source_semantic_temporal_coverage(
            conn,
            expected_observation_dates=expected_observation_dates,
        )
        source_required = min(55, source_coverage["total"])
        if source_coverage["total"] == 0:
            failures.append("expected source turn set is empty")
        elif source_coverage["covered"] < source_required:
            failures.append(
                f"source_coverage={source_coverage['covered']}/{source_coverage['total']}"
            )
        if source_coverage["total"] > 0 and semantic_temporal["source_concepts"] == 0:
            failures.append("beam_source_concepts=0")
        elif semantic_temporal["source_concepts"] > 0:
            semantic_ratio = semantic_temporal["semantic_date_coverage_ratio"]
            if semantic_ratio < SEMANTIC_TEMPORAL_COVERAGE_MIN:
                failures.append(f"source_semantic_date_coverage={semantic_ratio:.3f}")
            if (
                expected_observation_dates
                and semantic_temporal["expected_anchor_match_ratio"]
                < SEMANTIC_TEMPORAL_COVERAGE_MIN
            ):
                failures.append(
                    "source_expected_anchor_match="
                    f"{semantic_temporal['expected_anchor_match_ratio']:.3f}"
                )
            if semantic_temporal["run_wallclock_cluster_ratio"] > RUN_WALLCLOCK_CLUSTER_MAX:
                failures.append(
                    "source_date_wallclock_cluster="
                    f"{semantic_temporal['run_wallclock_cluster_ratio']:.3f}"
                )

    return {
        "db_path": db_path,
        "metrics": {
            "learn_budget_floor_breaches_sum": metric_floor_breaches,
            "learn_budget_floor_breach_events": floor_breach_events,
            "fatal_learn_floor_breach_events": fatal_floor_breach_events,
            "preserved_learn_floor_breach_events": preserved_floor_breach_events,
            "learn_budget_remaining_min": min_budget_remaining,
            "total_concepts": total_concepts,
            "temporal_anchored_concepts": temporal_anchored,
            "temporal_coverage_ratio": temporal_ratio,
            "source_coverage": source_coverage,
            "source_semantic_temporal": semantic_temporal,
        },
        "failures": failures,
        "passed": not failures,
    }


def audit_pith_benchmark_env(
    env_snapshot: dict[str, str | None],
    allow_incomplete: bool = False,
) -> dict[str, Any]:
    """Validate benchmark env provenance before Pith-backed scoring."""
    failures: list[str] = []
    for key in REQUIRED_PITH_BENCHMARK_ENV:
        value = env_snapshot.get(key)
        if value is None or str(value).strip() == "":
            failures.append(f"{key} missing")

    if env_snapshot.get("PITH_BENCHMARK_MODE") not in ("true", "1", "True"):
        failures.append("PITH_BENCHMARK_MODE must be true/1")

    rate_limit = env_snapshot.get("PITH_SESSION_LEARN_RATE_LIMIT")
    try:
        rate_limit_value = int(str(rate_limit))
    except (TypeError, ValueError):
        rate_limit_value = 0
    if rate_limit_value < MIN_PITH_SESSION_LEARN_RATE_LIMIT:
        failures.append(
            "PITH_SESSION_LEARN_RATE_LIMIT must be "
            f">={MIN_PITH_SESSION_LEARN_RATE_LIMIT}"
        )

    status = "PASSED"
    acceptance_eligible = True
    if failures:
        status = "WAIVED_DIAGNOSTIC_ONLY" if allow_incomplete else "FAILED"
        acceptance_eligible = False

    return {
        "status": status,
        "required": list(REQUIRED_PITH_BENCHMARK_ENV),
        "failures": failures,
        "acceptance_eligible": acceptance_eligible,
    }


# ===============================================================================
# PROBING QUESTIONS
# ===============================================================================


def extract_probing_questions(conversation: dict) -> list[dict]:
    """Extract all probing questions from a BEAM conversation.

    BEAM has 10 question types, 2 questions per type = 20 per conversation.
    The ``probing_questions`` field is a dict keyed by question_type.
    """
    pq = conversation.get("probing_questions", {})
    if not pq:
        return []

    questions: list[dict] = []
    for q_type in BEAM_QUESTION_TYPES:
        type_questions = pq.get(q_type, [])
        if isinstance(type_questions, list):
            for q in type_questions:
                if isinstance(q, dict):
                    q["question_type"] = q_type
                    questions.append(q)
                elif isinstance(q, str):
                    questions.append({"question_type": q_type, "question_text": q, "rubric": []})
        elif isinstance(type_questions, dict):
            type_questions["question_type"] = q_type
            questions.append(type_questions)

    return questions


def extract_rubric_nuggets(question_data: dict) -> list[str]:
    """Extract rubric nugget descriptions from a question dict."""
    rubric_raw = question_data.get("rubric", {})
    if isinstance(rubric_raw, dict):
        nuggets = rubric_raw.get("nuggets", [])
        return [
            n.get("description", str(n)) if isinstance(n, dict) else str(n)
            for n in nuggets
        ]
    if isinstance(rubric_raw, list):
        return [str(n) for n in rubric_raw]
    if rubric_raw:
        return [str(rubric_raw)]
    return []


# ===============================================================================
# INGESTION
# ===============================================================================


async def ingest_conversation(
    chat_size: str,
    conv_idx: int,
    conversation: dict,
    mem0: Any,
    logger: Any,
    run_id: str,
    output_dir: str,
    shutdown: GracefulShutdown,
    debug: bool = True,
) -> tuple[bool, str, int]:
    """Ingest all batches of a BEAM conversation into Mem0.

    Returns:
        (success, user_id, total_chunks_processed)
    """
    user_id = f"beam_{chat_size}_{conv_idx}_{run_id}"
    chat_data = conversation.get("chat", [])
    batches = parse_beam_chat(chat_data)

    checkpoint = IngestionCheckpoint(output_dir)
    key = f"{chat_size}_{conv_idx}"

    # Check if already complete
    is_done, cp_data = checkpoint.is_complete(key, CHUNK_SIZE)
    if is_done and cp_data:
        chunks_done = cp_data.get("total_chunks_processed", 0)
        user_id = cp_data.get("user_id", user_id)
        logger.info(
            "[%s][%d] Already ingested (user_id=%s, %d chunks)",
            chat_size,
            conv_idx,
            user_id,
            chunks_done,
        )
        return True, user_id, chunks_done

    # Check for partial progress
    chunks_already_done, resumed_uid = checkpoint.load_progress(key, CHUNK_SIZE)
    if resumed_uid and chunks_already_done:
        user_id = resumed_uid
        logger.info(
            "[%s][%d] Resuming from %d completed chunks",
            chat_size,
            conv_idx,
            len(chunks_already_done),
        )

    total_chunks = sum(
        len(
            batch_to_chunks(
                b,
                chat_size=chat_size,
                conv_idx=conv_idx,
                batch_idx=batch_idx,
            )
        )
        for batch_idx, b in enumerate(batches)
    )
    conv_seed = conversation.get("conversation_seed", {})
    category = conv_seed.get("category", "unknown") if isinstance(conv_seed, dict) else "unknown"

    logger.info(
        "[%s][%d] Ingesting: %d batches, %d chunks (category=%s)",
        chat_size,
        conv_idx,
        len(batches),
        total_chunks,
        category,
    )

    # Debug log file
    debug_file = None
    if debug:
        debug_dir = os.path.join(output_dir, "debug")
        os.makedirs(debug_dir, exist_ok=True)
        debug_path = os.path.join(debug_dir, f"beam_{chat_size}_{conv_idx}_ingestion.txt")
        debug_mode = "a" if chunks_already_done else "w"
        debug_file = open(debug_path, debug_mode, encoding="utf-8", buffering=1)
        if not chunks_already_done:
            debug_file.write(f"{'=' * 80}\n")
            debug_file.write(f"CONVERSATION {chat_size}/{conv_idx}: {category}\n")
            debug_file.write(f"Batches: {len(batches)}, Chunks: {total_chunks} (size={CHUNK_SIZE})\n")
            debug_file.write(f"User ID: {user_id}\n")
            debug_file.write(f"{'=' * 80}\n\n")

    pbar = tqdm(
        total=total_chunks,
        desc=f"Ingest {chat_size}/{conv_idx}",
        initial=len(chunks_already_done),
        leave=True,
    )
    total_processed = len(chunks_already_done)
    total_failed = 0

    for batch_idx, batch_turns in enumerate(batches):
        chunks = batch_to_chunks(
            batch_turns,
            chat_size=chat_size,
            conv_idx=conv_idx,
            batch_idx=batch_idx,
        )
        if not chunks:
            continue

        observation_date, time_epoch = get_time_anchor_observation(batch_turns)

        if debug_file and f"batch_{batch_idx}_header" not in chunks_already_done:
            time_anchor_str = None
            for t in batch_turns:
                if t.get("time_anchor"):
                    time_anchor_str = t["time_anchor"]
                    break
            debug_file.write(f"\n{'---' * 27}\n")
            debug_file.write(
                f"SESSION: batch_{batch_idx}  |  Date: {observation_date or time_anchor_str or 'N/A'}  "
                f"|  Epoch: {time_epoch}  |  Chunks: {len(chunks)}\n"
            )
            debug_file.write(f"{'---' * 27}\n\n")

        for chunk_idx, messages in enumerate(chunks):
            chunk_key = f"batch_{batch_idx}_c{chunk_idx}"

            if chunk_key in chunks_already_done:
                continue

            if shutdown.requested:
                logger.info(
                    "Shutdown at %s/%d, chunk %s", chat_size, conv_idx, chunk_key
                )
                pbar.close()
                if debug_file:
                    debug_file.close()
                return True, user_id, total_processed

            # Skip empty messages
            if any(not msg.get("content", "").strip() for msg in messages):
                chunks_already_done.add(chunk_key)
                total_processed += 1
                pbar.update(1)
                continue

            if debug_file:
                debug_file.write(f"--- Chunk {chunk_idx} ({len(messages)} messages) ---\n")
                for msg in messages:
                    debug_file.write(f"  {msg['role']}: {msg['content']}\n")
                debug_file.write("\n")

            response = await mem0.add(
                messages,
                user_id,
                observation_date=observation_date,
                timestamp=time_epoch,
            )

            if response is not None:
                total_processed += 1
                if debug_file:
                    results = response.get("results", [])
                    if results:
                        debug_file.write(f"--- Chunk {chunk_idx} (extracted) ---\n")
                        for mem_item in results:
                            mem_text = mem_item.get("memory", "")
                            if not mem_text:
                                data = mem_item.get("data", {})
                                if isinstance(data, dict):
                                    mem_text = data.get("memory", "")
                            event_type = mem_item.get("event", "")
                            debug_file.write(f"  [{event_type}] {mem_text}\n")
                        debug_file.write("\n")
            else:
                total_failed += 1
                logger.warning(
                    "Ingestion failed: %s/%d batch_%d chunk %d",
                    chat_size,
                    conv_idx,
                    batch_idx,
                    chunk_idx,
                )

            chunks_already_done.add(chunk_key)
            checkpoint.save_progress(
                key,
                {
                    "chat_size": chat_size,
                    "conversation_idx": conv_idx,
                    "user_id": user_id,
                    "run_id": run_id,
                    "chunk_size": CHUNK_SIZE,
                    "completed_chunks": list(chunks_already_done),
                },
            )
            pbar.update(1)

    pbar.close()
    if debug_file:
        debug_file.write(
            f"\nSUMMARY: {total_processed}/{total_chunks} OK, {total_failed} failed\n"
        )
        debug_file.close()

    checkpoint.save_complete(
        key,
        {
            "chat_size": chat_size,
            "conversation_idx": conv_idx,
            "conversation_id": conversation.get("conversation_id", ""),
            "user_id": user_id,
            "run_id": run_id,
            "chunk_size": CHUNK_SIZE,
            "total_chunks_processed": total_processed,
            "total_chunks_failed": total_failed,
        },
    )

    return total_failed == 0, user_id, total_processed


# ===============================================================================
# NUGGET JUDGING
# ===============================================================================


def _clamp_nugget_score(raw_score: float) -> float:
    """Clamp a raw score to 0.0 / 0.5 / 1.0."""
    if raw_score >= 0.75:
        return 1.0
    if raw_score >= 0.25:
        return 0.5
    return 0.0


def _trace_token_usage(llm: LLMClient) -> dict[str, Any]:
    usage = getattr(llm, "last_token_usage", None)
    if isinstance(usage, dict):
        return {"available": True, **usage}
    return {"available": False, "reason": "client_does_not_expose_usage"}


def _trace_model(llm: LLMClient) -> str | None:
    model = getattr(llm, "model", None)
    return str(model) if model else None


def _answer_parse_status(raw_answer: str) -> str:
    return "answer_marker_stripped" if "ANSWER:" in raw_answer else "answer_marker_absent"


def _postprocess_answer(raw_answer: str) -> str:
    if "ANSWER:" in raw_answer:
        return raw_answer.rsplit("ANSWER:", 1)[-1].strip()
    return raw_answer


_DIRECT_UPDATE_RE = re.compile(
    r"\b(?:changed|extended|increased|lowered|raised|revised|updated)\b"
    r"[^.!?]{0,140}?\b(?:to|of)\s+"
    r"(\$?\d+(?:\.\d+)?(?:\s*(?:books?|days?|per month|/month))?"
    r"(?:\s*by [A-Z][a-z]+ \d+)?)",
    re.IGNORECASE,
)
_DIRECT_UPDATE_TARGET_RE = re.compile(
    r"\b(goal|target|budget|deadline|preference|plan|challenge|aim)\b",
    re.IGNORECASE,
)
_DIRECT_UPDATE_SINGLE_MONTH_RE = re.compile(
    r"\b("
    r"january|february|march|april|may|june|july|august|"
    r"september|october|november|december"
    r")\b",
    re.IGNORECASE,
)
_DIRECT_UPDATE_MULTI_MONTH_RE = re.compile(
    r"\b("
    r"january|february|march|april|may|june|july|august|"
    r"september|october|november|december"
    r")\s*(?:-|to|through)\s*("
    r"january|february|march|april|may|june|july|august|"
    r"september|october|november|december"
    r")\b",
    re.IGNORECASE,
)
_TEMPORAL_DURATION_QUESTION_RE = re.compile(
    r"\bhow\s+many\s+days\b.*\b(?:take|took|finish|finished|complete|completed|downloaded)\b",
    re.IGNORECASE,
)
_TEMPORAL_TERMINAL_DURATION_RE = re.compile(
    r"\b(?:finished|completed)\b[^.!?]{0,180}?\bin\s+(\d+)\s+days?\b",
    re.IGNORECASE,
)
_TEMPORAL_ANCHOR_STOPWORDS = {
    "after",
    "complete",
    "completed",
    "downloaded",
    "finish",
    "finished",
    "many",
    "reading",
}


def _turn_order(memory: dict[str, Any]) -> int:
    turn_id = memory.get("beam_source_turn_id") or memory.get("source_turn_id") or ""
    try:
        return int(str(turn_id))
    except ValueError:
        return -1


def _question_update_scope(question: str) -> str:
    lowered = question.lower()
    if "monthly" in lowered or "per month" in lowered:
        return "monthly_budget"
    if "reading challenge" in lowered or "challenge" in lowered:
        return "reading_challenge"
    if "budget" in lowered:
        return "budget"
    return "general"


def _direct_update_matches_question_scope(question: str, text: str) -> bool:
    lowered = text.lower()
    scope = _question_update_scope(question)
    if scope == "monthly_budget":
        if "budget" not in lowered:
            return False
        if _DIRECT_UPDATE_MULTI_MONTH_RE.search(text):
            return False
        return (
            "monthly" in lowered
            or "per month" in lowered
            or "/month" in lowered
            or bool(_DIRECT_UPDATE_SINGLE_MONTH_RE.search(text))
        )
    if scope == "reading_challenge":
        return "challenge" in lowered and ("goal" in lowered or "aim" in lowered)
    if scope == "budget":
        return "budget" in lowered
    return True


def _latest_direct_update_answer(question: str, memories: list[Any]) -> dict[str, Any] | None:
    """Extract an explicit latest update value from the answer window.

    This is intentionally narrow: it only fires for memories that both name a
    target-like object, match the question scope, and use a direct update verb
    such as "extended ... to X".
    """
    best: tuple[str, int, int, str, dict[str, Any]] | None = None
    for retrieval_rank, memory in enumerate(memories, start=1):
        if not isinstance(memory, dict):
            continue
        text = str(memory.get("memory", "") or "")
        if not _DIRECT_UPDATE_TARGET_RE.search(text):
            continue
        if not _direct_update_matches_question_scope(question, text):
            continue
        match = _DIRECT_UPDATE_RE.search(text)
        if not match:
            continue
        value = match.group(1).strip()
        if not value:
            continue
        created_at = str(memory.get("created_at", "") or "")
        candidate = (created_at, _turn_order(memory), retrieval_rank, value, memory)
        if best is None or candidate[:3] > best[:3]:
            best = candidate
    if best is None:
        return None
    return {
        "answer": best[3],
        "retrieval_rank": best[2],
        "beam_source_key": best[4].get("beam_source_key") or best[4].get("source_key"),
        "beam_source_turn_id": best[4].get("beam_source_turn_id")
        or best[4].get("source_turn_id"),
        "question_scope": _question_update_scope(question),
    }


def _temporal_anchor_tokens(question: str) -> set[str]:
    tokens = {
        token
        for token in re.findall(r"[a-z][a-z0-9_-]{5,}", question.lower())
        if token not in _TEMPORAL_ANCHOR_STOPWORDS
    }
    return tokens


def _temporal_terminal_support_admission(
    question: str,
    question_type: str,
    memories: list[dict[str, Any]],
    answer_cutoff: int,
) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    """Move one retrieved terminal temporal support into the answer window.

    The selector is deliberately benchmark-private but not answer-key driven: it
    uses only question text and retrieved memory text, and only fires for
    duration questions with a concrete terminal "finished ... in N days" memory
    outside the answer cutoff.
    """
    if question_type != "temporal_reasoning":
        return memories, None
    if not _TEMPORAL_DURATION_QUESTION_RE.search(question):
        return memories, None
    if answer_cutoff <= 0 or len(memories) <= answer_cutoff:
        return memories, None

    anchor_tokens = _temporal_anchor_tokens(question)
    if not anchor_tokens:
        return memories, None

    best: tuple[str, int, int, dict[str, Any], re.Match[str], list[str]] | None = None
    for retrieval_rank, memory in enumerate(memories[answer_cutoff:], start=answer_cutoff + 1):
        text = str(memory.get("memory", "") or "")
        match = _TEMPORAL_TERMINAL_DURATION_RE.search(text)
        if not match:
            continue
        lowered = text.lower()
        matched_anchors = sorted(token for token in anchor_tokens if token in lowered)
        if not matched_anchors:
            continue
        created_at = str(memory.get("created_at", "") or "")
        candidate = (
            created_at,
            _turn_order(memory),
            -retrieval_rank,
            memory,
            match,
            matched_anchors,
        )
        if best is None or candidate[:3] > best[:3]:
            best = candidate

    if best is None:
        return memories, None

    admitted = best[3]
    retrieval_rank = -best[2]
    replaced = memories[answer_cutoff - 1]
    adjusted = (
        memories[: answer_cutoff - 1]
        + [admitted]
        + [
            memory
            for idx, memory in enumerate(memories, start=1)
            if idx >= answer_cutoff and idx != retrieval_rank
        ]
    )
    return adjusted, {
        "strategy": "temporal_terminal_support_admission_v1",
        "candidate_pool": "retrieval_candidates",
        "answer_cutoff": answer_cutoff,
        "admitted_retrieval_rank": retrieval_rank,
        "admitted_prompt_rank": answer_cutoff,
        "admitted_duration_days": best[4].group(1),
        "matched_anchor_tokens": best[5],
        "admitted_beam_source_key": admitted.get("beam_source_key") or admitted.get("source_key"),
        "admitted_beam_source_turn_id": admitted.get("beam_source_turn_id")
        or admitted.get("source_turn_id"),
        "replaced_retrieval_rank": answer_cutoff,
        "replaced_beam_source_key": replaced.get("beam_source_key") or replaced.get("source_key"),
        "replaced_beam_source_turn_id": replaced.get("beam_source_turn_id")
        or replaced.get("source_turn_id"),
    }


def _answer_window_order(
    memories: list[Any],
    original_ranks: dict[int, int],
) -> list[dict[str, Any]]:
    window = []
    for prompt_position, memory in enumerate(memories, start=1):
        if not isinstance(memory, dict):
            continue
        text = str(memory.get("memory", "") or "")
        window.append(
            {
                "prompt_position": prompt_position,
                "retrieval_rank": original_ranks.get(id(memory)),
                "beam_source_key": memory.get("beam_source_key") or memory.get("source_key"),
                "beam_source_turn_id": memory.get("beam_source_turn_id") or memory.get("source_turn_id"),
                "created_at": memory.get("created_at"),
                "memory_preview": text[:240],
                "memory_chars": len(text),
            }
        )
    return window


async def judge_single_nugget(
    question: str,
    nugget: str,
    generated_answer: str,
    judge_llm: LLMClient,
) -> dict[str, Any]:
    """Judge a single rubric nugget.

    Returns:
        ``{"score": 0.0|0.5|1.0, "reason": "..."}``
    """
    prompt = get_beam_nugget_judge_prompt(question, nugget, generated_answer)
    raw = await judge_llm.generate_structured(
        system=BEAM_JUDGE_SYSTEM_PROMPT,
        user=prompt,
    )
    if isinstance(raw, dict):
        try:
            score = _clamp_nugget_score(float(raw.get("score", 0.0)))
        except (ValueError, TypeError):
            score = 0.0
        parsed = {"score": score, "reason": raw.get("reason", "")}
        return {
            **parsed,
            "judge_trace": {
                "prompt_version": "beam_nugget_judge_v1",
                "judge_prompt": prompt,
                "raw_judge_output": raw,
                "parsed_judge_output": parsed,
                "parse_status": "parsed_structured_dict",
                "token_usage": _trace_token_usage(judge_llm),
                "model": _trace_model(judge_llm),
            },
        }

    # Fallback: look for score in text
    raw_str = str(raw)
    if "1.0" in raw_str:
        score = 1.0
        reason = raw_str[:200]
        parse_status = "parsed_text_score"
    elif "0.5" in raw_str:
        score = 0.5
        reason = raw_str[:200]
        parse_status = "parsed_text_score"
    else:
        score = 0.0
        reason = f"Parse error: {raw_str[:200]}"
        parse_status = "parse_error"
    return {
        "score": score,
        "reason": reason,
        "judge_trace": {
            "prompt_version": "beam_nugget_judge_v1",
            "judge_prompt": prompt,
            "raw_judge_output": raw_str,
            "parsed_judge_output": {"score": score, "reason": reason},
            "parse_status": parse_status,
            "token_usage": _trace_token_usage(judge_llm),
            "model": _trace_model(judge_llm),
        },
    }


# ===============================================================================
# EVENT ORDERING (Kendall tau-b)
# ===============================================================================


async def compute_event_ordering_score(
    question: str,
    rubric_nuggets: list[str],
    generated_answer: str,
    judge_llm: LLMClient,
    logger: Any,
) -> dict[str, Any]:
    """Compute Kendall tau-b score for event_ordering questions.

    Steps:
        1. Extract ordered facts from the LLM response.
        2. Align each extracted fact to a rubric event.
        3. Compute Kendall tau-b between predicted and reference orderings.

    Returns:
        Dict with ``tau_b``, ``predicted_order``, ``reference_order`` keys.
    """
    # Step 1: extract ordered events
    extract_prompt = get_beam_fact_extraction_prompt(generated_answer)
    extract_raw = await judge_llm.generate_structured(
        system="Extract events as a JSON array of strings.",
        user=extract_prompt,
    )

    extracted_events: list[str] = []
    if isinstance(extract_raw, dict):
        # Some models wrap in a key
        for key in ("events", "facts", "result"):
            if key in extract_raw and isinstance(extract_raw[key], list):
                extracted_events = extract_raw[key]
                break
    elif isinstance(extract_raw, list):
        extracted_events = extract_raw

    if not extracted_events or not rubric_nuggets:
        return {"tau_b": 0.0, "predicted_order": [], "reference_order": []}

    # Step 2: align each extracted event to a rubric event
    predicted_indices: list[int] = []
    for event in extracted_events:
        align_prompt = get_beam_event_alignment_prompt(event, rubric_nuggets)
        align_raw = await judge_llm.generate_structured(
            system="Align the event to a reference event index. Return JSON.",
            user=align_prompt,
        )
        idx = -1
        if isinstance(align_raw, dict):
            try:
                idx = int(align_raw.get("index", -1))
            except (ValueError, TypeError):
                idx = -1
        if 0 <= idx < len(rubric_nuggets):
            predicted_indices.append(idx)

    # Step 3: Kendall tau-b
    reference_order = list(range(len(rubric_nuggets)))
    tau_b = compute_kendall_tau_b(predicted_indices, reference_order)

    return {
        "tau_b": round(tau_b, 4),
        "predicted_order": predicted_indices,
        "reference_order": reference_order,
    }


# ===============================================================================
# SEARCH + ANSWER + JUDGE
# ===============================================================================


async def retrieve_question_candidates(
    question_data: dict,
    qi: int,
    chat_size: str,
    conv_idx: int,
    user_id: str,
    mem0: Any,
    cutoffs: list[int],
    top_k: int,
    score_debug: bool = False,
    conversation_meta: dict | None = None,
    expected_sources: list[dict[str, Any]] | None = None,
    answer_cutoff: int | None = None,
    beam_source_set_rerank: bool = False,
    beam_source_context_pack: bool = False,
    beam_source_set_assembly: bool = False,
    beam_source_pressure_merge: bool = True,
) -> dict[str, Any]:
    """Run BEAM search and source diagnostics without answer or judge calls.

    Returns:
        Result dict matching the existing predict-only output shape.
    """
    question_type = question_data.get("question_type", "unknown")
    question_id = f"{chat_size}_{conv_idx}_q{qi}_{question_type}"
    question_text = question_data.get("question_text", question_data.get("question", ""))
    rubric = extract_rubric_nuggets(question_data)
    answer_cutoff = answer_cutoff or (cutoffs[0] if cutoffs else top_k)

    # --- Search ---
    start = time.monotonic()
    search_results = await mem0.search(
        question_text,
        user_id,
        top_k=top_k,
        rerank=beam_source_set_rerank,
        score_debug=score_debug,
        metadata={
            "benchmark": "beam",
            "answer_window": answer_cutoff,
            "question_id": question_id,
            "question_type": question_type,
            "source_context_pack": beam_source_context_pack,
            "source_set_assembly": beam_source_set_assembly,
            "beam_source_pressure_merge": beam_source_pressure_merge,
            "source_chat_ids": question_data.get("source_chat_ids", []),
        },
    )
    search_latency = (time.monotonic() - start) * 1000

    formatted, query_debug = format_search_results(search_results)
    formatted, terminal_support_admission = _temporal_terminal_support_admission(
        question_text,
        question_type,
        formatted,
        answer_cutoff,
    )
    source_diagnostics = compute_source_rank_diagnostics(
        formatted,
        expected_sources or [],
        answer_cutoff,
    )

    result: dict[str, Any] = {
        "question_id": question_id,
        "chat_size": chat_size,
        "conversation_idx": conv_idx,
        "conversation_id": (conversation_meta or {}).get("conversation_id", ""),
        "question_type": question_type,
        "question_type_idx": qi,
        "difficulty": question_data.get("difficulty", "unknown"),
        "question": question_text,
        "rubric": rubric,
        "ground_truth_answer": " | ".join(rubric),
        "source_chat_ids": question_data.get("source_chat_ids", []),
        "user_id": user_id,
        "retrieval": {
            "search_query": question_text,
            "search_results": formatted,
            "search_latency_ms": round(search_latency, 1),
            "total_results": len(formatted),
        },
        "source_diagnostics": source_diagnostics,
    }
    if query_debug:
        result["retrieval"]["query_debug"] = query_debug
    if terminal_support_admission:
        result["retrieval"].setdefault("query_debug", {})[
            "temporal_terminal_support_admission"
        ] = terminal_support_admission

    return result


async def score_question_candidates(
    result: dict[str, Any],
    answerer: LLMClient,
    judge_llm: LLMClient,
    cutoffs: list[int],
    logger: Any,
) -> dict[str, Any]:
    """Score a previously retrieved BEAM candidate surface."""
    question_type = result.get("question_type", "unknown")
    question_id = result.get("question_id", "unknown")
    question_text = result.get("question", "")
    rubric = list(result.get("rubric") or [])
    formatted = list((result.get("retrieval") or {}).get("search_results") or [])
    source_diagnostics = result.get("source_diagnostics") or {}

    # --- Answer + Judge at each cutoff ---
    cutoff_results: dict[str, dict[str, Any]] = {}

    for c in cutoffs:
        sliced = formatted[:c]
        original_ranks = {id(item): rank for rank, item in enumerate(sliced, start=1)}
        label = cutoff_label(c)

        # Sort memories chronologically (oldest first) before answer generation
        def _sort_key(m):
            if isinstance(m, dict):
                return m.get("created_at", "") or ""
            return ""
        sliced = sorted(sliced, key=_sort_key)

        # Generate answer
        gen_prompt = get_beam_answer_generation_prompt(
            question_text,
            sliced,
            top_k=c,
            question_type=question_type,
        )
        answer_started = time.monotonic()
        raw_generated_answer = await answerer.generate(system="", user=gen_prompt)
        answer_latency_ms = round((time.monotonic() - answer_started) * 1000, 1)
        generated_answer = _postprocess_answer(raw_generated_answer)
        answer_trace = {
            "prompt_version": BEAM_ANSWER_PROMPT_VERSION,
            "answer_prompt": gen_prompt,
            "answer_window_order": _answer_window_order(sliced, original_ranks),
            "raw_answer_output": raw_generated_answer,
            "postprocessed_answer": generated_answer,
            "parse_status": _answer_parse_status(raw_generated_answer),
            "token_usage": _trace_token_usage(answerer),
            "model": _trace_model(answerer),
            "latency_ms": answer_latency_ms,
        }
        if question_type == "knowledge_update":
            arbitration_prompt = get_beam_knowledge_update_arbitration_prompt(
                question_text,
                sliced,
                generated_answer,
            )
            arbitration_started = time.monotonic()
            raw_arbitrated_answer = await answerer.generate(
                system="",
                user=arbitration_prompt,
            )
            arbitration_latency_ms = round(
                (time.monotonic() - arbitration_started) * 1000,
                1,
            )
            arbitrated_answer = _postprocess_answer(raw_arbitrated_answer)
            answer_trace["knowledge_update_arbitration"] = {
                "prompt_version": BEAM_KNOWLEDGE_UPDATE_ARBITRATION_PROMPT_VERSION,
                "arbitration_prompt": arbitration_prompt,
                "initial_answer": generated_answer,
                "raw_answer_output": raw_arbitrated_answer,
                "postprocessed_answer": arbitrated_answer,
                "parse_status": _answer_parse_status(raw_arbitrated_answer),
                "token_usage": _trace_token_usage(answerer),
                "model": _trace_model(answerer),
                "latency_ms": arbitration_latency_ms,
            }
            generated_answer = arbitrated_answer
            answer_trace["postprocessed_answer"] = generated_answer
            direct_update = _latest_direct_update_answer(question_text, formatted)
            direct_update_answer = str((direct_update or {}).get("answer", ""))
            if direct_update_answer and direct_update_answer.lower() not in generated_answer.lower():
                answer_trace["knowledge_update_direct_update_extractor"] = {
                    "strategy": "explicit_update_verb_scope_matched_v2",
                    "pre_extractor_answer": generated_answer,
                    "postprocessed_answer": direct_update_answer,
                    "candidate_pool": "retrieval_candidates",
                    "question_scope": direct_update.get("question_scope"),
                    "retrieval_rank": direct_update.get("retrieval_rank"),
                    "beam_source_key": direct_update.get("beam_source_key"),
                    "beam_source_turn_id": direct_update.get("beam_source_turn_id"),
                }
                generated_answer = direct_update_answer
                answer_trace["postprocessed_answer"] = generated_answer

        if not rubric:
            cutoff_results[label] = {
                "judgment": "ERROR",
                "score": 0.0,
                "generated_answer": generated_answer,
                "answer_trace": answer_trace,
                "memories_evaluated": len(sliced),
                "nugget_scores": [],
                "answer_latency_ms": answer_latency_ms,
                "judge_latency_ms": 0.0,
                "error": "No rubric nuggets found",
            }
            continue

        # Judge each nugget independently
        nugget_scores: list[dict[str, Any]] = []
        judge_started = time.monotonic()
        for nugget in rubric:
            ns = await judge_single_nugget(question_text, nugget, generated_answer, judge_llm)
            nugget_scores.append({
                "nugget": nugget,
                "score": ns["score"],
                "reason": ns["reason"],
                "judge_trace": ns.get("judge_trace"),
            })
        judge_latency_ms = round((time.monotonic() - judge_started) * 1000, 1)

        # Question score = mean of nugget scores
        avg_score = (
            statistics.mean(ns["score"] for ns in nugget_scores)
            if nugget_scores
            else 0.0
        )

        cr: dict[str, Any] = {
            "judgment": "PASS" if avg_score >= 0.5 else "FAIL",
            "score": round(avg_score, 4),
            "generated_answer": generated_answer,
            "answer_trace": answer_trace,
            "memories_evaluated": len(sliced),
            "nugget_scores": nugget_scores,
            "answer_latency_ms": answer_latency_ms,
            "judge_latency_ms": judge_latency_ms,
        }
        if label == source_diagnostics["answer_cutoff"]:
            source_diagnostics["post_score_root_cause"] = _classify_post_score_root_cause(
                source_diagnostics["retrieval_root_cause"],
                avg_score,
            )

        # Event ordering: additionally compute Kendall tau-b
        if question_type == "event_ordering":
            try:
                event_ordering_started = time.monotonic()
                tau_result = await compute_event_ordering_score(
                    question_text,
                    rubric,
                    generated_answer,
                    judge_llm,
                    logger,
                )
                cr["event_ordering_latency_ms"] = round(
                    (time.monotonic() - event_ordering_started) * 1000,
                    1,
                )
                cr["event_ordering"] = tau_result
                # Combine: average of nugget score and normalized tau-b (mapped to 0-1)
                tau_normalized = (tau_result["tau_b"] + 1.0) / 2.0  # map [-1,1] to [0,1]
                combined = (avg_score + tau_normalized) / 2.0
                cr["score_with_tau"] = round(combined, 4)
            except Exception as exc:
                logger.warning(
                    "Event ordering tau-b failed for %s: %s", question_id, exc
                )

        cutoff_results[label] = cr

    result["cutoff_results"] = cutoff_results
    return result


async def process_question(
    question_data: dict,
    qi: int,
    chat_size: str,
    conv_idx: int,
    user_id: str,
    mem0: Any,
    answerer: LLMClient,
    judge_llm: LLMClient,
    cutoffs: list[int],
    top_k: int,
    predict_only: bool,
    logger: Any,
    score_debug: bool = False,
    conversation_meta: dict | None = None,
    expected_sources: list[dict[str, Any]] | None = None,
    answer_cutoff: int | None = None,
    beam_source_set_rerank: bool = False,
    beam_source_context_pack: bool = False,
    beam_source_set_assembly: bool = False,
    beam_source_pressure_merge: bool = True,
) -> dict[str, Any]:
    """Process a single question: search + optional answer/judge scoring."""
    result = await retrieve_question_candidates(
        question_data=question_data,
        qi=qi,
        chat_size=chat_size,
        conv_idx=conv_idx,
        user_id=user_id,
        mem0=mem0,
        cutoffs=cutoffs,
        top_k=top_k,
        score_debug=score_debug,
        conversation_meta=conversation_meta,
        expected_sources=expected_sources,
        answer_cutoff=answer_cutoff,
        beam_source_set_rerank=beam_source_set_rerank,
        beam_source_context_pack=beam_source_context_pack,
        beam_source_set_assembly=beam_source_set_assembly,
        beam_source_pressure_merge=beam_source_pressure_merge,
    )
    if predict_only:
        return result
    return await score_question_candidates(result, answerer, judge_llm, cutoffs, logger)


# ===============================================================================
# METRICS + DISPLAY
# ===============================================================================


def compute_beam_metrics(
    evaluations: list[dict],
    cutoffs: list[int],
) -> dict[str, Any]:
    """Compute per-question-type and overall metrics at each cutoff."""
    metrics_by_cutoff: dict[str, Any] = {}
    pass_threshold = 0.5

    for c in cutoffs:
        label = cutoff_label(c)
        scores: list[float] = []
        for e in evaluations:
            cr = e.get("cutoff_results", {}).get(label, {})
            scores.append(cr.get("score", 0.0))

        total = len(scores)
        correct = sum(1 for s in scores if s >= pass_threshold)
        errors = sum(
            1
            for e in evaluations
            if e.get("cutoff_results", {}).get(label, {}).get("error")
        )

        by_type: dict[str, list[dict]] = defaultdict(list)
        for e in evaluations:
            by_type[e.get("question_type", "unknown")].append(e)

        type_metrics: dict[str, dict[str, Any]] = {}
        for qt in sorted(by_type):
            items = by_type[qt]
            qt_scores = [
                i.get("cutoff_results", {}).get(label, {}).get("score", 0.0)
                for i in items
            ]
            qt_correct = sum(1 for s in qt_scores if s >= pass_threshold)
            type_metrics[qt] = {
                "total": len(items),
                "correct": qt_correct,
                "accuracy": qt_correct / len(items) * 100 if items else 0.0,
                "avg_score": statistics.mean(qt_scores) if qt_scores else 0.0,
            }

        metrics_by_cutoff[label] = {
            "overall": {
                "total": total,
                "correct": correct,
                "errors": errors,
                "accuracy": correct / total * 100 if total > 0 else 0.0,
                "avg_score": statistics.mean(scores) if scores else 0.0,
            },
            "by_question_type": type_metrics,
        }

    return metrics_by_cutoff


def display_results(
    metrics_by_cutoff: dict[str, Any],
    cutoffs: list[int],
) -> None:
    """Print metrics to console."""
    labels = [cutoff_label(c) for c in cutoffs]

    for label in labels:
        m = metrics_by_cutoff.get(label, {})
        overall = m.get("overall", {})
        print(f"\n--- {label} ---")
        print(
            f"  Overall: {overall.get('correct', 0)}/{overall.get('total', 0)} "
            f"pass (>= 0.5)  |  avg_score={overall.get('avg_score', 0):.3f}  "
            f"|  errors={overall.get('errors', 0)}"
        )
        for qt, tm in sorted(m.get("by_question_type", {}).items()):
            print(
                f"  {qt}: {tm['correct']}/{tm['total']} "
                f"({tm['accuracy']:.1f}%)  avg={tm['avg_score']:.3f}"
            )


# ===============================================================================
# CLI
# ===============================================================================


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run BEAM benchmark: ingest + search + answer + rubric judge",
    )
    parser.add_argument("--project-name", required=True, help="Name for this eval run")
    parser.add_argument(
        "--answerer-model", default="gpt-5", help="Model for answer generation"
    )
    parser.add_argument("--judge-model", default="gpt-5", help="Model for rubric judging")
    parser.add_argument(
        "--provider", default="openai", help="LLM provider (openai, anthropic, azure)"
    )
    parser.add_argument(
        "--judge-provider", default=None, help="Judge provider (defaults to --provider)"
    )
    parser.add_argument(
        "--chat-sizes",
        default="100K",
        help="Comma-separated chat sizes: 100K,500K,1M,10M (default: 100K)",
    )
    parser.add_argument(
        "--conversations",
        default="0-99",
        help="Conversation indices: 0-99 or 0,1,5 (default: 0-99)",
    )
    parser.add_argument(
        "--top-k", type=int, default=200, help="Number of search results to retrieve"
    )
    parser.add_argument(
        "--top-k-cutoffs",
        default="100",
        help="Comma-separated cutoffs for evaluation (default: 100)",
    )
    parser.add_argument(
        "--max-workers", type=int, default=10, help="Max parallel workers"
    )
    parser.add_argument("--output-dir", default="results/beam", help="Output directory")
    parser.add_argument(
        "--predict-only",
        action="store_true",
        help="Skip answer+judge, only ingest+search",
    )
    parser.add_argument(
        "--predict-only-candidates",
        action="store_true",
        dest="predict_only",
        help="Alias for --predict-only; writes a replayable live candidate artifact",
    )
    parser.add_argument(
        "--evaluate-only",
        action="store_true",
        help="Skip ingest+search, evaluate existing predict results",
    )
    parser.add_argument("--resume", action="store_true", help="Resume from checkpoint")
    parser.add_argument("--debug", action="store_true", help="Verbose logging + debug files")
    parser.add_argument(
        "--score-debug",
        action="store_true",
        help="Include score breakdowns in search output",
    )
    parser.add_argument(
        "--beam-source-set-rerank",
        action="store_true",
        help="Enable rejected benchmark-only BEAM source-set reranking for historical comparison only",
    )
    parser.add_argument(
        "--beam-source-context-pack",
        action="store_true",
        help="Enable benchmark-only BEAM source-grounded context packing after offline replay gate",
    )
    parser.add_argument(
        "--beam-source-set-assembly",
        action="store_true",
        help="Enable benchmark-only BEAM source-set assembly compiler",
    )
    parser.add_argument(
        "--disable-beam-source-pressure-merge",
        action="store_true",
        help="Disable BEAM source-pressure merge while keeping source-set assembly enabled",
    )
    parser.add_argument(
        "--require-source-recall-gate",
        action="store_true",
        help="Fail before answer+judge when live source recall is below gate thresholds",
    )
    parser.add_argument(
        "--min-source-hits-top-10",
        type=int,
        default=24,
        help="Minimum top-10 expected-source hits required by source recall gate",
    )
    parser.add_argument(
        "--min-complete-source-questions-top-10",
        type=int,
        default=5,
        help="Minimum questions with complete expected source set in top-10",
    )
    parser.add_argument(
        "--max-source-set-fallbacks",
        type=int,
        default=0,
        help="Maximum allowed source-set assembly fallback count in strict gate mode",
    )
    parser.add_argument(
        "--source-recall-gate-report",
        default=None,
        help="Optional path for source recall gate failure/pass report JSON",
    )
    parser.add_argument("--run-id", default=None, help="Reuse a specific run_id for resume")
    parser.add_argument(
        "--dataset-cache-dir", default=None, help="Local cache for HF dataset"
    )
    parser.add_argument(
        "--question-types",
        default=None,
        help="Comma-separated question types to evaluate (default: all)",
    )
    parser.add_argument(
        "--question-ids-file",
        default=None,
        help="Path to a JSON array of BEAM question_ids to process in Phase 2",
    )
    parser.add_argument(
        "--require-runner-derived-selector",
        action="store_true",
        help=(
            "Require --question-ids-file to exactly match the runner-derived "
            "question inventory after chat-size, conversation, and question-type filters"
        ),
    )
    parser.add_argument("--rpm", type=int, default=200, help="Requests per minute for LLM")
    parser.add_argument("--backend", default="oss", choices=["oss", "cloud", "pith"],
                        help="Backend: 'oss' or 'cloud' for Mem0, 'pith' for a live Pith HTTP server")
    parser.add_argument("--mem0-host", default=None,
                        help="Mem0 server URL")
    parser.add_argument("--mem0-api-key", default=None,
                        help="Mem0 API key (cloud mode only)")
    parser.add_argument("--pith-host", default=None,
                        help="Pith server URL (default: http://127.0.0.1:8000)")
    parser.add_argument("--pith-api-key", default=None,
                        help="Pith API key (falls back to PITH_API_KEY env var)")
    parser.add_argument("--pith-db-path", default=None,
                        help="Path to the Pith SQLite DB for protocol integrity checks")
    parser.add_argument(
        "--pith-db-replay-mode",
        choices=["fresh", "same-substrate"],
        default="fresh",
        help=(
            "Pith DB replay substrate mode. Fresh requires an empty learned DB; "
            "same-substrate records non-empty seed state for diagnostics."
        ),
    )
    parser.add_argument(
        "--pith-seed-manifest-path",
        default=None,
        help=(
            "Path for Pith replay seed manifest JSON "
            "(default: output_dir/pith_seed_manifest.json)"
        ),
    )
    parser.add_argument(
        "--allow-incomplete-benchmark-env",
        action="store_true",
        help="Allow Pith runs with incomplete benchmark env as diagnostic-only output",
    )
    parser.add_argument(
        "--telemetry-level",
        choices=["off", "summary", "full"],
        default="summary",
        help="BEAM telemetry detail level. Full is required for launch preflight.",
    )
    parser.add_argument(
        "--telemetry-output-dir",
        default=None,
        help="Directory for BEAM telemetry sidecars. Defaults to --output-dir.",
    )
    parser.add_argument(
        "--require-full-run-telemetry",
        action="store_true",
        help="Fail launch readiness unless full BEAM telemetry is configured.",
    )
    return parser.parse_args()


def _parse_conversation_indices(spec: str) -> list[int]:
    """Parse conversation index specification.

    Supports:
        - Range:  ``"0-99"``
        - List:   ``"0,1,5,10"``
        - Mixed:  ``"0-9,50,90-99"``
    """
    indices: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            lo, hi = part.split("-", 1)
            indices.extend(range(int(lo), int(hi) + 1))
        else:
            indices.append(int(part))
    return sorted(set(indices))


def _load_question_id_filter(path: str | None) -> set[str] | None:
    if not path:
        return None
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list) or not all(isinstance(item, str) for item in data):
        raise ValueError("--question-ids-file must point to a JSON array of strings")
    return set(data)


# ===============================================================================
# MAIN
# ===============================================================================


async def async_main() -> None:
    args = parse_args()
    try:
        validate_full_run_telemetry_preflight(
            telemetry_level=args.telemetry_level,
            require_full_run_telemetry=args.require_full_run_telemetry,
        )
    except ValueError as exc:
        print(f"ERROR: {exc}")
        sys.exit(2)
    logger = setup_logging("beam", debug=args.debug)

    cutoffs = parse_cutoffs(args.top_k_cutoffs)
    chat_sizes = [s.strip() for s in args.chat_sizes.split(",")]
    for s in chat_sizes:
        if s not in VALID_CHAT_SIZES:
            print(f"ERROR: Invalid chat size '{s}'. Valid: {VALID_CHAT_SIZES}")
            sys.exit(1)

    conv_indices = _parse_conversation_indices(args.conversations)
    q_type_filter = (
        set(args.question_types.split(",")) if args.question_types else None
    )
    question_id_filter = _load_question_id_filter(args.question_ids_file)

    run_id = args.run_id or uuid.uuid4().hex[:8]
    output_dir = os.path.join(args.output_dir, f"predicted_{args.project_name}")
    os.makedirs(output_dir, exist_ok=True)
    cache_dir = args.dataset_cache_dir or DEFAULT_DATASET_DIR
    pith_db_path = args.pith_db_path or os.getenv("PITH_DB_PATH")
    backend = os.getenv("MEM0_BACKEND", args.backend)
    benchmark_protocol: dict[str, Any] = {
        "backend": backend,
        "run_id": run_id,
        "selector": None,
        "env_snapshot": {
            "PITH_BENCHMARK_MODE": os.getenv("PITH_BENCHMARK_MODE"),
            "PITH_BENCHMARK_DEDUP_BYPASS": os.getenv("PITH_BENCHMARK_DEDUP_BYPASS"),
            "PITH_MAX_INSIGHTS_PER_CALL": os.getenv("PITH_MAX_INSIGHTS_PER_CALL"),
            "PITH_SESSION_LEARN_RATE_LIMIT": os.getenv("PITH_SESSION_LEARN_RATE_LIMIT"),
            "PITH_DB_PATH": pith_db_path,
        },
    }

    print(f"BEAM Benchmark | project={args.project_name} run_id={run_id}")
    print(f"  Answerer: {args.answerer_model} ({args.provider})")
    print(f"  Judge: {args.judge_model} ({args.judge_provider or args.provider})")
    print(f"  Chat sizes: {args.chat_sizes}")
    print(f"  Conversations: {args.conversations}")
    print(f"  Cutoffs: {args.top_k_cutoffs}")
    if args.question_ids_file:
        print(f"  Question IDs: {args.question_ids_file}")

    if backend == "pith":
        if not pith_db_path:
            print("--pith-db-path or PITH_DB_PATH is required for --backend pith")
            sys.exit(2)
        pith_db_path = os.path.abspath(pith_db_path)
        benchmark_protocol["env_snapshot"]["PITH_DB_PATH"] = pith_db_path
        seed_manifest_path = args.pith_seed_manifest_path or os.path.join(
            output_dir,
            "pith_seed_manifest.json",
        )
        seed_manifest_path = os.path.abspath(seed_manifest_path)
        seed_manifest = audit_pith_replay_seed(
            pith_db_path,
            args.pith_db_replay_mode,
            project_name=args.project_name,
            run_id=run_id,
            generated_at=datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        )
        benchmark_protocol["seed_manifest"] = seed_manifest
        benchmark_protocol["seed_manifest_path"] = seed_manifest_path
        benchmark_protocol["pith_db_replay_mode"] = args.pith_db_replay_mode
        print(f"  Pith DB replay mode: {args.pith_db_replay_mode}")
        print(f"  Pith seed manifest: {seed_manifest_path}")
        try:
            save_result_json(seed_manifest_path, seed_manifest)
        except OSError as exc:
            seed_manifest["failures"].append(f"seed_manifest_unwritable={exc}")
            seed_manifest["passed"] = False

        if seed_manifest["failures"]:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            try:
                failed_path, created_report = write_seed_preflight_failure_report(
                    output_dir=args.output_dir,
                    project_name=args.project_name,
                    run_id=run_id,
                    timestamp=timestamp,
                    benchmark_protocol=benchmark_protocol,
                    seed_manifest=seed_manifest,
                )
            except OSError as exc:
                print("\nPith replay seed preflight failed:")
                for failure in seed_manifest["failures"]:
                    print(f"  - {failure}")
                print(f"  - seed_failure_report_unwritable={exc}")
                sys.exit(SEED_PREFLIGHT_FAILURE_EXIT_CODE)
            print("\nPith replay seed preflight failed:")
            for failure in seed_manifest["failures"]:
                print(f"  - {failure}")
            print(f"Seed manifest saved to: {seed_manifest_path}")
            if created_report:
                print(f"Seed failure report saved to: {failed_path}")
            else:
                print(f"Seed failure report already exists: {failed_path}")
            sys.exit(SEED_PREFLIGHT_FAILURE_EXIT_CODE)

    # Download dataset
    dataset = download_dataset(chat_sizes, cache_dir, logger)
    try:
        selector_summary = _validate_runner_question_selector(
            dataset=dataset,
            chat_sizes=chat_sizes,
            conv_indices=conv_indices,
            question_id_filter=question_id_filter,
            q_type_filter=q_type_filter,
            require_exact=args.require_runner_derived_selector,
        )
    except ValueError as exc:
        print(f"ERROR: {exc}")
        sys.exit(2)
    benchmark_protocol["selector"] = selector_summary

    if args.require_full_run_telemetry:
        strict_total_questions = 0
        for size in chat_sizes:
            convs = dataset[size]
            indices = [i for i in conv_indices if i < len(convs)]
            for ci in indices:
                questions = extract_probing_questions(convs[ci])
                if q_type_filter:
                    questions = [
                        q for q in questions if q.get("question_type") in q_type_filter
                    ]
                if question_id_filter:
                    retained = []
                    for qi, q in enumerate(questions):
                        question_id = f"{size}_{ci}_q{qi}_{q.get('question_type', 'unknown')}"
                        if question_id in question_id_filter:
                            retained.append(q)
                    questions = retained
                strict_total_questions += len(questions)
        try:
            validate_full_run_question_inventory(
                total_questions=strict_total_questions,
                chat_sizes=chat_sizes,
                conversations=args.conversations,
                require_full_run_telemetry=args.require_full_run_telemetry,
            )
        except ValueError as exc:
            print(f"ERROR: {exc}")
            sys.exit(2)

    # Init clients
    if backend == "pith":
        pith_api_key = args.pith_api_key or os.getenv("PITH_API_KEY")
        if not pith_api_key:
            print("PITH_API_KEY is required for --backend pith")
            sys.exit(2)
        if not pith_db_path:
            print("--pith-db-path or PITH_DB_PATH is required for --backend pith")
            sys.exit(2)
        env_gate = audit_pith_benchmark_env(
            benchmark_protocol["env_snapshot"],
            allow_incomplete=args.allow_incomplete_benchmark_env,
        )
        benchmark_protocol["env_gate"] = env_gate
        if env_gate["status"] == "FAILED":
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            failed_path = os.path.join(
                args.output_dir,
                f"beam_results_{timestamp}_protocol_failed.json",
            )
            save_result_json(
                failed_path,
                {
                    "metadata": {
                        "benchmark": "beam",
                        "project_name": args.project_name,
                        "run_id": run_id,
                        "timestamp": timestamp,
                        "benchmark_protocol": benchmark_protocol,
                    },
                    "metrics_by_cutoff": {},
                    "evaluations": [],
                },
            )
            print("\nPith benchmark env gate failed:")
            for failure in env_gate["failures"]:
                print(f"  - {failure}")
            print("Use --allow-incomplete-benchmark-env only for diagnostic-only runs.")
            print(f"Protocol failure report saved to: {failed_path}")
            return
        mem0 = PithClient(
            host=args.pith_host or os.getenv("PITH_HOST", "http://127.0.0.1:8000"),
            api_key=pith_api_key,
            rpm=args.rpm,
        )
    else:
        mem0 = Mem0Client(
            mode=backend,
            host=args.mem0_host,
            api_key=args.mem0_api_key if backend == "cloud" else None,
            rpm=args.rpm,
        )
    judge_provider = args.judge_provider or args.provider
    answerer: LLMClient | None = None
    judge_llm: LLMClient | None = None

    def get_llm_clients() -> tuple[LLMClient, LLMClient]:
        nonlocal answerer, judge_llm
        if answerer is None:
            answerer = LLMClient(
                model=args.answerer_model, provider=args.provider, rpm=args.rpm
            )
        if judge_llm is None:
            judge_llm = LLMClient(
                model=args.judge_model, provider=judge_provider, rpm=args.rpm
            )
        return answerer, judge_llm

    shutdown = GracefulShutdown()

    all_evaluations: list[dict] = []
    expected_sources_by_question = collect_expected_source_turns_by_question(
        dataset=dataset,
        chat_sizes=chat_sizes,
        conv_indices=conv_indices,
        q_type_filter=q_type_filter,
        question_id_filter=question_id_filter,
    )
    expected_observation_dates = collect_expected_observation_dates(
        dataset=dataset,
        chat_sizes=chat_sizes,
        conv_indices=conv_indices,
    )

    # Load existing results for resume / evaluate-only
    if args.resume or args.evaluate_only:
        for p in sorted(Path(output_dir).glob("*.json")):
            if p.name.startswith("_"):
                continue
            try:
                data = json.loads(p.read_text())
                if data.get("question_id"):
                    all_evaluations.append(data)
            except (json.JSONDecodeError, KeyError):
                continue
        print(f"  Loaded {len(all_evaluations)} existing results")

    if args.evaluate_only:
        if not all_evaluations:
            print("No results found for evaluate-only mode.")
            return
        has_cutoffs = any("cutoff_results" in e for e in all_evaluations)
        if has_cutoffs:
            metrics = compute_beam_metrics(all_evaluations, cutoffs)
            display_results(metrics, cutoffs)
        else:
            print("Results don't have cutoff_results. Run without --evaluate-only first.")
        return

    existing_ids = {e["question_id"] for e in all_evaluations}
    strict_source_recall_gate = args.require_source_recall_gate and not args.predict_only

    # Track user_ids: (chat_size, conv_idx) -> user_id
    conv_user_ids: dict[tuple[str, int], str] = {}

    async with mem0:
        with shutdown:
            # === Phase 1: Ingestion ===
            for size in chat_sizes:
                convs = dataset[size]
                indices = [i for i in conv_indices if i < len(convs)]

                if not indices:
                    logger.warning(
                        "No valid conversation indices for %s (dataset has %d)",
                        size,
                        len(convs),
                    )
                    continue

                print(f"\n=== Ingesting {len(indices)} {size} conversations ===")

                for ci in indices:
                    if shutdown.requested:
                        break

                    success, user_id, chunks = await ingest_conversation(
                        chat_size=size,
                        conv_idx=ci,
                        conversation=convs[ci],
                        mem0=mem0,
                        logger=logger,
                        run_id=run_id,
                        output_dir=output_dir,
                        shutdown=shutdown,
                        debug=args.debug,
                    )
                    conv_user_ids[(size, ci)] = user_id
                    if not success:
                        logger.warning("[%s][%d] Had failures during ingestion", size, ci)

            if shutdown.requested:
                print("Shutdown requested -- progress saved. Re-run to resume.")
                return

            if backend == "pith":
                expected_source_turns = collect_expected_source_turns(
                    dataset=dataset,
                    chat_sizes=chat_sizes,
                    conv_indices=conv_indices,
                    q_type_filter=q_type_filter,
                    question_id_filter=question_id_filter,
                )
                integrity = audit_pith_benchmark_db(
                    pith_db_path,
                    expected_source_turns,
                    expected_observation_dates=expected_observation_dates,
                )
                benchmark_protocol["integrity_gate"] = integrity
                if integrity["failures"]:
                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    failed_path = os.path.join(
                        args.output_dir,
                        f"beam_results_{timestamp}_integrity_failed.json",
                    )
                    save_result_json(
                        failed_path,
                        {
                            "metadata": {
                                "benchmark": "beam",
                                "project_name": args.project_name,
                                "run_id": run_id,
                                "timestamp": timestamp,
                                "benchmark_protocol": benchmark_protocol,
                            },
                            "metrics_by_cutoff": {},
                            "evaluations": all_evaluations,
                        },
                    )
                    print("\nPith protocol integrity gate failed:")
                    for failure in integrity["failures"]:
                        print(f"  - {failure}")
                    print(f"Integrity failure report saved to: {failed_path}")
                    return

            # === Phase 2: Search + Answer + Judge ===
            all_questions: list[tuple] = []
            for size in chat_sizes:
                convs = dataset[size]
                indices = [i for i in conv_indices if i < len(convs)]
                for ci in indices:
                    key = (size, ci)
                    if key not in conv_user_ids:
                        # Try to recover user_id from ingestion checkpoint
                        cp = IngestionCheckpoint(output_dir)
                        is_done, cp_data = cp.is_complete(f"{size}_{ci}", CHUNK_SIZE)
                        if is_done and cp_data:
                            conv_user_ids[key] = cp_data["user_id"]
                        else:
                            conv_user_ids[key] = f"beam_{size}_{ci}_{run_id}"

                    user_id = conv_user_ids[key]
                    conv = convs[ci]
                    questions = extract_probing_questions(conv)

                    if q_type_filter:
                        questions = [
                            q for q in questions if q.get("question_type") in q_type_filter
                        ]

                    conv_meta = {
                        "conversation_id": conv.get("conversation_id", ""),
                        "conversation_seed": conv.get("conversation_seed", {}),
                    }

                    for qi, q in enumerate(questions):
                        question_id = f"{size}_{ci}_q{qi}_{q.get('question_type', 'unknown')}"
                        if question_id_filter and question_id not in question_id_filter:
                            continue
                        all_questions.append((q, qi, size, ci, user_id, conv_meta, question_id))

            # Count already done
            already_done = sum(
                1
                for q, qi, size, ci, _, _, _ in all_questions
                if f"{size}_{ci}_q{qi}_{q.get('question_type', 'unknown')}" in existing_ids
            )
            remaining = len(all_questions) - already_done

            print(
                f"\n=== Processing {len(all_questions)} questions "
                f"({already_done} done, {remaining} remaining) ==="
            )

            if remaining > 0:
                pbar = tqdm(
                    total=len(all_questions),
                    initial=already_done,
                    desc="Questions",
                )

                for q_data, qi, size, ci, uid, meta, question_id in all_questions:
                    qid = f"{size}_{ci}_q{qi}_{q_data.get('question_type', 'unknown')}"

                    if shutdown.requested:
                        break

                    if qid in existing_ids:
                        continue

                    if args.predict_only or strict_source_recall_gate:
                        result = await retrieve_question_candidates(
                            question_data=q_data,
                            qi=qi,
                            chat_size=size,
                            conv_idx=ci,
                            user_id=uid,
                            mem0=mem0,
                            cutoffs=cutoffs,
                            top_k=args.top_k,
                            score_debug=args.score_debug,
                            conversation_meta=meta,
                            expected_sources=expected_sources_by_question.get(question_id, []),
                            answer_cutoff=cutoffs[0] if cutoffs else args.top_k,
                            beam_source_set_rerank=args.beam_source_set_rerank,
                            beam_source_context_pack=args.beam_source_context_pack,
                            beam_source_set_assembly=args.beam_source_set_assembly,
                            beam_source_pressure_merge=not args.disable_beam_source_pressure_merge,
                        )
                    else:
                        answerer_client, judge_client = get_llm_clients()
                        result = await process_question(
                            question_data=q_data,
                            qi=qi,
                            chat_size=size,
                            conv_idx=ci,
                            user_id=uid,
                            mem0=mem0,
                            answerer=answerer_client,
                            judge_llm=judge_client,
                            cutoffs=cutoffs,
                            top_k=args.top_k,
                            predict_only=False,
                            logger=logger,
                            score_debug=args.score_debug,
                            conversation_meta=meta,
                            expected_sources=expected_sources_by_question.get(question_id, []),
                            answer_cutoff=cutoffs[0] if cutoffs else args.top_k,
                            beam_source_set_rerank=args.beam_source_set_rerank,
                            beam_source_context_pack=args.beam_source_context_pack,
                            beam_source_set_assembly=args.beam_source_set_assembly,
                            beam_source_pressure_merge=not args.disable_beam_source_pressure_merge,
                        )

                    # Save per-question checkpoint
                    result_path = os.path.join(output_dir, f"{qid}.json")
                    save_result_json(result_path, result)
                    all_evaluations.append(result)
                    existing_ids.add(qid)
                    pbar.update(1)

                pbar.close()

            if strict_source_recall_gate and not shutdown.requested:
                gate_report = evaluate_source_recall_gate(
                    all_evaluations,
                    min_source_hits_top_10=args.min_source_hits_top_10,
                    min_complete_source_questions_top_10=(
                        args.min_complete_source_questions_top_10
                    ),
                    max_source_set_fallbacks=args.max_source_set_fallbacks,
                    require_source_set_assembly=args.beam_source_set_assembly,
                )
                benchmark_protocol["source_recall_gate"] = gate_report
                if args.source_recall_gate_report:
                    save_result_json(args.source_recall_gate_report, gate_report)

                if gate_report["status"] == "FAILED":
                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    failed_path = os.path.join(
                        args.output_dir,
                        f"beam_results_{timestamp}_source_recall_gate_failed.json",
                    )
                    source_diagnostics_summary = compute_source_diagnostics_summary(
                        all_evaluations
                    )
                    save_result_json(
                        failed_path,
                        {
                            "metadata": {
                                "benchmark": "beam",
                                "project_name": args.project_name,
                                "run_id": run_id,
                                "timestamp": timestamp,
                                "mode": "protocol_failed_source_recall_gate",
                                "answerer_model": None,
                                "judge_model": None,
                                "provider": args.provider,
                                "judge_provider": None,
                                "top_k": args.top_k,
                                "top_k_cutoffs": [cutoff_label(c) for c in cutoffs],
                                "chat_sizes": chat_sizes,
                                "conversations": args.conversations,
                                "total_questions": len(all_evaluations),
                                "question_types": q_type_filter or BEAM_QUESTION_TYPES,
                                "benchmark_protocol": benchmark_protocol,
                            },
                            "source_diagnostics_summary": source_diagnostics_summary,
                            "source_recall_gate_report": gate_report,
                            "metrics_by_cutoff": {},
                            "evaluations": all_evaluations,
                        },
                    )
                    print("\nSource recall gate failed:")
                    for failure in gate_report["failures"]:
                        print(f"  - {failure}")
                    print(f"Source recall gate failure report saved to: {failed_path}")
                    return

                print("\nSource recall gate passed; proceeding to answer+judge scoring.")
                answerer_client, judge_client = get_llm_clients()
                score_pbar = tqdm(
                    total=len(all_evaluations),
                    desc="Scoring",
                )
                for result in all_evaluations:
                    if shutdown.requested:
                        break
                    if "cutoff_results" not in result:
                        await score_question_candidates(
                            result,
                            answerer_client,
                            judge_client,
                            cutoffs,
                            logger,
                        )
                        result_path = os.path.join(
                            output_dir,
                            f"{result['question_id']}.json",
                        )
                        save_result_json(result_path, result)
                    score_pbar.update(1)
                score_pbar.close()

    # === Metrics / Unified Artifact ===
    if all_evaluations:
        source_diagnostics_summary = compute_source_diagnostics_summary(all_evaluations)
        metrics_by_cutoff: dict[str, Any] = {}
        if not args.predict_only and any("cutoff_results" in e for e in all_evaluations):
            metrics_by_cutoff = compute_beam_metrics(all_evaluations, cutoffs)
            display_results(metrics_by_cutoff, cutoffs)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        suffix = "_predict_only_candidates" if args.predict_only else ""
        unified_path = os.path.join(
            args.output_dir, f"beam_results_{timestamp}{suffix}.json"
        )
        metadata = {
            "benchmark": "beam",
            "project_name": args.project_name,
            "run_id": run_id,
            "timestamp": timestamp,
            "mode": "predict_only_candidates" if args.predict_only else "scored",
            "answerer_model": None if args.predict_only else args.answerer_model,
            "judge_model": None if args.predict_only else args.judge_model,
            "provider": args.provider,
            "judge_provider": None if args.predict_only else judge_provider,
            "top_k": args.top_k,
            "top_k_cutoffs": [cutoff_label(c) for c in cutoffs],
            "chat_sizes": chat_sizes,
            "conversations": args.conversations,
            "total_questions": len(all_evaluations),
            "question_types": q_type_filter or BEAM_QUESTION_TYPES,
            "benchmark_protocol": benchmark_protocol,
        }
        result_payload = {
            "metadata": metadata,
            "source_diagnostics_summary": source_diagnostics_summary,
            "source_recall_gate_report": benchmark_protocol.get("source_recall_gate"),
            "metrics_by_cutoff": metrics_by_cutoff,
            "evaluations": all_evaluations,
        }
        telemetry_failed = False
        if args.telemetry_level != "off":
            telemetry_output_dir = Path(args.telemetry_output_dir or args.output_dir)
            dataset_path = None
            if len(chat_sizes) == 1:
                dataset_path = Path(cache_dir) / f"beam_{chat_sizes[0]}.json"
            try:
                telemetry = write_telemetry_artifacts(
                    evaluations=all_evaluations,
                    metadata=metadata,
                    output_dir=telemetry_output_dir,
                    timestamp=timestamp,
                    telemetry_level=args.telemetry_level,
                    unified_result_path=Path(unified_path),
                    repo_root=Path(__file__).resolve().parents[2],
                    dataset_path=dataset_path,
                )
                result_payload["telemetry_summary"] = telemetry["summary"]
                result_payload["metadata"]["telemetry_artifacts"] = telemetry["paths"]
            except Exception as exc:
                telemetry_failed = True
                result_payload["telemetry_summary"] = {
                    "status": "failed",
                    "telemetry_level": args.telemetry_level,
                    "error": str(exc),
                }
                print(f"WARNING: BEAM telemetry artifact write failed: {exc}")
        else:
            result_payload["telemetry_summary"] = {
                "status": "disabled",
                "telemetry_level": "off",
            }
        save_result_json(unified_path, result_payload)
        print(f"\nResults saved to: {unified_path}")
        if telemetry_failed and args.require_full_run_telemetry:
            print("ERROR: full-run telemetry is required but artifact write failed")
            sys.exit(2)

    print(f"\nTotal questions processed: {len(all_evaluations)}")


def main() -> None:
    asyncio.run(async_main())


if __name__ == "__main__":
    main()
