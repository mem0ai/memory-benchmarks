"""Async client for running BEAM against a live Pith HTTP server.

Initial spike scope:
- Preserve the existing BEAM harness shape (`add`, `search`, async context manager)
- Use direct HTTP with `X-API-Key`
- Scope ingestion and retrieval by `agent_id=user_id`
- Query via `/conversation_turn` because the public `/pith_search` contract does
  not currently expose agent scoping
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import sqlite3
import time
from pathlib import Path
from typing import Any

import aiohttp
from aiolimiter import AsyncLimiter

from benchmarks.beam.source_set_assembly import (
    assemble_beam_source_set_context,
    choose_beam_answer_window_challenger,
    evaluate_beam_answer_window_metrics_for_candidates,
    merge_beam_late_source_pressure,
)

logger = logging.getLogger(__name__)

_BEAM_CONTEXT_MAX_FACETS = 6
_BEAM_CONTEXT_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "this",
        "that",
        "have",
        "what",
        "when",
        "where",
        "which",
        "through",
        "across",
        "only",
        "project",
    }
)
_BEAM_ENDPOINT_STOPWORDS = _BEAM_CONTEXT_STOPWORDS | frozenset(
    {
        "based",
        "between",
        "completing",
        "currently",
        "days",
        "does",
        "finishing",
        "from",
        "have",
        "many",
        "onto",
        "passed",
        "period",
        "tests",
        "then",
        "there",
        "weeks",
        "were",
    }
)
_BEAM_RECALL_REPAIR_MAX_QUERIES = 3
_BEAM_RECALL_REPAIR_TOP_K = 12
_BEAM_RECALL_REPAIR_RRF_K = 60
_BEAM_VERBATIM_FRAGMENT_LIMIT = 2
_BEAM_VERBATIM_FRAGMENT_CHARS = 500
_BEAM_SUMMARY_GENERIC_TERMS = frozenset(
    {
        "summary",
        "summarize",
        "comprehensive",
        "provide",
        "give",
        "include",
        "including",
        "across",
        "discussion",
        "discussions",
        "handled",
        "learned",
    }
)
_BEAM_SUMMARY_TIMELINE_TERMS = frozenset(
    {
        "timeline",
        "development",
        "developed",
        "progress",
        "progressed",
        "implemented",
        "implementation",
        "milestone",
        "milestones",
        "later",
        "early",
    }
)
_BEAM_SUMMARY_SECURITY_TERMS = frozenset(
    {
        "security",
        "secure",
        "privacy",
        "auth",
        "authentication",
        "login",
        "database",
        "sqlite",
        "migration",
        "permission",
        "permissions",
        "risk",
        "risks",
    }
)
_BEAM_SUMMARY_DOC_TERMS = frozenset(
    {
        "documentation",
        "document",
        "docs",
        "readme",
        "notes",
        "writeup",
        "effort",
        "efforts",
    }
)
_BEAM_SUMMARY_FACET_TERMS = (
    _BEAM_SUMMARY_TIMELINE_TERMS
    | _BEAM_SUMMARY_SECURITY_TERMS
    | _BEAM_SUMMARY_DOC_TERMS
)


class PithClient:
    """Thin async client that matches the Mem0 runner contract."""

    _beam_companion_identity_cache: dict[tuple[str, str, tuple[str, ...], str], dict[str, Any]] = {}

    def __init__(
        self,
        host: str = "http://127.0.0.1:8000",
        api_key: str | None = None,
        rpm: int = 60,
        max_retries: int = 3,
        retry_delay: float = 2.0,
    ) -> None:
        self.host = host.rstrip("/")
        self.api_key = api_key or ""
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self.limiter = AsyncLimiter(max_rate=rpm, time_period=60)
        self._session: aiohttp.ClientSession | None = None
        self._session_ids: dict[str, str] = {}

    async def _get_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            headers = {
                "Content-Type": "application/json",
                "X-API-Key": self.api_key,
            }
            timeout = aiohttp.ClientTimeout(total=180)
            self._session = aiohttp.ClientSession(headers=headers, timeout=timeout)
        return self._session

    async def close(self) -> None:
        if self._session and not self._session.closed:
            await self._session.close()

    async def __aenter__(self) -> "PithClient":
        await self._get_session()
        return self

    async def __aexit__(self, *exc: Any) -> None:
        await self.close()

    async def _post(self, path: str, payload: dict[str, Any], timeout_s: int = 180) -> dict[str, Any]:
        session = await self._get_session()
        timeout = aiohttp.ClientTimeout(total=timeout_s)
        async with self.limiter:
            async with session.post(f"{self.host}{path}", json=payload, timeout=timeout) as resp:
                resp.raise_for_status()
                return await resp.json()

    async def _ensure_session(self, user_id: str) -> str | None:
        existing = self._session_ids.get(user_id)
        if existing:
            return existing

        payload = {
            "context_hint": f"beam_ingest_{user_id}",
            "agent_id": user_id,
            "platform_hint": "memory-benchmarks",
        }
        for attempt in range(self.max_retries):
            try:
                data = await self._post("/session_start", payload, timeout_s=30)
                session = data.get("session", data) if isinstance(data, dict) else {}
                session_id = session.get("session_id") if isinstance(session, dict) else None
                if session_id:
                    self._session_ids[user_id] = session_id
                    return session_id
                logger.warning(
                    "SESSION_START returned no session_id for user=%s (top-level keys=%s)",
                    user_id,
                    sorted(list(data.keys())) if isinstance(data, dict) else type(data).__name__,
                )
                return None
            except Exception as exc:
                logger.warning(
                    "SESSION_START attempt %d/%d failed (user=%s): %s",
                    attempt + 1,
                    self.max_retries,
                    user_id,
                    str(exc)[:200],
                )
                if attempt < self.max_retries - 1:
                    await asyncio.sleep(self.retry_delay * (attempt + 1))
        return None

    @staticmethod
    def _beam_observed_marker(
        source_key: str | None,
        turn_id: str | None = None,
        role: str | None = None,
    ) -> str:
        """Build a parseable benchmark-private source identity marker."""
        if not source_key:
            return ""
        parts = [f"[observed:{source_key}"]
        if turn_id:
            parts.append(f"turn={turn_id}")
        if role:
            parts.append(f"role={role}")
        return f"{' '.join(parts)}]"

    @staticmethod
    def _source_extracted_concepts(
        messages: list[dict[str, Any]],
        observation_date: str | None = None,
        timestamp: int | None = None,
    ) -> list[dict[str, Any]]:
        """Materialize each BEAM source message with benchmark-visible time metadata."""
        concepts: list[dict[str, Any]] = []
        for msg in messages:
            content = (msg.get("content") or "").strip()
            if len(content) < 30:
                continue
            source_key = msg.get("beam_source_key")
            source_turn_id = msg.get("beam_source_turn_id")
            source_role = msg.get("beam_source_role") or msg.get("role", "user")
            evidence_text = content[:200]
            source_marker = PithClient._beam_observed_marker(
                str(source_key) if source_key else None,
                str(source_turn_id) if source_turn_id else None,
                str(source_role) if source_role else None,
            )
            if source_marker:
                evidence_text = f"{source_marker} {evidence_text}"
            concept: dict[str, Any] = {
                "summary": content[:500],
                "confidence": 0.85,
                "knowledge_area": "conversation",
                "concept_type": "observation",
                "evidence": [evidence_text],
                "signals": ["beam_source_message"],
                "metadata": {
                    "beam_source_message": True,
                    "beam_role": msg.get("role", "user"),
                },
            }
            source_metadata = {
                "beam_source_key": source_key,
                "beam_source_turn_id": source_turn_id,
                "beam_source_turn_index": msg.get("beam_source_turn_index"),
                "beam_source_batch_idx": msg.get("beam_source_batch_idx"),
                "beam_source_role": source_role,
            }
            for key, value in source_metadata.items():
                if value is not None and value != "":
                    concept["metadata"][key] = value
                    concept[key] = value
            aliases = msg.get("beam_source_aliases")
            if isinstance(aliases, list) and aliases:
                deduped_aliases = PithClient._beam_dedupe_source_aliases(aliases)
                concept["beam_source_aliases"] = deduped_aliases
                concept["metadata"]["beam_source_aliases"] = deduped_aliases
                alias_markers = [
                    PithClient._beam_observed_marker(
                        alias.get("beam_source_key"),
                        alias.get("beam_source_turn_id"),
                        alias.get("beam_source_role"),
                    )
                    for alias in deduped_aliases
                ]
                alias_marker_text = " ".join(marker for marker in alias_markers if marker)
                if alias_marker_text:
                    marker_prefix = " ".join(
                        marker for marker in (source_marker, alias_marker_text) if marker
                    )
                    concept["evidence"][0] = f"{marker_prefix} {content[:200]}"
            if observation_date:
                concept["original_date"] = observation_date
                concept["metadata"]["benchmark_observation_date"] = observation_date
            if timestamp is not None:
                concept["metadata"]["benchmark_timestamp"] = timestamp
            concepts.append(concept)
        return concepts

    @staticmethod
    def _beam_marker_identities_from_text(text: str | None) -> list[dict[str, str]]:
        """Extract all observed-marker identities from a text surface."""
        if not isinstance(text, str) or "[observed:" not in text:
            return []
        identities: list[dict[str, str]] = []
        for match in re.finditer(
            r"\[observed:(?P<source_key>[^\]\s]+)"
            r"(?:\s+turn=(?P<turn_id>[^\]\s]+))?"
            r"(?:\s+role=(?P<role>[^\]\s]+))?\]",
            text,
        ):
            identity = {"beam_source_key": match.group("source_key")}
            if match.group("turn_id"):
                identity["beam_source_turn_id"] = match.group("turn_id")
            if match.group("role"):
                identity["beam_source_role"] = match.group("role")
            identities.append(identity)
        return identities

    @staticmethod
    def _beam_marker_identity_surfaces(c: dict[str, Any]) -> list[str]:
        """Collect text surfaces where BEAM observed markers may survive."""
        surfaces: list[str] = []

        def add_text(value: Any) -> None:
            if isinstance(value, str):
                surfaces.append(value)
            elif isinstance(value, dict):
                for key in ("summary", "memory", "content", "text", "evidence"):
                    add_text(value.get(key))
            elif isinstance(value, list):
                for item in value:
                    add_text(item)

        containers: list[dict[str, Any]] = [c]
        for key in ("metadata", "data"):
            value = c.get(key)
            if isinstance(value, dict):
                containers.append(value)
                nested_metadata = value.get("metadata")
                if isinstance(nested_metadata, dict):
                    containers.append(nested_metadata)

        for container in containers:
            for key in (
                "summary",
                "memory",
                "content",
                "evidence",
                "key_evidence",
                "verbatim_fragments",
            ):
                add_text(container.get(key))
        return surfaces

    @staticmethod
    def _beam_dedupe_source_aliases(aliases: list[dict[str, Any]]) -> list[dict[str, str]]:
        """Return stable, JSON-safe BEAM source aliases."""
        deduped: list[dict[str, str]] = []
        seen: set[tuple[str, str, str]] = set()
        for alias in aliases:
            if not isinstance(alias, dict):
                continue
            source_key = str(alias.get("beam_source_key") or alias.get("source_key") or "").strip()
            if not source_key:
                continue
            turn_id = str(
                alias.get("beam_source_turn_id") or alias.get("source_turn_id") or ""
            ).strip()
            role = str(alias.get("beam_source_role") or alias.get("source_role") or "").strip()
            marker = (source_key, turn_id, role)
            if marker in seen:
                continue
            seen.add(marker)
            payload = {"beam_source_key": source_key}
            if turn_id:
                payload["beam_source_turn_id"] = turn_id
            if role:
                payload["beam_source_role"] = role
            deduped.append(payload)
        return deduped

    @staticmethod
    def _beam_direct_source_identity_from_concept(c: dict[str, Any]) -> dict[str, Any]:
        """Extract BEAM source identity without DB-backed companion recovery."""
        identity: dict[str, Any] = {}
        containers: list[dict[str, Any]] = [c]
        metadata = c.get("metadata")
        if isinstance(metadata, dict):
            containers.append(metadata)
        data = c.get("data")
        if isinstance(data, dict):
            containers.append(data)
            data_metadata = data.get("metadata")
            if isinstance(data_metadata, dict):
                containers.append(data_metadata)

        for container in containers:
            for key in (
                "beam_source_key",
                "beam_source_turn_id",
                "beam_source_turn_index",
                "beam_source_batch_idx",
                "beam_source_role",
                "beam_role",
            ):
                value = container.get(key)
                if value is not None and value != "" and key not in identity:
                    identity[key] = value
        if "beam_source_role" not in identity and "beam_role" in identity:
            identity["beam_source_role"] = identity["beam_role"]

        generic_source_keys = {
            "beam_source_key": ("source_key",),
            "beam_source_turn_id": ("source_turn_id",),
            "beam_source_turn_index": ("source_turn_index",),
            "beam_source_batch_idx": ("source_batch_idx",),
            "beam_source_role": ("source_role",),
        }
        for container in containers:
            for beam_key, generic_keys in generic_source_keys.items():
                if beam_key in identity:
                    continue
                for generic_key in generic_keys:
                    value = container.get(generic_key)
                    if value is not None and value != "":
                        identity[beam_key] = value
                        break

        container_aliases: list[dict[str, Any]] = []
        for container in containers:
            aliases = container.get("beam_source_aliases")
            if isinstance(aliases, list):
                container_aliases.extend(alias for alias in aliases if isinstance(alias, dict))

        marker_identities: list[dict[str, str]] = []
        for text in PithClient._beam_marker_identity_surfaces(c):
            marker_identities.extend(PithClient._beam_marker_identities_from_text(text))
        marker_identities = PithClient._beam_dedupe_source_aliases(marker_identities)

        if not identity and marker_identities:
            identity.update(marker_identities[0])

        primary_key = str(identity.get("beam_source_key") or "").strip()
        primary_turn = str(identity.get("beam_source_turn_id") or "").strip()
        aliases = PithClient._beam_dedupe_source_aliases(
            [
                *container_aliases,
                *[
                    alias
                    for alias in marker_identities
                    if (
                        str(alias.get("beam_source_key") or "").strip(),
                        str(alias.get("beam_source_turn_id") or "").strip(),
                    )
                    != (primary_key, primary_turn)
                ],
            ]
        )
        aliases = [
            alias
            for alias in aliases
            if (
                str(alias.get("beam_source_key") or "").strip(),
                str(alias.get("beam_source_turn_id") or "").strip(),
            )
            != (primary_key, primary_turn)
        ]
        if aliases:
            identity["beam_source_aliases"] = aliases
        return identity

    @staticmethod
    def _beam_concept_subject_key(c: dict[str, Any]) -> str:
        data = c.get("data") if isinstance(c.get("data"), dict) else {}
        for value in (c.get("subject_key"), data.get("subject_key")):
            if value:
                return str(value)
        return ""

    @staticmethod
    def _beam_concept_summary(c: dict[str, Any]) -> str:
        data = c.get("data") if isinstance(c.get("data"), dict) else {}
        for value in (c.get("summary"), data.get("summary")):
            if isinstance(value, str) and value.strip():
                return value.strip()
        return ""

    @staticmethod
    def _beam_bridge_text_compatible(candidate: dict[str, Any], companion: dict[str, Any]) -> bool:
        candidate_text = PithClient._beam_normalise_text(PithClient._beam_concept_summary(candidate))
        companion_text = PithClient._beam_normalise_text(PithClient._beam_concept_summary(companion))
        if len(candidate_text) < 24 or len(companion_text) < 24:
            return False
        return candidate_text in companion_text or companion_text in candidate_text

    @staticmethod
    def _beam_evidence_source_references(c: dict[str, Any]) -> tuple[str, ...]:
        references: set[str] = set()
        data = c.get("data") if isinstance(c.get("data"), dict) else {}
        for evidence_list in (c.get("evidence"), data.get("evidence")):
            if not isinstance(evidence_list, list):
                continue
            for evidence in evidence_list:
                if not isinstance(evidence, dict):
                    continue
                source_reference = evidence.get("source_reference")
                if source_reference:
                    references.add(str(source_reference))
        return tuple(sorted(references))

    @staticmethod
    def _beam_source_message_concept(c: dict[str, Any]) -> bool:
        data = c.get("data") if isinstance(c.get("data"), dict) else {}
        metadata = c.get("metadata") if isinstance(c.get("metadata"), dict) else {}
        data_metadata = data.get("metadata") if isinstance(data.get("metadata"), dict) else {}
        signals = c.get("signals")
        data_signals = data.get("signals")
        return bool(
            (isinstance(signals, list) and "beam_source_message" in signals)
            or (isinstance(data_signals, list) and "beam_source_message" in data_signals)
            or c.get("beam_source_message") is True
            or data.get("beam_source_message") is True
            or metadata.get("beam_source_message") is True
            or data_metadata.get("beam_source_message") is True
        )

    @staticmethod
    def _beam_load_concept_from_db(db_path: str, concept_id: str) -> dict[str, Any]:
        if not db_path or not concept_id:
            return {}
        try:
            db_uri = f"{Path(db_path).resolve().as_uri()}?mode=ro&immutable=1"
            with sqlite3.connect(db_uri, uri=True, timeout=1.0) as conn:
                row = conn.execute(
                    "SELECT data, subject_key FROM concepts WHERE id = ?",
                    (concept_id,),
                ).fetchone()
        except sqlite3.Error:
            return {}
        if not row:
            return {}
        try:
            payload = json.loads(row[0] or "{}")
        except json.JSONDecodeError:
            return {}
        if isinstance(payload, dict) and row[1] and not payload.get("subject_key"):
            payload["subject_key"] = row[1]
        return payload if isinstance(payload, dict) else {}

    @classmethod
    def _beam_source_identity_from_companion_db(cls, c: dict[str, Any]) -> dict[str, Any]:
        if os.getenv("PITH_BENCHMARK_MODE", "").lower() not in {"1", "true", "yes"}:
            return {}
        db_path = os.getenv("PITH_DB_PATH", "")
        if not db_path or not Path(db_path).exists():
            return {}

        concept_payload = c
        concept_id = str(c.get("concept_id") or c.get("id") or "")
        if not cls._beam_concept_subject_key(concept_payload):
            db_payload = cls._beam_load_concept_from_db(db_path, concept_id)
            if db_payload:
                concept_payload = {**db_payload, "concept_id": concept_id}

        subject_key = cls._beam_concept_subject_key(concept_payload)
        source_references = cls._beam_evidence_source_references(concept_payload)
        if not source_references:
            return {}

        cache_key = (str(Path(db_path).resolve()), subject_key, source_references, concept_id)
        if cache_key in cls._beam_companion_identity_cache:
            return dict(cls._beam_companion_identity_cache[cache_key])

        identities: list[dict[str, Any]] = []
        try:
            db_uri = f"{Path(db_path).resolve().as_uri()}?mode=ro&immutable=1"
            with sqlite3.connect(db_uri, uri=True, timeout=1.0) as conn:
                for source_reference in source_references:
                    rows = conn.execute(
                        """
                        SELECT id, data, subject_key
                        FROM concepts
                        WHERE id != ?
                          AND data LIKE '%beam_source_message%'
                          AND data LIKE ?
                        """,
                        (concept_id, f"%{source_reference}%"),
                    ).fetchall()
                    for row_id, row_data, row_subject_key in rows:
                        try:
                            companion = json.loads(row_data or "{}")
                        except json.JSONDecodeError:
                            continue
                        if not isinstance(companion, dict):
                            continue
                        companion["concept_id"] = row_id
                        if row_subject_key and not companion.get("subject_key"):
                            companion["subject_key"] = row_subject_key
                        if not cls._beam_source_message_concept(companion):
                            continue
                        companion_subject_key = cls._beam_concept_subject_key(companion)
                        if not (
                            subject_key
                            and companion_subject_key
                            and companion_subject_key == subject_key
                        ) and not cls._beam_bridge_text_compatible(concept_payload, companion):
                            continue
                        identity = cls._beam_direct_source_identity_from_concept(companion)
                        if identity:
                            identities.append(identity)
        except sqlite3.Error:
            return {}

        aliases = cls._beam_dedupe_source_aliases(
            sorted(
                identities,
                key=lambda item: (
                    str(item.get("beam_source_key") or ""),
                    str(item.get("beam_source_turn_id") or ""),
                    str(item.get("beam_source_role") or ""),
                ),
            )
        )
        if len(aliases) == 1:
            result: dict[str, Any] = dict(aliases[0])
        elif aliases:
            result = {"beam_source_aliases": aliases}
        else:
            result = {}
        cls._beam_companion_identity_cache[cache_key] = dict(result)
        return result

    @classmethod
    def _beam_source_identity_from_concept(cls, c: dict[str, Any]) -> dict[str, Any]:
        """Extract BEAM source identity from concept surfaces and DB-backed companions."""
        identity = cls._beam_direct_source_identity_from_concept(c)
        if identity:
            return identity
        return cls._beam_source_identity_from_companion_db(c)

    @staticmethod
    def _chunk_to_exchange(messages: list[dict[str, Any]]) -> tuple[str, str]:
        """Collapse a BEAM harness chunk into a single learnable exchange."""
        user_parts: list[str] = []
        assistant_parts: list[str] = []
        for msg in messages:
            role = msg.get("role", "user")
            content = (msg.get("content") or "").strip()
            if not content:
                continue
            if role == "assistant":
                assistant_parts.append(content)
            else:
                user_parts.append(content)

        if user_parts and assistant_parts:
            return "\n".join(user_parts), "\n".join(assistant_parts)
        if user_parts:
            return "\n".join(user_parts), "I understand."
        if assistant_parts:
            return "[assistant-only benchmark turn]", "\n".join(assistant_parts)
        return "[empty benchmark turn]", "I understand."

    async def add(
        self,
        messages: list[dict[str, Any]],
        user_id: str,
        observation_date: str | None = None,
        timestamp: int | None = None,
        custom_instructions: str | None = None,
        metadata: dict | None = None,
    ) -> dict[str, Any] | None:
        """Add memories from a BEAM chunk via `session_learn`."""
        session_id = await self._ensure_session(user_id)
        if not session_id:
            logger.error("ADD aborted: no session_id for user=%s", user_id)
            return None

        user_message, assistant_response = self._chunk_to_exchange(messages)
        payload: dict[str, Any] = {
            "user_message": user_message,
            "assistant_response": assistant_response,
            "session_id": session_id,
            "knowledge_area": "conversation",
            "model_id": "beam-pith-adapter",
            "agent_id": user_id,
        }
        # Keep extra metadata available for future protocol expansion without
        # changing the runner contract on day one.
        if metadata:
            payload["metadata"] = metadata
        if custom_instructions:
            payload["custom_instructions"] = custom_instructions
        if observation_date:
            payload["observation_date"] = observation_date
        if timestamp is not None:
            payload["timestamp"] = timestamp
        if os.getenv("PITH_BEAM_SOURCE_MATERIALIZE", "true").lower() in ("true", "1"):
            source_concepts = self._source_extracted_concepts(
                messages,
                observation_date=observation_date,
                timestamp=timestamp,
            )
            if source_concepts:
                payload["extracted_concepts"] = source_concepts

        for attempt in range(self.max_retries):
            try:
                data = await self._post("/session_learn", payload)
                concepts = data.get("concepts_created", []) if isinstance(data, dict) else []
                results = []
                for concept in concepts:
                    if not isinstance(concept, dict):
                        continue
                    results.append(
                        {
                            "memory": concept.get("summary", ""),
                            "id": concept.get("concept_id", ""),
                            "event": "ADD",
                        }
                    )
                return {"results": results}
            except Exception as exc:
                logger.warning(
                    "ADD attempt %d/%d failed (user=%s): %s",
                    attempt + 1,
                    self.max_retries,
                    user_id,
                    str(exc)[:200],
                )
                if attempt < self.max_retries - 1:
                    await asyncio.sleep(self.retry_delay * (attempt + 1))
                else:
                    logger.error("ADD failed after %d attempts for user=%s", self.max_retries, user_id)
                    return None
        return None

    @staticmethod
    def _beam_query_variants(query: str, metadata: dict[str, Any] | None) -> list[tuple[str, str]]:
        """Generate a small BEAM-specific query plan for compositional rows.

        The live server already has multihop, temporal, and contradiction-aware
        retrieval logic. The adapter's job is to make those paths easier to
        trigger for BEAM's compositional question types without touching
        production retrieval code first.
        """
        clean_query = " ".join(query.split())
        if not clean_query:
            return [("raw", query)]

        question_type = (metadata or {}).get("question_type", "")
        variants: list[tuple[str, str]] = [("raw", clean_query)]

        if question_type == "contradiction_resolution":
            variants.extend(
                [
                    ("conflict_pair", f"Find contradictory or conflicting statements related to: {clean_query}"),
                    ("earlier_later", f"Across conversations, surface both earlier and later claims for: {clean_query}"),
                ]
            )
        elif question_type == "event_ordering":
            variants.extend(
                [
                    ("chronology", f"Find the chronological sequence of events, updates, and milestones for: {clean_query}"),
                    ("ordered_events", f"Across conversations, retrieve the ordered project events needed to answer: {clean_query}"),
                ]
            )
        elif question_type == "multi_session_reasoning":
            variants.extend(
                [
                    ("cross_session", f"Across multiple conversations, combine all related updates needed to answer: {clean_query}"),
                    ("synthesis", f"Retrieve the dispersed supporting facts that must be synthesized for: {clean_query}"),
                ]
            )
        elif question_type == "temporal_reasoning":
            variants.extend(
                [
                    ("date_anchors", f"Find the dates, deadlines, start dates, and end dates relevant to: {clean_query}"),
                    ("time_interval", f"Retrieve the temporal anchors needed to compute the interval for: {clean_query}"),
                ]
            )

        deduped: list[tuple[str, str]] = []
        seen: set[str] = set()
        for label, variant in variants:
            normalised = variant.strip().lower()
            if not normalised or normalised in seen:
                continue
            seen.add(normalised)
            deduped.append((label, variant))
        return deduped

    @staticmethod
    def _beam_include_verbatim(metadata: dict[str, Any] | None) -> bool:
        question_type = (metadata or {}).get("question_type", "")
        return question_type in {
            "contradiction_resolution",
            "event_ordering",
            "information_extraction",
            "knowledge_update",
            "multi_session_reasoning",
            "summarization",
            "temporal_reasoning",
        }

    @staticmethod
    def _beam_active_source_prefix(metadata: dict[str, Any] | None) -> str:
        """Derive the active BEAM source conversation prefix from runner metadata."""
        if (metadata or {}).get("benchmark") != "beam":
            return ""
        question_id = str((metadata or {}).get("question_id") or "").strip()
        match = re.match(r"^(?P<chat_size>[^_]+)_(?P<conv_idx>\d+)_q\d+_", question_id)
        if not match:
            return ""
        return f"{match.group('chat_size')}_{match.group('conv_idx')}"

    @staticmethod
    def _beam_candidate_source_prefix(candidate: dict[str, Any]) -> str:
        source_key = str(
            candidate.get("beam_source_key") or candidate.get("source_key") or ""
        ).strip()
        if not source_key or ":" not in source_key:
            return ""
        return source_key.split(":", 1)[0]

    @staticmethod
    def _beam_filter_candidates_by_active_source_prefix(
        candidates: list[dict[str, Any]],
        active_source_prefix: str,
        phase: str,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """Drop explicitly foreign BEAM candidates while retaining missing identity."""
        filtered: list[dict[str, Any]] = []
        dropped_examples: list[dict[str, str]] = []
        dropped_foreign_count = 0
        missing_identity_count = 0

        for candidate in candidates:
            source_key = str(
                candidate.get("beam_source_key") or candidate.get("source_key") or ""
            ).strip()
            source_prefix = PithClient._beam_candidate_source_prefix(candidate)
            if not source_prefix:
                missing_identity_count += 1
                filtered.append(candidate)
                continue
            if source_prefix != active_source_prefix:
                dropped_foreign_count += 1
                if len(dropped_examples) < 10:
                    dropped_examples.append(
                        {
                            "id": str(candidate.get("id") or ""),
                            "beam_source_key": source_key,
                            "source_prefix": source_prefix,
                        }
                    )
                continue
            filtered.append(candidate)

        return filtered, {
            "phase": phase,
            "input_count": len(candidates),
            "kept_count": len(filtered),
            "dropped_foreign_count": dropped_foreign_count,
            "missing_identity_count": missing_identity_count,
            "dropped_foreign_examples": dropped_examples,
        }

    @staticmethod
    def _beam_extract_query_anchors(query: str) -> dict[str, list[str]]:
        """Extract non-gold anchors from a BEAM question."""
        tokens = re.findall(r"[A-Za-z0-9_+#./-]+", query or "")
        anchors: dict[str, list[str]] = {
            "code": [],
            "date": [],
            "path": [],
            "terms": [],
        }
        for token in tokens:
            stripped = token.strip(".,:;!?")
            lowered = stripped.lower()
            if not lowered or lowered in _BEAM_CONTEXT_STOPWORDS:
                continue
            if re.search(
                r"\d{4}-\d{2}-\d{2}|jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec",
                lowered,
            ):
                anchors["date"].append(stripped)
            elif "/" in stripped or stripped.startswith(("GET", "POST", "PUT", "PATCH", "DELETE")):
                anchors["path"].append(stripped)
            elif re.search(
                r"[A-Z][A-Za-z0-9]+[-_][A-Za-z0-9]+|[A-Za-z]+\.[A-Za-z0-9_.]+",
                stripped,
            ):
                anchors["code"].append(stripped)
            elif len(lowered) >= 4:
                anchors["terms"].append(lowered)
        return {key: list(dict.fromkeys(values)) for key, values in anchors.items()}

    @staticmethod
    def _beam_fragment_content(fragment: Any) -> str:
        """Extract text from a Pith verbatim fragment payload."""
        if isinstance(fragment, str):
            return fragment.strip()
        if not isinstance(fragment, dict):
            return ""
        for key in ("content", "full_content", "text", "raw_content"):
            value = fragment.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
        return ""

    @staticmethod
    def _beam_normalise_text(text: str) -> str:
        return re.sub(r"\s+", " ", (text or "").strip()).lower()

    @staticmethod
    def _beam_is_query_echo_fragment(content: str, query: str) -> bool:
        """Reject retrieval-query fragments that echo the question as evidence."""
        normalised_query = PithClient._beam_normalise_text(query)
        normalised_content = PithClient._beam_normalise_text(content)
        if not normalised_query or not normalised_content:
            return False
        if normalised_content == normalised_query:
            return True

        match = re.match(
            r"^\[USER\]\s*(?P<user>.*?)(?:\s*\[ASSISTANT\]\s*(?P<assistant>.*))?$",
            content.strip(),
            flags=re.IGNORECASE | re.DOTALL,
        )
        if not match:
            return False
        user_part = PithClient._beam_normalise_text(match.group("user") or "")
        assistant_part = PithClient._beam_normalise_text(match.group("assistant") or "")
        if not assistant_part:
            return True
        return False

    @staticmethod
    def _beam_relevant_verbatim_fragments(concept: dict[str, Any], query: str) -> list[str]:
        """Select bounded, query-relevant verbatim fragments for BEAM candidates."""
        fragments = concept.get("verbatim_fragments")
        if not isinstance(fragments, list):
            return []

        anchors = PithClient._beam_extract_query_anchors(query)
        anchor_values = [
            anchor.lower()
            for anchor in (
                anchors.get("code", [])
                + anchors.get("path", [])
                + anchors.get("date", [])
                + anchors.get("terms", [])
            )
        ]
        if not anchor_values:
            return []

        selected: list[str] = []
        seen: set[str] = set()
        for fragment in fragments:
            content = PithClient._beam_fragment_content(fragment)
            if not content or PithClient._beam_is_query_echo_fragment(content, query):
                continue
            lowered = content.lower()
            if not any(anchor in lowered for anchor in anchor_values):
                continue
            trimmed = content[:_BEAM_VERBATIM_FRAGMENT_CHARS].strip()
            normalised = PithClient._beam_normalise_text(trimmed)
            if not trimmed or normalised in seen:
                continue
            seen.add(normalised)
            selected.append(trimmed)
            if len(selected) >= _BEAM_VERBATIM_FRAGMENT_LIMIT:
                break
        return selected

    @staticmethod
    def _beam_candidate_memory(
        concept: dict[str, Any],
        query: str,
        include_verbatim: bool,
    ) -> str:
        """Build candidate text that preserves relevant BEAM verbatim evidence."""
        summary = str(concept.get("summary", "") or "").strip()
        if not include_verbatim:
            return summary

        fragments = []
        summary_normalised = PithClient._beam_normalise_text(summary)
        for fragment in PithClient._beam_relevant_verbatim_fragments(concept, query):
            fragment_normalised = PithClient._beam_normalise_text(fragment)
            if summary_normalised and fragment_normalised in summary_normalised:
                continue
            fragments.append(fragment)
        if not fragments:
            return summary
        fragment_text = "\n".join(f"- {fragment}" for fragment in fragments)
        if summary:
            return f"{summary}\n\nVerbatim evidence:\n{fragment_text}"
        return f"Verbatim evidence:\n{fragment_text}"

    @staticmethod
    def _beam_interval_endpoint_groups(query: str) -> list[list[str]]:
        """Extract non-gold endpoint term groups from interval-style questions."""
        match = re.search(
            r"\bbetween\s+(?:when\s+)?(.+?)\s+and\s+(?:when\s+)?(.+?)(?:\?|$)",
            query or "",
            flags=re.IGNORECASE,
        )
        if not match:
            return []

        groups: list[list[str]] = []
        for raw_group in match.groups():
            terms: list[str] = []
            for token in re.findall(r"[A-Za-z0-9_+#./-]+", raw_group):
                lowered = token.strip(".,:;!?").lower()
                if len(lowered) >= 4 and lowered not in _BEAM_ENDPOINT_STOPWORDS:
                    terms.append(lowered)
            if terms:
                groups.append(list(dict.fromkeys(terms)))
        return groups

    @staticmethod
    def _beam_source_context_facets(query: str, question_type: str) -> list[tuple[str, str]]:
        """Create capped, non-gold facet queries for BEAM context packing."""
        clean_query = " ".join((query or "").split())
        if not clean_query:
            return [("raw", query)]
        anchors = PithClient._beam_extract_query_anchors(clean_query)
        anchor_text = " ".join(
            (anchors["code"] + anchors["path"] + anchors["date"] + anchors["terms"])[:8]
        )
        target = anchor_text or clean_query
        facets: list[tuple[str, str]] = [("raw", clean_query)]
        if question_type == "contradiction_resolution":
            facets.extend(
                [
                    ("target_claim", f"Find direct evidence about {target}"),
                    ("status_contrast", f"Find positive and negative claims about {target}"),
                    ("earlier_later", f"Find earlier and later statements about {target}"),
                ]
            )
        elif question_type == "multi_session_reasoning":
            facets.extend(
                [
                    ("anchor_facts", f"Find separate facts about {target}"),
                    ("cross_session", f"Across sessions, retrieve updates for {target}"),
                    ("synthesis", f"Find dispersed supporting details for {clean_query}"),
                ]
            )
        elif question_type == "temporal_reasoning":
            facets.extend(
                [
                    ("date_anchors", f"Find date and time anchors for {target}"),
                    ("before_after", f"Find before and after events for {target}"),
                    ("interval", f"Find interval endpoints for {clean_query}"),
                ]
            )
        elif question_type == "event_ordering":
            facets.extend(
                [
                    ("chronology", f"Find chronological milestones for {target}"),
                    ("event_start", f"Find first or initial event evidence for {target}"),
                    ("event_update", f"Find later or changed event evidence for {target}"),
                ]
            )
        elif question_type == "summarization":
            facets.extend(
                [
                    ("development_arc", f"Find development history evidence about {target}"),
                    ("topic_progression", f"Find how understanding or approach changed for {target}"),
                    ("supporting_details", f"Find specific supporting examples for {clean_query}"),
                ]
            )
        elif question_type == "information_extraction":
            facets.extend(
                [
                    ("direct_evidence", f"Find direct evidence about {target}"),
                    ("named_details", f"Find names, labels, and concrete details for {target}"),
                    ("source_statement", f"Find the source statement that supports {clean_query}"),
                ]
            )
        elif question_type == "knowledge_update":
            facets.extend(
                [
                    ("prior_state", f"Find the prior state or earlier understanding for {target}"),
                    ("later_update", f"Find the later update or correction for {target}"),
                    ("changed_decision", f"Find what changed in the decision or belief about {target}"),
                ]
            )
        elif question_type == "preference_following":
            facets.extend(
                [
                    ("stated_preference", f"Find the stated preference about {target}"),
                    ("preference_constraint", f"Find constraints or limits tied to {target}"),
                    ("preference_update", f"Find later preference updates for {target}"),
                ]
            )
        elif question_type == "instruction_following":
            facets.extend(
                [
                    ("stated_instruction", f"Find the stated instruction about {target}"),
                    ("instruction_constraint", f"Find requested constraints tied to {target}"),
                    ("instruction_update", f"Find later instruction updates for {target}"),
                ]
            )
        else:
            return PithClient._beam_query_variants(query, {"question_type": question_type})

        deduped: list[tuple[str, str]] = []
        seen: set[str] = set()
        for label, facet in facets:
            normalised = facet.strip().lower()
            if not normalised or normalised in seen:
                continue
            seen.add(normalised)
            deduped.append((label, facet))
        return deduped[:_BEAM_CONTEXT_MAX_FACETS]

    @staticmethod
    def _beam_candidate_recall_repair_trigger_reasons(
        assembly_debug: dict[str, Any],
        question_type: str,
    ) -> list[str]:
        """Decide whether serving-visible source-set diagnostics justify one repair pass."""
        reasons: list[str] = []
        category_hints = set(assembly_debug.get("category_hints") or [])
        unresolved_slots = list(
            assembly_debug.get("unresolved_slots")
            or (assembly_debug.get("compiler_trace") or {}).get("unresolved_slots")
            or []
        )
        fallback_reason = assembly_debug.get("fallback_reason")
        bundle_by_type = (assembly_debug.get("bundle_summary") or {}).get("by_type") or {}
        top_bundles = (assembly_debug.get("bundle_summary") or {}).get("top_bundles") or []
        top_coherence = [
            float((bundle.get("coverage_features") or {}).get("source_group_coherence", 0.0) or 0.0)
            for bundle in top_bundles
            if isinstance(bundle, dict)
        ]
        has_source_group_coherence = bool(top_coherence and max(top_coherence) > 0.0)
        answer_window_challenger = assembly_debug.get("answer_window_challenger") or {}
        source_set_metrics = answer_window_challenger.get("source_set_metrics") or {}
        packer_metrics = answer_window_challenger.get("packer_metrics") or {}

        def metric_int(metrics: dict[str, Any], key: str) -> int:
            return int(metrics.get(key, 0) or 0)

        source_evidence_pressure = (
            metric_int(packer_metrics, "source_identity_count")
            > metric_int(source_set_metrics, "source_identity_count")
            or (
                metric_int(packer_metrics, "source_marker_count")
                > metric_int(source_set_metrics, "source_marker_count")
                and metric_int(packer_metrics, "anchor_hit_count")
                > metric_int(source_set_metrics, "anchor_hit_count")
            )
        )
        if (
            answer_window_challenger.get("decision") == "source_set_preserved"
            and answer_window_challenger.get("reason") == "required_slot_regression"
            and source_evidence_pressure
        ):
            reasons.append("answer_window_required_slot_guarded_source_debt")

        pressure_debug = assembly_debug.get("source_pressure_merge") or {}
        pressure_metrics = pressure_debug.get("after_metrics") or {}
        pressure_merged = pressure_debug.get("decision") == "source_pressure_merged"
        pressure_displaced_high_confidence = (
            metric_int(pressure_metrics, "displaced_high_confidence_count") > 0
        )
        if (
            question_type
            in {
                "event_ordering",
                "summarization",
                "temporal_reasoning",
                "multi_session_reasoning",
            }
            and pressure_merged
            and pressure_displaced_high_confidence
            and (
                "SOURCE_SET_CHALLENGER_PROMOTED" in category_hints
                or assembly_debug.get("compiler_passthru_reason")
                == "COMPILER_PASSTHRU_BASELINE_COVERS_REQUIRED_SLOTS"
            )
        ):
            if "SOURCE_SET_CHALLENGER_PROMOTED" in category_hints:
                reasons.append("source_pressure_challenger_recall_check")
            else:
                reasons.append("source_pressure_passthrough_recall_check")

        if (
            assembly_debug.get("compiler_passthru_reason")
            == "COMPILER_PASSTHRU_BASELINE_COVERS_REQUIRED_SLOTS"
            and has_source_group_coherence
            and not reasons
        ):
            return []
        if "SOURCE_SET_CHALLENGER_PROMOTED" in category_hints and not unresolved_slots and not reasons:
            return []
        if top_bundles and not has_source_group_coherence:
            reasons.append("no_source_group_coherence")
        if unresolved_slots:
            reasons.append("unresolved_required_slots")
        if fallback_reason in {"NO_CANDIDATES", "NO_BUNDLE_FORMED_FALLBACK"}:
            reasons.append(str(fallback_reason).lower())
        if any(str(hint).startswith("RECALL_DEBT") for hint in category_hints):
            reasons.append("recall_debt_hint")
        if "SOURCE_SET_INCOMPLETE" in category_hints:
            reasons.append("source_set_incomplete")
        if question_type == "event_ordering" and not bundle_by_type.get("ordered_event_chain"):
            reasons.append("no_event_chain_bundle")
        if question_type == "contradiction_resolution" and not bundle_by_type.get("contradiction_pair"):
            reasons.append("no_contradiction_pair_bundle")
        if question_type == "multi_session_reasoning" and not bundle_by_type.get("cross_session_bridge"):
            reasons.append("no_cross_session_bridge_bundle")
        if question_type == "temporal_reasoning" and not bundle_by_type.get("temporal_anchor_set"):
            reasons.append("no_temporal_anchor_bundle")
        return list(dict.fromkeys(reasons))

    @staticmethod
    def _beam_summarization_repair_queries(anchor_values: list[str]) -> list[tuple[str, str]]:
        """Build capped summarization repair queries while preserving tail facets."""
        capped_target = " ".join(anchor_values[:8])
        if not capped_target:
            return []

        def normalise(value: str) -> str:
            return value.lower().strip(".,:;!?")

        def unique_terms(values: list[str]) -> list[str]:
            seen: set[str] = set()
            unique: list[str] = []
            for value in values:
                key = normalise(value)
                if not key or key in seen:
                    continue
                seen.add(key)
                unique.append(value)
            return unique

        topic_core = unique_terms(
            [
                value
                for value in anchor_values
                if normalise(value) not in _BEAM_SUMMARY_GENERIC_TERMS
                and normalise(value) not in _BEAM_SUMMARY_FACET_TERMS
            ]
        )[:5]
        if not topic_core:
            return [
                ("repair_summary_start", f"Find early background evidence about {capped_target}"),
                ("repair_summary_update", f"Find later development evidence about {capped_target}"),
                ("repair_summary_detail", f"Find specific supporting examples about {capped_target}"),
            ]

        timeline_terms = unique_terms(
            [value for value in anchor_values if normalise(value) in _BEAM_SUMMARY_TIMELINE_TERMS]
        )[:4]
        security_terms = unique_terms(
            [value for value in anchor_values if normalise(value) in _BEAM_SUMMARY_SECURITY_TERMS]
        )[:4]
        doc_terms = unique_terms(
            [value for value in anchor_values if normalise(value) in _BEAM_SUMMARY_DOC_TERMS]
        )[:4]
        tail_terms = unique_terms(timeline_terms + security_terms + doc_terms)[:8]
        if not tail_terms:
            return [
                ("repair_summary_start", f"Find early background evidence about {capped_target}"),
                ("repair_summary_update", f"Find later development evidence about {capped_target}"),
                ("repair_summary_detail", f"Find specific supporting examples about {capped_target}"),
            ]

        broad_target = " ".join(unique_terms(topic_core + tail_terms)[:12])
        core_target = " ".join(topic_core)

        templates: list[tuple[str, str]] = [
            ("repair_summary_update", f"Find later development evidence about {capped_target}"),
            ("repair_summary_detail", f"Find specific supporting summary evidence about {broad_target}"),
        ]
        if timeline_terms:
            timeline_target = " ".join(unique_terms(topic_core + timeline_terms)[:10])
        if security_terms:
            security_target = " ".join(unique_terms(topic_core + security_terms)[:10])
            templates.append(
                ("repair_summary_security", f"Find security database risk evidence about {security_target}")
            )
        elif timeline_terms:
            templates.append(
                ("repair_summary_timeline", f"Find timeline and development evidence about {timeline_target}")
            )
        elif doc_terms:
            doc_target = " ".join(unique_terms(topic_core + doc_terms)[:10])
            templates.append(
                ("repair_summary_docs", f"Find documentation notes effort evidence about {doc_target}")
            )
        if len(templates) == 1:
            templates.extend(
                [
                    ("repair_summary_start", f"Find early background evidence about {core_target}"),
                    ("repair_summary_update", f"Find later development evidence about {core_target}"),
                ]
            )

        deduped: list[tuple[str, str]] = []
        seen: set[str] = set()
        for label, repair_query in templates:
            normalised = repair_query.strip().lower()
            if normalised and normalised not in seen:
                seen.add(normalised)
                deduped.append((label, repair_query))
            if len(deduped) >= _BEAM_RECALL_REPAIR_MAX_QUERIES:
                break
        return deduped

    @staticmethod
    def _beam_candidate_recall_repair_queries(
        query: str,
        question_type: str,
        assembly_debug: dict[str, Any],
    ) -> list[tuple[str, str]]:
        """Build deterministic repair queries from query anchors and first-pass gaps only."""
        reasons = PithClient._beam_candidate_recall_repair_trigger_reasons(
            assembly_debug,
            question_type,
        )
        clean_query = " ".join((query or "").split())
        if not reasons or not clean_query:
            return []
        anchors = PithClient._beam_extract_query_anchors(clean_query)
        anchor_values = (
            anchors["code"] + anchors["path"] + anchors["date"] + anchors["terms"]
        )
        if question_type == "summarization":
            return PithClient._beam_summarization_repair_queries(anchor_values)

        anchor_values = anchor_values[:8]
        target = " ".join(anchor_values)
        if not target:
            return []

        templates = {
            "contradiction_resolution": [
                ("repair_positive", f"Find completed approved passed evidence about {target}"),
                ("repair_negative", f"Find failed blocked rejected evidence about {target}"),
                ("repair_update", f"Find later update or resolution evidence about {target}"),
            ],
            "event_ordering": [
                ("repair_event_start", f"Find first initial event evidence about {target}"),
                ("repair_event_end", f"Find later final event evidence about {target}"),
                ("repair_event_date", f"Find dated chronological evidence about {target}"),
            ],
            "multi_session_reasoning": [
                ("repair_bridge", f"Find bridge supporting fact across sessions about {target}"),
                ("repair_update", f"Find prior later update evidence about {target}"),
                ("repair_session", f"Find separate session fact evidence about {target}"),
            ],
            "temporal_reasoning": [
                ("repair_earlier", f"Find earlier started initial state evidence about {target}"),
                ("repair_later", f"Find later completed final state evidence about {target}"),
                ("repair_date", f"Find explicit date time anchor evidence about {target}"),
            ],
            "summarization": [
                ("repair_summary_start", f"Find early background evidence about {target}"),
                ("repair_summary_update", f"Find later development evidence about {target}"),
                ("repair_summary_detail", f"Find specific supporting examples about {target}"),
            ],
        }.get(question_type, [("repair_source", f"Find direct source evidence about {target}")])

        deduped: list[tuple[str, str]] = []
        seen: set[str] = set()
        for label, repair_query in templates:
            normalised = repair_query.strip().lower()
            if normalised and normalised not in seen:
                seen.add(normalised)
                deduped.append((label, repair_query))
            if len(deduped) >= _BEAM_RECALL_REPAIR_MAX_QUERIES:
                break
        return deduped

    @staticmethod
    def _beam_repair_candidate_guard(candidate: dict[str, Any], query: str) -> dict[str, Any]:
        """Guard repair-pass promotions with serving-visible anchor/source signals."""
        anchors = PithClient._beam_extract_query_anchors(query)
        features = PithClient._beam_context_candidate_features(candidate, anchors)
        has_source_identity = bool(
            candidate.get("beam_source_key") or candidate.get("beam_source_turn_id")
        )
        guarded = bool(
            features["anchor_hits"]
            and (
                has_source_identity
                or features["source_marker_source"]
                or features["first_person_source"]
                or features["date_key"]
            )
        )
        return {
            "guarded": guarded,
            "anchor_hits": features["anchor_hits"][:5],
            "has_source_identity": has_source_identity,
            "date_key": features["date_key"],
            "source_like_score": features["source_like_score"],
        }

    @staticmethod
    def _beam_observational_signals(memory: str) -> tuple[bool, bool]:
        """Detect source-like first-person evidence without benchmark labels."""
        lowered = memory.lower().lstrip()
        first_person = bool(
            re.search(
                r"\b(i'm|i am|i've|i need|i want|i planned|i plan|i completed|"
                r"i obtained|i scheduled|i'm trying|i'm working)\b",
                lowered,
            )
        )
        assistant_template = lowered.startswith(
            (
                "absolutely",
                "by following",
                "certainly!",
                "it sounds like",
                "sure,",
                "that's great",
                "these parameters",
                "yes,",
            )
        )
        return first_person, assistant_template

    @staticmethod
    def _beam_source_marker_signal(memory: str) -> bool:
        """Detect serving-visible source materialization markers."""
        lowered = memory.lower()
        return "->->" in lowered or "[observed:" in lowered or "time anchor" in lowered

    @staticmethod
    def _beam_context_candidate_features(
        candidate: dict[str, Any],
        query_anchors: dict[str, list[str]],
    ) -> dict[str, Any]:
        """Compute non-gold features used by the benchmark context packer."""
        memory = str(candidate.get("memory", "") or "")
        lowered = memory.lower()
        anchor_values = (
            query_anchors.get("code", [])
            + query_anchors.get("path", [])
            + query_anchors.get("date", [])
            + query_anchors.get("terms", [])
        )
        anchor_hits = [anchor for anchor in anchor_values if anchor.lower() in lowered]
        query_terms = {term.lower() for term in query_anchors.get("terms", [])}
        memory_terms = {
            term
            for term in re.findall(r"[a-z0-9_+#./-]+", lowered)
            if len(term) >= 4 and term not in _BEAM_CONTEXT_STOPWORDS
        }
        overlap = len(query_terms & memory_terms) / max(1, len(query_terms))
        has_date = bool(candidate.get("created_at")) or bool(
            re.search(r"\b\d{4}-\d{2}-\d{2}\b", memory)
        )
        has_task_language = False
        if anchor_hits:
            anchor_pattern = "|".join(re.escape(anchor.lower()) for anchor in anchor_hits[:5])
            has_task_language = bool(
                re.search(rf"\b(i|i'm|we|my)\b.{{0,80}}({anchor_pattern})", lowered)
            )

        source_like = 0.0
        if anchor_hits:
            source_like += 0.25
        if has_date:
            source_like += 0.20
        if has_task_language:
            source_like += 0.20
        if 60 <= len(memory) <= 800:
            source_like += 0.15
        if memory.startswith(("Certainly!", "Absolutely!", "Sure,")) and not anchor_hits:
            source_like -= 0.25
        first_person, assistant_template = PithClient._beam_observational_signals(memory)
        source_marker = PithClient._beam_source_marker_signal(memory)
        if source_marker:
            source_like += 0.15

        return {
            "anchor_hits": anchor_hits,
            "query_token_overlap": overlap,
            "date_key": str(candidate.get("created_at", "") or "")[:10],
            "near_duplicate_key": re.sub(r"\s+", " ", lowered)[:160],
            "source_like_score": max(0.0, min(1.0, source_like)),
            "first_person_source": first_person,
            "assistant_template_source": assistant_template,
            "source_marker_source": source_marker,
        }

    @staticmethod
    def _beam_pack_answer_window(
        candidates: list[dict[str, Any]],
        query: str,
        question_type: str,
        answer_window: int,
        return_limit: int,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """Pack the scored answer window with source-grounded non-gold signals."""
        started = time.perf_counter()
        if not candidates:
            return [], {
                "enabled": True,
                "question_type": question_type,
                "candidate_count": 0,
                "answer_window": 0,
                "return_limit": 0,
                "selected_count": 0,
                "facet_count": None,
                "selected_reasons": [],
                "ordered_original_ranks": [],
                "elapsed_ms": 0.0,
            }

        answer_window = max(1, min(answer_window, len(candidates)))
        return_limit = max(answer_window, min(return_limit, len(candidates)))
        anchors = PithClient._beam_extract_query_anchors(query)
        features = [
            PithClient._beam_context_candidate_features(candidate, anchors)
            for candidate in candidates
        ]
        endpoint_groups = (
            PithClient._beam_interval_endpoint_groups(query)
            if question_type in {"multi_session_reasoning", "temporal_reasoning"}
            else []
        )
        selected: list[int] = []
        selected_set: set[int] = set()
        blocked_set: set[int] = set()
        duplicate_keys: set[str] = set()
        seen_dates: set[str] = set()
        seen_facets: set[str] = set()
        seen_anchor_clusters: set[str] = set()
        reasons: dict[int, str] = {}

        def anchor_cluster(index: int) -> str:
            feature = features[index]
            anchor_hits = feature["anchor_hits"]
            if anchor_hits:
                return "|".join(sorted(anchor.lower() for anchor in anchor_hits[:3]))
            if feature["date_key"]:
                return f"date:{feature['date_key']}"
            return f"rank:{index // 5}"

        def candidate_value(index: int) -> float:
            candidate = candidates[index]
            feature = features[index]
            score = float(candidate.get("score", 0.0) or 0.0)
            variants = set(candidate.get("score_debug", {}).get("variants", []))
            novelty = 0.0
            if feature["date_key"] and feature["date_key"] not in seen_dates:
                novelty += 0.16
            if variants - seen_facets:
                novelty += 0.12
            if anchor_cluster(index) not in seen_anchor_clusters:
                novelty += 0.18
            rank_prior = max(0.0, 1.0 - (index / max(1, min(len(candidates), 80)))) * 0.12
            memory = str(candidate.get("memory", "") or "").lower()
            endpoint_bonus = 0.0
            for group in endpoint_groups:
                endpoint_hits = [term for term in group if term in memory]
                if endpoint_hits:
                    endpoint_bonus = max(endpoint_bonus, min(0.32, 0.08 * len(endpoint_hits)))
            observational_bonus = 0.25 if feature["first_person_source"] else 0.0
            source_marker_bonus = 0.28 if feature["source_marker_source"] else 0.0
            template_penalty = (
                0.34
                if feature["assistant_template_source"] and not feature["source_marker_source"]
                else 0.0
            )
            return (
                0.90 * score
                + 0.50 * float(feature["query_token_overlap"])
                + 0.30 * float(feature["source_like_score"])
                + 0.20 * min(1.0, len(feature["anchor_hits"]) / 3)
                + novelty
                + rank_prior
                + endpoint_bonus
                + observational_bonus
                + source_marker_bonus
                - template_penalty
            )

        def endpoint_seed_value(index: int, group: list[str]) -> float:
            candidate = candidates[index]
            feature = features[index]
            memory = str(candidate.get("memory", "") or "").lower()
            endpoint_hits = [term for term in group if term in memory]
            if not endpoint_hits:
                return -1.0
            bridge_count = sum(
                1
                for other_group in endpoint_groups
                if other_group is not group and any(term in memory for term in other_group)
            )
            return (
                len(endpoint_hits) / max(1, len(group))
                + 0.12 * float(feature["source_like_score"])
                + (0.18 if feature["first_person_source"] else 0.0)
                + (0.25 if feature["source_marker_source"] else 0.0)
                - (
                    0.18
                    if feature["assistant_template_source"] and not feature["source_marker_source"]
                    else 0.0
                )
                + 0.02 * float(candidate.get("score", 0.0) or 0.0)
                + 0.06 * bridge_count
                + 0.05 * min(1.0, index / 30)
            )

        def add_candidate(index: int, reason: str, allow_duplicate: bool = False) -> bool:
            if index in selected_set or index in blocked_set or len(selected) >= answer_window:
                return False
            duplicate_key = features[index]["near_duplicate_key"]
            if (
                not allow_duplicate
                and duplicate_key in duplicate_keys
                and len(selected) < max(1, answer_window - 2)
            ):
                blocked_set.add(index)
                return False
            selected.append(index)
            selected_set.add(index)
            duplicate_keys.add(duplicate_key)
            if features[index]["date_key"]:
                seen_dates.add(features[index]["date_key"])
            seen_facets.update(candidates[index].get("score_debug", {}).get("variants", []))
            seen_anchor_clusters.add(anchor_cluster(index))
            reasons[index] = reason
            return True

        marker_cap = 3 if question_type == "event_ordering" else 2
        marker_ranked = sorted(
            [
                (candidate_value(index), index)
                for index, feature in enumerate(features)
                if feature["source_marker_source"]
            ],
            reverse=True,
        )
        for value, index in marker_ranked[:marker_cap]:
            if value < 0.90:
                continue
            add_candidate(index, "source_marker_seed", allow_duplicate=True)

        seeded_count = 0
        for group_index, group in enumerate(endpoint_groups):
            ranked_group = sorted(
                [
                    (endpoint_seed_value(index, group), index)
                    for index in range(len(candidates))
                ],
                reverse=True,
            )
            for value, index in ranked_group[:3]:
                if value < 0:
                    continue
                if add_candidate(index, f"endpoint_group:{group_index}", allow_duplicate=True):
                    seeded_count += 1
                if seeded_count >= 6:
                    break
            if seeded_count >= 6:
                break

        while len(selected) < answer_window:
            remaining = [
                index
                for index in range(len(candidates))
                if index not in selected_set and index not in blocked_set
            ]
            if not remaining:
                break
            best_index = max(remaining, key=candidate_value)
            add_candidate(best_index, "marginal_context_score")
        for index in range(len(candidates)):
            add_candidate(index, "score_order_fill")
            if len(selected) >= answer_window:
                break

        ordered_indexes = selected + [index for index in range(len(candidates)) if index not in selected_set]
        reranked = [candidates[index] for index in ordered_indexes[:return_limit]]
        selected_reasons = [
            {
                "id": candidates[index].get("id", ""),
                "from_rank": index + 1,
                "to_rank": new_index + 1,
                "reason": reasons.get(index, ""),
                "anchor_hits": features[index]["anchor_hits"][:5],
                "date_key": features[index]["date_key"],
                "variants": sorted(candidates[index].get("score_debug", {}).get("variants", [])),
            }
            for new_index, index in enumerate(selected)
        ]
        debug = {
            "enabled": True,
            "question_type": question_type,
            "candidate_count": len(candidates),
            "answer_window": answer_window,
            "return_limit": return_limit,
            "selected_count": len(selected),
            "facet_count": None,
            "selected_reasons": selected_reasons,
            "ordered_original_ranks": [index + 1 for index in ordered_indexes[:return_limit]],
            "elapsed_ms": round((time.perf_counter() - started) * 1000, 3),
        }
        return reranked, debug

    @staticmethod
    def _beam_source_set_rerank(
        candidates: list[dict[str, Any]],
        question_type: str,
        answer_window: int,
        return_limit: int,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """Promote diverse BEAM evidence into the scored answer window.

        This helper is intentionally not passed benchmark metadata. In particular,
        source ids, expected snippets, source ranks, rubrics, answers, and judge
        results are forbidden inputs to scored reranking.
        """
        started = time.perf_counter()
        if not candidates:
            return [], {
                "enabled": True,
                "question_type": question_type,
                "candidate_count": 0,
                "answer_window": 0,
                "return_limit": 0,
                "selected_count": 0,
                "promoted": [],
                "elapsed_ms": 0.0,
            }

        answer_window = max(1, min(answer_window, len(candidates)))
        return_limit = max(answer_window, min(return_limit, len(candidates)))
        preferred_variants = {
            "contradiction_resolution": ["conflict_pair", "earlier_later"],
            "event_ordering": ["chronology", "ordered_events"],
            "multi_session_reasoning": ["cross_session", "synthesis"],
            "temporal_reasoning": ["date_anchors", "time_interval"],
        }.get(question_type, [])

        selected_indexes: list[int] = []
        selected_set: set[int] = set()
        reasons: dict[int, str] = {}

        def candidate_variants(candidate: dict[str, Any]) -> set[str]:
            variants = candidate.get("score_debug", {}).get("variants", [])
            return {str(variant) for variant in variants}

        def add_candidate(index: int, reason: str) -> None:
            if index in selected_set or len(selected_indexes) >= answer_window:
                return
            selected_indexes.append(index)
            selected_set.add(index)
            reasons[index] = reason

        for variant in preferred_variants:
            for index, candidate in enumerate(candidates):
                if variant in candidate_variants(candidate):
                    add_candidate(index, f"variant:{variant}")
                    break

        if question_type in {"temporal_reasoning", "event_ordering"}:
            seen_dates = {
                str(candidates[index].get("created_at", ""))[:10]
                for index in selected_indexes
                if candidates[index].get("created_at")
            }
            for index, candidate in enumerate(candidates):
                created_at = str(candidate.get("created_at", ""))
                date_key = created_at[:10] if created_at else ""
                if date_key and date_key not in seen_dates:
                    add_candidate(index, "date_diversity")
                    seen_dates.add(date_key)
                if len(selected_indexes) >= answer_window:
                    break

        for index in range(len(candidates)):
            add_candidate(index, "score_order")
            if len(selected_indexes) >= answer_window:
                break

        reranked_indexes = selected_indexes + [
            index for index in range(len(candidates)) if index not in selected_set
        ]
        reranked = [candidates[index] for index in reranked_indexes[:return_limit]]
        promoted = []
        for new_index, original_index in enumerate(reranked_indexes[:answer_window]):
            if original_index >= answer_window:
                candidate = candidates[original_index]
                promoted.append(
                    {
                        "id": candidate.get("id", ""),
                        "from_rank": original_index + 1,
                        "to_rank": new_index + 1,
                        "reason": reasons.get(original_index, "unknown"),
                        "variants": sorted(candidate_variants(candidate)),
                    }
                )

        debug = {
            "enabled": True,
            "question_type": question_type,
            "candidate_count": len(candidates),
            "answer_window": answer_window,
            "return_limit": return_limit,
            "selected_count": len(selected_indexes),
            "promoted": promoted,
            "elapsed_ms": round((time.perf_counter() - started) * 1000, 3),
        }
        return reranked, debug

    async def _conversation_search(
        self,
        payload: dict[str, Any],
        user_id: str,
    ) -> dict[str, Any] | None:
        for attempt in range(self.max_retries):
            try:
                data = await self._post("/conversation_turn", payload)
                return data if isinstance(data, dict) else {}
            except Exception as exc:
                logger.warning(
                    "SEARCH attempt %d/%d failed (user=%s): %s",
                    attempt + 1,
                    self.max_retries,
                    user_id,
                    str(exc)[:200],
                )
                if attempt < self.max_retries - 1:
                    await asyncio.sleep(self.retry_delay * (attempt + 1))
                else:
                    logger.error("SEARCH failed after %d attempts for user=%s", self.max_retries, user_id)
        return None

    async def search(
        self,
        query: str,
        user_id: str,
        top_k: int = 200,
        rerank: bool = False,
        score_debug: bool = False,
        metadata: dict | None = None,
    ) -> dict[str, Any]:
        """Search scoped Pith concepts through `conversation_turn`."""
        question_type = (metadata or {}).get("question_type", "unknown")
        source_set_assembly = bool((metadata or {}).get("source_set_assembly"))
        source_context_pack = bool((metadata or {}).get("source_context_pack"))
        if (source_context_pack or source_set_assembly) and (metadata or {}).get("benchmark") == "beam":
            variants = self._beam_source_context_facets(query, question_type)
        else:
            variants = self._beam_query_variants(query, metadata)
        include_verbatim = self._beam_include_verbatim(metadata)
        per_variant_top_k = max(12, min(top_k, 40))
        candidate_scope_active_prefix = self._beam_active_source_prefix(metadata)
        candidate_scope_filter_debug: dict[str, Any] | None = None
        if (metadata or {}).get("benchmark") == "beam":
            if candidate_scope_active_prefix:
                candidate_scope_filter_debug = {
                    "enabled": True,
                    "active_source_prefix": candidate_scope_active_prefix,
                    "phases": [],
                    "total_dropped_foreign_count": 0,
                    "total_missing_identity_count": 0,
                }
            else:
                candidate_scope_filter_debug = {
                    "enabled": False,
                    "disabled_reason": "missing_or_unparseable_question_id",
                    "phases": [],
                }

        aggregated: dict[str, dict[str, Any]] = {}
        variant_debug: list[dict[str, Any]] = []

        def add_concept_to_aggregate(
            concept: dict[str, Any],
            label: str,
            rank: int,
            phase: str,
        ) -> bool:
            if not isinstance(concept, dict):
                return False
            concept_id = concept.get("concept_id") or f"{label}:{concept.get('summary', '')[:80]}"
            is_new = concept_id not in aggregated
            entry = aggregated.get(concept_id)
            relevance = float(concept.get("relevance_score", 0.0) or 0.0)
            metadata_obj = concept.get("metadata") if isinstance(concept.get("metadata"), dict) else {}
            data_obj = concept.get("data") if isinstance(concept.get("data"), dict) else {}
            data_metadata = (
                data_obj.get("metadata") if isinstance(data_obj.get("metadata"), dict) else {}
            )
            source_created_at = (
                concept.get("original_date")
                or metadata_obj.get("benchmark_observation_date")
                or data_obj.get("original_date")
                or data_obj.get("benchmark_observation_date")
                or data_metadata.get("benchmark_observation_date")
                or concept.get("valid_from")
                or concept.get("created_at", "")
            )
            source_identity = self._beam_source_identity_from_concept(concept)
            candidate_memory = self._beam_candidate_memory(concept, query, include_verbatim)

            if entry is None:
                entry = {
                    "memory": candidate_memory,
                    "score": relevance,
                    "id": concept.get("concept_id", ""),
                    "created_at": source_created_at,
                    "_variant_labels": {label},
                    "_max_confidence": float(concept.get("confidence", 0.0) or 0.0),
                    "_initial_ranks": [],
                    "_repair_ranks": [],
                    "_repair_labels": set(),
                }
                entry.update(source_identity)
                aggregated[concept_id] = entry
            else:
                entry["score"] = max(float(entry.get("score", 0.0) or 0.0), relevance)
                entry["_variant_labels"].add(label)
                entry["_max_confidence"] = max(
                    float(entry.get("_max_confidence", 0.0) or 0.0),
                    float(concept.get("confidence", 0.0) or 0.0),
                )
                if candidate_memory and (
                    not entry.get("memory")
                    or len(candidate_memory) > len(str(entry.get("memory", "") or ""))
                ):
                    entry["memory"] = candidate_memory
                if not entry.get("created_at") and source_created_at:
                    entry["created_at"] = source_created_at
                for key, value in source_identity.items():
                    if key == "beam_source_aliases":
                        existing_aliases = (
                            entry.get("beam_source_aliases")
                            if isinstance(entry.get("beam_source_aliases"), list)
                            else []
                        )
                        entry["beam_source_aliases"] = self._beam_dedupe_source_aliases(
                            [*existing_aliases, *value]
                        )
                    elif not entry.get(key):
                        entry[key] = value
            if phase == "repair":
                entry["_repair_ranks"].append(rank)
                entry["_repair_labels"].add(label)
            else:
                entry["_initial_ranks"].append(rank)
            return is_new

        def build_normalised_candidates() -> list[dict[str, Any]]:
            normalised_candidates: list[dict[str, Any]] = []
            for entry in aggregated.values():
                variant_hits = len(entry["_variant_labels"])
                base_score = float(entry.get("score", 0.0) or 0.0)
                initial_rrf = sum(
                    1.0 / (_BEAM_RECALL_REPAIR_RRF_K + rank)
                    for rank in set(entry.get("_initial_ranks") or [])
                )
                repair_rrf = sum(
                    1.0 / (_BEAM_RECALL_REPAIR_RRF_K + rank)
                    for rank in set(entry.get("_repair_ranks") or [])
                )
                final_score = min(
                    1.0,
                    base_score
                    + (0.03 * max(0, variant_hits - 1))
                    + (0.20 * initial_rrf)
                    + (0.55 * repair_rrf),
                )
                candidate = {
                    "memory": entry.get("memory", ""),
                    "score": final_score,
                    "id": entry.get("id", ""),
                    "created_at": entry.get("created_at", ""),
                    "score_debug": {
                        "combined_score": final_score,
                        "base_score": base_score,
                        "confidence": entry.get("_max_confidence", 0.0),
                        "variant_hits": variant_hits,
                        "variants": sorted(entry["_variant_labels"]),
                    },
                }
                for key in (
                    "beam_source_key",
                    "beam_source_turn_id",
                    "beam_source_turn_index",
                    "beam_source_batch_idx",
                    "beam_source_role",
                ):
                    if entry.get(key) is not None and entry.get(key) != "":
                        candidate[key] = entry[key]
                if isinstance(entry.get("beam_source_aliases"), list) and entry[
                    "beam_source_aliases"
                ]:
                    candidate["beam_source_aliases"] = entry["beam_source_aliases"]
                if entry.get("_repair_ranks"):
                    guard = self._beam_repair_candidate_guard(candidate, query)
                    candidate["score_debug"]["candidate_recall_repair"] = {
                        "repair_ranks": sorted(set(entry["_repair_ranks"])),
                        "repair_labels": sorted(entry["_repair_labels"]),
                        "rrf_score": round(repair_rrf, 6),
                        **guard,
                    }
                    if not guard["guarded"]:
                        candidate["score"] = min(candidate["score"], base_score)
                        candidate["score_debug"]["combined_score"] = candidate["score"]
                normalised_candidates.append(candidate)

            normalised_candidates.sort(key=lambda x: x.get("score", 0), reverse=True)
            return normalised_candidates

        def apply_candidate_scope_filter(
            candidates: list[dict[str, Any]],
            phase: str,
        ) -> list[dict[str, Any]]:
            if not candidate_scope_active_prefix or candidate_scope_filter_debug is None:
                return candidates
            filtered, phase_debug = self._beam_filter_candidates_by_active_source_prefix(
                candidates,
                candidate_scope_active_prefix,
                phase,
            )
            candidate_scope_filter_debug["phases"].append(phase_debug)
            candidate_scope_filter_debug["total_dropped_foreign_count"] += phase_debug[
                "dropped_foreign_count"
            ]
            candidate_scope_filter_debug["total_missing_identity_count"] += phase_debug[
                "missing_identity_count"
            ]
            return filtered

        for label, variant_query in variants:
            payload = {
                "message": variant_query,
                "max_concepts": per_variant_top_k,
                "agent_id": user_id,
                "scope": "agent",
                "include_verbatim": include_verbatim,
                "model_id": "beam-pith-adapter",
                "platform_hint": "memory-benchmarks",
            }
            data = await self._conversation_search(payload, user_id)
            concepts = data.get("activated_concepts", []) if isinstance(data, dict) else []
            variant_debug.append(
                {
                    "label": label,
                    "query": variant_query,
                    "result_count": len(concepts),
                }
            )

            for rank, c in enumerate(concepts, start=1):
                add_concept_to_aggregate(c, label, rank, "initial")

        normalised = build_normalised_candidates()
        normalised = apply_candidate_scope_filter(normalised, "initial")
        source_set_rerank_debug: dict[str, Any] | None = None
        source_context_pack_debug: dict[str, Any] | None = None
        source_set_assembly_debug: dict[str, Any] | None = None
        candidate_recall_repair_debug: dict[str, Any] | None = None
        if source_set_assembly and (metadata or {}).get("benchmark") == "beam" and include_verbatim:
            answer_window = int((metadata or {}).get("answer_window") or 10)
            source_set_candidate_surface = normalised
            source_set_facets = variants

            def apply_answer_window_challenger(
                source_set_normalised: list[dict[str, Any]],
                candidate_surface: list[dict[str, Any]],
                assembly_debug: dict[str, Any],
                facets: list[tuple[str, str]],
            ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
                packer_normalised, packer_debug = self._beam_pack_answer_window(
                    candidate_surface,
                    query,
                    question_type,
                    answer_window,
                    max(top_k, 24),
                )
                source_set_metrics = evaluate_beam_answer_window_metrics_for_candidates(
                    candidate_surface,
                    query,
                    question_type,
                    assembly_debug.get("ordered_original_ranks", []),
                    answer_window,
                    facets=facets,
                )
                packer_metrics = evaluate_beam_answer_window_metrics_for_candidates(
                    candidate_surface,
                    query,
                    question_type,
                    packer_debug.get("ordered_original_ranks", []),
                    answer_window,
                    facets=facets,
                )
                challenger_debug = choose_beam_answer_window_challenger(
                    assembly_debug,
                    packer_debug,
                    source_set_metrics,
                    packer_metrics,
                )
                assembly_debug["answer_window_challenger"] = challenger_debug
                selected_normalised = source_set_normalised
                if challenger_debug["decision"] == "packer_promoted":
                    assembly_debug["packer_challenger_debug"] = packer_debug
                    assembly_debug["ordered_original_ranks"] = packer_debug.get(
                        "ordered_original_ranks", []
                    )
                    assembly_debug["selected_reasons"] = packer_debug.get(
                        "selected_reasons", []
                    )
                    selected_normalised = packer_normalised

                source_pressure_enabled = bool(
                    (metadata or {}).get("beam_source_pressure_merge", True)
                )
                if not source_pressure_enabled:
                    assembly_debug["source_pressure_merge"] = {"enabled": False}
                    return selected_normalised, assembly_debug

                pressure = merge_beam_late_source_pressure(
                    candidate_surface,
                    query,
                    question_type,
                    challenger_debug.get("selected_ordered_original_ranks", []),
                    answer_window,
                    facets=facets,
                )
                assembly_debug["source_pressure_merge"] = pressure["debug"]
                if pressure["debug"]["decision"] == "source_pressure_merged":
                    ordered_ranks = pressure.get("selected_ordered_original_ranks", [])
                    assembly_debug["ordered_original_ranks"] = ordered_ranks
                    assembly_debug["selected_reasons"] = [
                        {
                            "id": candidate_surface[int(rank) - 1].get("id", ""),
                            "from_rank": int(rank),
                            "to_rank": to_rank,
                            "reason": "late_source_pressure_merge",
                        }
                        for to_rank, rank in enumerate(ordered_ranks[:answer_window], start=1)
                        if 1 <= int(rank) <= len(candidate_surface)
                    ]
                    return [
                        candidate_surface[int(rank) - 1]
                        for rank in ordered_ranks
                        if 1 <= int(rank) <= len(candidate_surface)
                    ], assembly_debug
                return selected_normalised, assembly_debug

            source_set_normalised, source_set_assembly_debug = assemble_beam_source_set_context(
                source_set_candidate_surface,
                query,
                question_type,
                answer_window,
                max(top_k, 24),
                facets=variants,
            )
            normalised, source_set_assembly_debug = apply_answer_window_challenger(
                source_set_normalised,
                source_set_candidate_surface,
                source_set_assembly_debug,
                source_set_facets,
            )
            first_pass_assembly_debug = source_set_assembly_debug
            repair_queries = self._beam_candidate_recall_repair_queries(
                query,
                question_type,
                first_pass_assembly_debug,
            )
            candidate_recall_repair_debug = {
                "enabled": True,
                "triggered": bool(repair_queries),
                "trigger_reasons": self._beam_candidate_recall_repair_trigger_reasons(
                    source_set_assembly_debug,
                    question_type,
                ),
                "repair_query_count": len(repair_queries),
                "repair_candidate_count": 0,
                "new_candidate_count": 0,
                "fusion": "rrf_guarded",
                "used_gold": False,
                "queries": [],
            }
            if repair_queries:
                for label, repair_query in repair_queries:
                    payload = {
                        "message": repair_query,
                        "max_concepts": _BEAM_RECALL_REPAIR_TOP_K,
                        "agent_id": user_id,
                        "scope": "agent",
                        "include_verbatim": include_verbatim,
                        "model_id": "beam-pith-adapter",
                        "platform_hint": "memory-benchmarks",
                    }
                    data = await self._conversation_search(payload, user_id)
                    concepts = data.get("activated_concepts", []) if isinstance(data, dict) else []
                    candidate_recall_repair_debug["repair_candidate_count"] += len(concepts)
                    candidate_recall_repair_debug["queries"].append(
                        {
                            "label": label,
                            "query": repair_query,
                            "result_count": len(concepts),
                        }
                    )
                    variant_debug.append(
                        {
                            "label": label,
                            "query": repair_query,
                            "result_count": len(concepts),
                            "phase": "candidate_recall_repair",
                        }
                    )
                    for rank, c in enumerate(concepts, start=1):
                        if add_concept_to_aggregate(c, label, rank, "repair"):
                            candidate_recall_repair_debug["new_candidate_count"] += 1
                if candidate_recall_repair_debug["repair_candidate_count"]:
                    normalised = build_normalised_candidates()
                    normalised = apply_candidate_scope_filter(normalised, "repair")
                    source_set_candidate_surface = normalised
                    source_set_facets = variants + repair_queries
                    source_set_normalised, source_set_assembly_debug = assemble_beam_source_set_context(
                        source_set_candidate_surface,
                        query,
                        question_type,
                        answer_window,
                        max(top_k, 24),
                        facets=variants + repair_queries,
                    )
                    source_set_assembly_debug["candidate_recall_repair_first_pass"] = {
                        "fallback_reason": first_pass_assembly_debug.get("fallback_reason"),
                        "trigger_reasons": candidate_recall_repair_debug["trigger_reasons"],
                        "unresolved_slots": first_pass_assembly_debug.get("unresolved_slots", []),
                    }
                    normalised, source_set_assembly_debug = apply_answer_window_challenger(
                        source_set_normalised,
                        source_set_candidate_surface,
                        source_set_assembly_debug,
                        source_set_facets,
                    )
            if source_set_assembly_debug.get("fallback_reason") == "NO_BUNDLE_FORMED_FALLBACK":
                fallback_normalised, fallback_debug = self._beam_pack_answer_window(
                    normalised,
                    query,
                    question_type,
                    answer_window,
                    max(top_k, 24),
                )
                normalised = fallback_normalised
                source_set_assembly_debug["fallback_packer_debug"] = fallback_debug
                source_set_assembly_debug["ordered_original_ranks"] = fallback_debug.get(
                    "ordered_original_ranks", []
                )
                source_set_assembly_debug["selected_reasons"] = fallback_debug.get(
                    "selected_reasons", []
                )
        elif source_context_pack and (metadata or {}).get("benchmark") == "beam" and include_verbatim:
            answer_window = int((metadata or {}).get("answer_window") or 10)
            normalised, source_context_pack_debug = self._beam_pack_answer_window(
                normalised,
                query,
                question_type,
                answer_window,
                max(top_k, 24),
            )
            source_context_pack_debug["facet_count"] = len(variants)
        elif rerank and (metadata or {}).get("benchmark") == "beam" and include_verbatim:
            answer_window = int((metadata or {}).get("answer_window") or 10)
            normalised, source_set_rerank_debug = self._beam_source_set_rerank(
                normalised,
                question_type,
                answer_window,
                max(top_k, 24),
            )
        if score_debug:
            logger.info(
                "BEAM_PITH_SEARCH question_type=%s variants=%d include_verbatim=%s top_results=%d",
                question_type,
                len(variants),
                include_verbatim,
                len(normalised),
            )
        query_debug = {
            "strategy": (
                "beam_source_set_assembly_v1"
                if source_set_assembly
                else "beam_source_context_pack_v1"
                if source_context_pack
                else "beam_multi_query_v1"
            ),
            "question_type": question_type,
            "include_verbatim": include_verbatim,
            "per_variant_top_k": per_variant_top_k,
            "variants": variant_debug,
        }
        if source_set_assembly_debug is not None:
            query_debug["source_set_assembly"] = source_set_assembly_debug
        if candidate_recall_repair_debug is not None:
            query_debug["candidate_recall_repair"] = candidate_recall_repair_debug
        if source_context_pack_debug is not None:
            query_debug["source_context_pack"] = source_context_pack_debug
        if source_set_rerank_debug is not None:
            query_debug["source_set_rerank"] = source_set_rerank_debug
        if candidate_scope_filter_debug is not None:
            query_debug["candidate_scope_filter"] = candidate_scope_filter_debug
        return {
            "results": normalised[: max(top_k, 24)],
            "query_debug": query_debug,
        }
