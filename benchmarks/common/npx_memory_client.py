"""
NpxMemory Client
================

Async client for the MCP "memory" provider accessed via `npx mcporter call`.

This client mirrors the :class:`Mem0Client` interface so that benchmark runners
can swap memory providers without changing their pipeline code.

Backend
-------
The provider is the ``memory`` MCP server exposed through mcporter.  All calls
go through::

    npx mcporter call memory.<tool> <key=value> ...

The available tools are:

- ``save_memory(content, name?, path?, tags?)``  → save a note
- ``search_memory(query, k?)``                   → semantic search
- ``delete_memory(memory_id)``                   → delete a single note
- ``memory_tree()``                              → directory tree
- ``grep_memory(pattern, flags?)``               → text search
- ``find_memory(args?)``                         → file search

User isolation is achieved by storing each user's memories under a distinct
path prefix (``users/{user_id}``).  Search results are filtered by that
prefix so that one user's memories don't leak into another's results.

Both modes expose the same async interface as Mem0Client:
    client.add(messages, user_id, ...)
    client.search(query, user_id, top_k=200, ...)
    client.delete_user(user_id)
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import shlex
import time
from datetime import datetime, timezone
from typing import Any

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_USER_PATH_PREFIX = "users"  # memories saved under  users/{user_id}


# ---------------------------------------------------------------------------
# Subprocess helpers
# ---------------------------------------------------------------------------


async def _mcporter_call(tool: str, args: dict[str, str]) -> Any:
    """Run ``npx mcporter call memory.<tool> key=value ...`` and parse JSON.

    Args:
        tool: Tool name (e.g. "save_memory", "search_memory").
        args: Dict of key=value arguments.  Values are shell-escaped.

    Returns:
        Parsed JSON from the ``result`` wrapper.

    Raises:
        RuntimeError: If the subprocess fails or output can't be parsed.
    """
    cmd = ["npx", "mcporter", "call", f"memory.{tool}"]
    for k, v in args.items():
        cmd.append(f"{k}={v}")

    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    stdout, stderr = await proc.communicate()

    if proc.returncode != 0:
        err = stderr.decode(errors="replace")[:500]
        raise RuntimeError(f"mcporter call failed (rc={proc.returncode}): {err}")

    raw = stdout.decode(errors="replace").strip()
    if not raw:
        return None

    # mcporter wraps output as  {"result": "<json-string>"}
    try:
        wrapper = json.loads(raw)
    except json.JSONDecodeError:
        # Sometimes the output is bare JSON (no wrapper)
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            raise RuntimeError(f"mcporter output not valid JSON: {raw[:300]}")

    result_str = wrapper.get("result") if isinstance(wrapper, dict) else None
    if result_str is None:
        return wrapper  # already parsed

    # The inner result is itself a JSON string
    if isinstance(result_str, str):
        try:
            return json.loads(result_str)
        except json.JSONDecodeError:
            return result_str  # return as-is if not JSON
    return result_str


def _shell_escape(s: str) -> str:
    """Escape a string for use as a shell argument value after key=."""
    # For mcporter key=value args, we need to handle special characters
    # but NOT quote the whole thing (mcporter parses key=value directly).
    # Replace newlines and quotes that would break the CLI parsing.
    s = s.replace("\n", " ").replace("\r", " ")
    s = s.replace('"', '\\"')
    return s


# ---------------------------------------------------------------------------
# NpxMemoryClient
# ---------------------------------------------------------------------------


class NpxMemoryClient:
    """Async memory client backed by the MCP ``memory`` provider via mcporter.

    This client provides the same async interface as :class:`Mem0Client`,
    enabling direct swap-in for benchmark runners.

    Key design decisions
    --------------------
    - **User isolation**: Memories are namespaced under ``users/{user_id}/``
      using the ``path`` argument of ``save_memory``.  Search results are
      filtered by path prefix so one user cannot see another's memories.
    - **Add → save_memory**: Each chunk of messages is serialised into a
      single content string and saved as one memory note.
    - **Search → search_memory + path filter**: ``search_memory`` returns
      globally ranked results; we filter to only the requesting user's
      path.  Since the MCP provider does not return numeric relevance
      scores, we assign a position-based score (1.0 for the first result,
      decaying linearly) so the benchmark can rank results.
    - **Delete → find + delete_memory**: We use ``find_memory`` to list all
      files under a user's path, parse out memory IDs, and delete them one
      by one.

    Args:
        max_retries: Maximum retry attempts for subprocess calls.
        retry_delay: Base delay in seconds between retries (doubles each attempt).
        timeout: Subprocess timeout in seconds.
        concurrency: Max concurrent mcporter calls.
        base_path: Root path prefix for benchmark memories.
            Defaults to ``benchmarks``.
    """

    def __init__(
        self,
        max_retries: int = 3,
        retry_delay: float = 2.0,
        timeout: float = 120.0,
        concurrency: int = 5,
        base_path: str = "benchmarks",
    ):
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self.timeout = timeout
        self.concurrency = concurrency
        self.base_path = base_path
        self._semaphore = asyncio.Semaphore(concurrency)
        # Cache: user_id -> list of memory IDs for faster delete
        self._user_memory_ids: dict[str, list[str]] = {}

    async def close(self) -> None:
        """No-op; kept for interface compatibility with Mem0Client."""

    async def __aenter__(self) -> NpxMemoryClient:
        return self

    async def __aexit__(self, *exc: Any) -> None:
        await self.close()

    # =========================================================================
    # Internal helpers
    # =========================================================================

    async def _call(self, tool: str, args: dict[str, str]) -> Any:
        """Call mcporter with retries and concurrency limiting."""
        for attempt in range(self.max_retries):
            try:
                async with self._semaphore:
                    result = await asyncio.wait_for(
                        _mcporter_call(tool, args),
                        timeout=self.timeout,
                    )
                return result
            except Exception as exc:
                logger.warning(
                    "mcporter call attempt %d/%d failed (%s): %s",
                    attempt + 1, self.max_retries, tool, str(exc)[:200],
                )
                if attempt < self.max_retries - 1:
                    await asyncio.sleep(self.retry_delay * (attempt + 1))
                else:
                    logger.error("mcporter call failed after %d attempts for %s", self.max_retries, tool)
                    raise

    def _user_path(self, user_id: str) -> str:
        """Return the path prefix for a user's memories."""
        return f"{self.base_path}/{_USER_PATH_PREFIX}/{user_id}"

    @staticmethod
    def _messages_to_content(messages: list[dict[str, str]]) -> str:
        """Serialise a list of chat messages into a single content string.

        Each message becomes ``role: content`` on its own line.
        """
        parts = []
        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            parts.append(f"{role}: {content}")
        return "\n".join(parts)

    @staticmethod
    def _extract_memory_id_from_path(file_path: str) -> str | None:
        """Try to extract a memory UUID from a file path.

        Memory files are stored as ``<name-slug>-<uuid>.md``.
        """
        # UUID pattern: 8-4-4-4-12 hex chars
        match = re.search(r"([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})", file_path)
        if match:
            return match.group(1)
        return None

    # =========================================================================
    # Add
    # =========================================================================

    async def add(
        self,
        messages: list[dict[str, str]],
        user_id: str,
        observation_date: str | None = None,
        timestamp: int | None = None,
        custom_instructions: str | None = None,
        metadata: dict | None = None,
    ) -> dict | None:
        """Add memories from a conversation.

        Each call serialises the messages into one memory note and saves it
        under the user's path.

        Returns dict with "results" key listing saved memory, or None on failure.
        """
        content = self._messages_to_content(messages)
        if not content.strip():
            return {"results": []}

        # Build optional context to prepend
        context_parts: list[str] = []
        if timestamp is not None:
            try:
                dt = datetime.fromtimestamp(timestamp, tz=timezone.utc)
                context_parts.append(f"[Date: {dt.strftime('%Y-%m-%d %H:%M UTC')}]")
            except (OSError, ValueError):
                pass
        elif observation_date is not None:
            context_parts.append(f"[Date: {observation_date}]")

        if custom_instructions:
            context_parts.append(f"[Instructions: {custom_instructions}]")

        if context_parts:
            content = "\n".join(context_parts) + "\n" + content

        # Build tags from metadata
        tags: list[str] = []
        if metadata:
            tags.append(f"user:{user_id}")
            for k, v in metadata.items():
                tags.append(f"{k}:{v}")

        user_path = self._user_path(user_id)

        # Generate a short name from the first message content
        first_content = ""
        for msg in messages:
            c = msg.get("content", "").strip()
            if c:
                first_content = c[:50]
                break
        name = f"Memory {first_content[:30]}..." if first_content else "Memory"

        args: dict[str, str] = {
            "content": _shell_escape(content),
            "name": _shell_escape(name),
            "path": _shell_escape(user_path),
        }
        if tags:
            args["tags"] = _shell_escape(json.dumps(tags))

        try:
            result = await self._call("save_memory", args)
        except Exception as exc:
            logger.error("ADD failed for user=%s: %s", user_id, str(exc)[:200])
            return None

        # Normalise output to match Mem0Client format
        if isinstance(result, dict) and result.get("id"):
            memory_id = result["id"]
            # Track for later deletion
            if user_id not in self._user_memory_ids:
                self._user_memory_ids[user_id] = []
            self._user_memory_ids[user_id].append(memory_id)

            return {
                "results": [
                    {
                        "id": memory_id,
                        "memory": content[:200],  # first 200 chars as the "memory" text
                        "event": "ADD",
                    }
                ]
            }

        return {"results": []}

    # =========================================================================
    # Search
    # =========================================================================

    async def search(
        self,
        query: str,
        user_id: str,
        top_k: int = 200,
        rerank: bool = False,
        score_debug: bool = False,
    ) -> list[dict]:
        """Search memories for a specific user.

        Strategy (hybrid):
            1. **Semantic search** via ``search_memory`` with generous ``k``,
               then filter results by the user's path prefix.
            2. **Path discovery** via ``find_memory`` to list all memory files
               under the user's path; this discovers memories that semantic
               search might miss (e.g. recent saves not yet indexed).
            3. **Grep fallback** via ``grep_memory`` with keywords from the
               query, also filtered by path.

        Results from all three sources are merged (deduplicated by ID) and
        scored.  Since the MCP provider doesn't return numeric relevance
        scores, we assign:
            - Semantic search results: position-based score (1.0 → 0.5 decay)
            - Path-discovered results: 0.3 base score
            - Grep results: 0.2 base score

        Returns list of results sorted by score descending.
        """
        user_path = self._user_path(user_id)
        seen_ids: set[str] = set()
        merged: list[dict] = []

        # --- Phase 1: Semantic search ---
        search_k = min(top_k * 5, 1000)
        sem_args: dict[str, str] = {
            "query": _shell_escape(query),
            "k": str(search_k),
        }

        try:
            raw_results = await self._call("search_memory", sem_args)
            if isinstance(raw_results, list):
                sem_filtered = [
                    r for r in raw_results
                    if isinstance(r, dict) and r.get("path", "").startswith(user_path)
                ]
                for idx, r in enumerate(sem_filtered):
                    mid = r.get("id", "")
                    if mid and mid in seen_ids:
                        continue
                    if mid:
                        seen_ids.add(mid)
                    total = len(sem_filtered)
                    score = round(1.0 - (idx / max(total, 1)) * 0.5, 4)
                    merged.append({**r, "_score": score, "_source": "semantic"})
        except Exception as exc:
            logger.warning("Semantic search failed for user=%s: %s", user_id, str(exc)[:200])

        # --- Phase 2: Path discovery via find_memory ---
        if len(merged) < top_k:
            discovered = await self._discover_user_memories(user_id, user_path)
            for r in discovered:
                mid = r.get("id", "")
                if mid and mid in seen_ids:
                    continue
                if mid:
                    seen_ids.add(mid)
                merged.append({**r, "_score": 0.3, "_source": "path_discovery"})

        # --- Phase 3: Grep fallback ---
        if len(merged) < top_k:
            grep_results = await self._grep_search(query, user_path)
            for r in grep_results:
                mid = r.get("id", "")
                if mid and mid in seen_ids:
                    continue
                if mid:
                    seen_ids.add(mid)
                merged.append({**r, "_score": 0.2, "_source": "grep"})

        # --- Normalise to Mem0Client format ---
        normalised: list[dict[str, Any]] = []
        for r in merged:
            score = r.get("_score", 0.0)
            source = r.get("_source", "unknown")

            entry: dict[str, Any] = {
                "memory": r.get("content", ""),
                "score": score,
                "id": r.get("id", ""),
            }
            if r.get("path"):
                entry["path"] = r["path"]
            if r.get("name"):
                entry["name"] = r["name"]
            if r.get("tags"):
                entry["tags"] = r["tags"]
            if score_debug:
                entry["score_debug"] = {
                    "combined_score": score,
                    "source": f"npx_memory_{source}",
                }
            normalised.append(entry)

        normalised.sort(key=lambda x: x.get("score", 0), reverse=True)
        return normalised[:top_k]

    async def _discover_user_memories(
        self,
        user_id: str,
        user_path: str,
    ) -> list[dict]:
        """Discover all memories for a user by searching with the user_id as query.

        This is more reliable than find_memory because search_memory returns
        structured data including the memory content and ID.
        """
        results: list[dict] = []

        # Search with user_id as part of the query to bias toward user's namespace
        try:
            raw = await self._call(
                "search_memory",
                {"query": _shell_escape(user_id), "k": "200"},
            )
            if isinstance(raw, list):
                for r in raw:
                    if isinstance(r, dict) and r.get("path", "").startswith(user_path):
                        results.append(r)
        except Exception:
            pass

        # Also try find_memory to list files under the user's path
        try:
            find_result = await self._call(
                "find_memory",
                {"args": f"-path '*/{user_path}/*' -name '*.md'"},
            )
            if isinstance(find_result, str) and find_result.strip():
                for line in find_result.strip().splitlines():
                    mid = self._extract_memory_id_from_path(line.strip())
                    if mid and not any(r.get("id") == mid for r in results):
                        # We have an ID but no content; add a stub
                        results.append({"id": mid, "content": "", "path": user_path})
        except Exception:
            pass

        return results

    async def _grep_search(
        self,
        query: str,
        user_path: str,
    ) -> list[dict]:
        """Fallback search using grep_memory, filtered by user path.

        Searches for the query keywords in memory files.
        """
        # Use the first few words of the query as the grep pattern
        pattern = " ".join(query.split()[:5])

        args: dict[str, str] = {
            "pattern": _shell_escape(pattern),
            "flags": "-i -l",  # case-insensitive, filenames only
        }

        try:
            result = await self._call("grep_memory", args)
        except Exception:
            return []

        if not isinstance(result, str) or not result.strip():
            return []

        # Parse matching file paths
        matching_ids: list[str] = []
        for line in result.strip().splitlines():
            line = line.strip()
            if line and user_path in line:
                mid = self._extract_memory_id_from_path(line)
                if mid:
                    matching_ids.append(mid)

        # Return stub entries for grep matches
        return [{"id": mid, "content": "", "path": user_path} for mid in matching_ids]

    # =========================================================================
    # Delete
    # =========================================================================

    async def delete_user(self, user_id: str) -> bool:
        """Delete all memories for a user.

        Uses the cached memory IDs from add() calls first, then falls back
        to finding all memories under the user's path via find_memory and
        grep_memory.
        """
        memory_ids = self._user_memory_ids.pop(user_id, [])
        deleted_count = 0
        failed = 0

        # Phase 1: Delete cached IDs from add() calls
        for mid in memory_ids:
            try:
                await self._call("delete_memory", {"memory_id": mid})
                deleted_count += 1
            except Exception as exc:
                logger.warning("Failed to delete memory %s: %s", mid, str(exc)[:100])
                failed += 1

        # Phase 2: Discover any remaining memories via find_memory
        remaining = await self._find_user_memories(user_id)
        for mid in remaining:
            if mid not in set(memory_ids):
                try:
                    await self._call("delete_memory", {"memory_id": mid})
                    deleted_count += 1
                except Exception as exc:
                    logger.warning("Failed to delete memory %s: %s", mid, str(exc)[:100])
                    failed += 1

        logger.info(
            "Deleted %d memories for user %s (%d failed)",
            deleted_count, user_id, failed,
        )
        return failed == 0 or deleted_count > 0

    async def _find_user_memories(self, user_id: str) -> list[str]:
        """Find all memory IDs for a user.

        Uses the discover method (search + find) and extracts IDs.
        """
        user_path = self._user_path(user_id)
        discovered = await self._discover_user_memories(user_id, user_path)
        return [r["id"] for r in discovered if r.get("id")]

    # =========================================================================
    # Utility methods
    # =========================================================================

    async def memory_tree(self) -> str:
        """Return the full directory tree of all memories."""
        try:
            result = await self._call("memory_tree", {})
            return str(result) if result else ""
        except Exception as exc:
            logger.warning("memory_tree failed: %s", exc)
            return ""

    async def grep_memory(self, pattern: str, flags: str | None = None) -> str:
        """Search memory files using grep."""
        args: dict[str, str] = {"pattern": _shell_escape(pattern)}
        if flags:
            args["flags"] = _shell_escape(flags)
        try:
            result = await self._call("grep_memory", args)
            return str(result) if result else ""
        except Exception as exc:
            logger.warning("grep_memory failed: %s", exc)
            return ""

    async def find_memory(self, args_str: str | None = None) -> str:
        """Search memory files using find."""
        call_args: dict[str, str] = {}
        if args_str:
            call_args["args"] = _shell_escape(args_str)
        try:
            result = await self._call("find_memory", call_args)
            return str(result) if result else ""
        except Exception as exc:
            logger.warning("find_memory failed: %s", exc)
            return ""


# ---------------------------------------------------------------------------
# Helper (mirrors format_search_results from mem0_client)
# ---------------------------------------------------------------------------


def format_npx_search_results(
    search_results: list[dict],
) -> tuple[list[dict], dict | None]:
    """Normalize npx_memory search results into the benchmark output format.

    This mirrors :func:`mem0_client.format_search_results` so benchmark
    runners can use the same post-processing code.

    Returns:
        Tuple of (formatted results list, query_debug dict or None).
    """
    if not search_results:
        return [], None

    query_debug = None
    if isinstance(search_results, dict):
        query_debug = search_results.get("query_debug")
        search_results = search_results.get("results", [])

    sorted_results = sorted(
        search_results, key=lambda x: x.get("score", 0), reverse=True
    )
    formatted: list[dict[str, Any]] = []
    for r in sorted_results:
        entry: dict[str, Any] = {
            "memory": r.get("memory", ""),
            "score": r.get("score", 0),
            "id": r.get("id", ""),
        }
        if r.get("created_at"):
            entry["created_at"] = r["created_at"]
        if r.get("updated_at"):
            entry["updated_at"] = r["updated_at"]
        if r.get("score_debug"):
            entry["score_debug"] = r["score_debug"]
        formatted.append(entry)
    return formatted, query_debug
