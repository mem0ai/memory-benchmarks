"""
Memory Provider Factory
======================

Factory for creating memory client instances based on the ``--memory-provider``
CLI flag.  Supports two providers:

- **mem0** (default): Uses :class:`Mem0Client` with OSS or cloud backend.
- **npx_memory**: Uses :class:`NpxMemoryClient` backed by the MCP memory
  provider via ``npx mcporter call``.

Both clients expose the same async interface::

    client.add(messages, user_id, ...)
    client.search(query, user_id, top_k=200, ...)
    client.delete_user(user_id)

And both work with the ``format_search_results`` helper that the benchmark
runners use to normalise search output.
"""

from __future__ import annotations

import os
from typing import Any, Protocol, runtime_checkable


# ---------------------------------------------------------------------------
# Protocol for the memory client interface
# ---------------------------------------------------------------------------


@runtime_checkable
class MemoryClient(Protocol):
    """Protocol that both Mem0Client and NpxMemoryClient satisfy."""

    async def add(
        self,
        messages: list[dict[str, str]],
        user_id: str,
        observation_date: str | None = None,
        timestamp: int | None = None,
        custom_instructions: str | None = None,
        metadata: dict | None = None,
    ) -> dict | None: ...

    async def search(
        self,
        query: str,
        user_id: str,
        top_k: int = 200,
        rerank: bool = False,
        score_debug: bool = False,
    ) -> list[dict]: ...

    async def delete_user(self, user_id: str) -> bool: ...

    async def close(self) -> None: ...

    async def __aenter__(self) -> "MemoryClient": ...

    async def __aexit__(self, *exc: Any) -> None: ...


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


def create_memory_client(
    provider: str = "mem0",
    *,
    # Mem0-specific kwargs
    mode: str = "oss",
    host: str | None = None,
    api_key: str | None = None,
    rpm: int = 60,
    # NpxMemory-specific kwargs
    base_path: str = "benchmarks",
    concurrency: int = 5,
    # Shared
    max_retries: int = 5,
    retry_delay: float = 5.0,
    timeout: float = 300.0,
) -> MemoryClient:
    """Create a memory client for the specified provider.

    Args:
        provider: ``"mem0"`` for Mem0Client (default) or ``"npx_memory"``
            for NpxMemoryClient.
        mode: Mem0 mode: ``"oss"`` or ``"cloud"``.
        host: Mem0 server URL override.
        api_key: Mem0 cloud API key.
        rpm: Requests-per-minute rate limit (Mem0 only).
        base_path: Root path prefix for npx_memory namespaces.
        concurrency: Max concurrent mcporter calls (npx_memory only).
        max_retries: Max retry attempts.
        retry_delay: Base retry delay in seconds.
        timeout: HTTP/subprocess timeout in seconds.

    Returns:
        A memory client satisfying the MemoryClient protocol.
    """
    if provider == "npx_memory":
        from benchmarks.common.npx_memory_client import NpxMemoryClient

        return NpxMemoryClient(
            max_retries=max_retries,
            retry_delay=retry_delay,
            timeout=timeout,
            concurrency=concurrency,
            base_path=base_path,
        )

    # Default: mem0
    from benchmarks.common.mem0_client import Mem0Client

    backend = os.getenv("MEM0_BACKEND", mode)
    return Mem0Client(
        mode=backend,
        host=host,
        api_key=api_key,
        max_retries=max_retries,
        retry_delay=retry_delay,
        rpm=rpm,
        timeout=timeout,
    )


def get_format_search_results(provider: str = "mem0"):
    """Return the appropriate format_search_results function for the provider.

    Both functions have the same signature and return type, so they can be
    used interchangeably.
    """
    if provider == "npx_memory":
        from benchmarks.common.npx_memory_client import format_npx_search_results
        return format_npx_search_results

    from benchmarks.common.mem0_client import format_search_results
    return format_search_results
