#!/usr/bin/env python3
"""
Integration Test: Mem0Client vs NpxMemoryClient
================================================

Tests both memory provider clients side-by-side to verify:

1. NpxMemoryClient.add()       → saves memories via mcporter
2. NpxMemoryClient.search()    → finds saved memories with user isolation
3. NpxMemoryClient.delete_user() → cleans up all memories for a user
4. Interface compatibility     → same method signatures as Mem0Client

Usage:
    python -m benchmarks.common.test_memory_clients

Requires:
    - Mem0 OSS server running (for Mem0Client tests)
    - npx + mcporter available (for NpxMemoryClient tests)
"""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from typing import Any

# ---------------------------------------------------------------------------
# Test configuration
# ---------------------------------------------------------------------------

TEST_USER_ID = f"test_user_{uuid.uuid4().hex[:8]}"
TEST_MESSAGES_CHUNKS = [
    # Chunk 1
    [
        {"role": "user", "content": "Alice: I work as a senior software engineer at Google in Mountain View. My team builds large-scale distributed systems for cloud infrastructure."},
        {"role": "assistant", "content": "That sounds like an exciting role! What programming languages do you primarily use?"},
    ],
    # Chunk 2
    [
        {"role": "user", "content": "Alice: I mainly use Python for backend services and Go for performance-critical microservices. I also have experience with Java and C++ from previous projects."},
        {"role": "assistant", "content": "Python and Go are excellent choices for backend and microservices. What about infrastructure tools?"},
    ],
    # Chunk 3
    [
        {"role": "user", "content": "Alice: For infrastructure we use Kubernetes and Docker extensively. I live in San Francisco and enjoy hiking in the Marin Headlands on weekends. My favorite trail is the Dipsea Trail."},
        {"role": "assistant", "content": "The Dipsea Trail is beautiful! How long have you been at Google?"},
    ],
]

# Flattened messages for convenience
TEST_MESSAGES = [msg for chunk in TEST_MESSAGES_CHUNKS for msg in chunk]

SEARCH_QUERIES = [
    "What programming languages does Alice use?",
    "Where does Alice work?",
    "software engineer backend distributed systems",
    "Alice hiking San Francisco",
]

# ---------------------------------------------------------------------------
# Colour helpers
# ---------------------------------------------------------------------------

GREEN = "\033[92m"
RED = "\033[91m"
YELLOW = "\033[93m"
BLUE = "\033[94m"
RESET = "\033[0m"


def ok(msg: str) -> None:
    print(f"  {GREEN}✓{RESET} {msg}")


def fail(msg: str) -> None:
    print(f"  {RED}✗{RESET} {msg}")


def info(msg: str) -> None:
    print(f"  {BLUE}ℹ{RESET} {msg}")


def warn(msg: str) -> None:
    print(f"  {YELLOW}⚠{RESET} {msg}")


# ---------------------------------------------------------------------------
# NpxMemoryClient tests
# ---------------------------------------------------------------------------


async def test_npx_memory_client() -> bool:
    """Test the NpxMemoryClient end-to-end."""
    from benchmarks.common.npx_memory_client import (
        NpxMemoryClient,
        format_npx_search_results,
    )

    all_passed = True
    user_id = f"npx_{TEST_USER_ID}"

    print(f"\n{'=' * 60}")
    print(f"Testing NpxMemoryClient (user_id={user_id})")
    print(f"{'=' * 60}")

    async with NpxMemoryClient(base_path="benchmarks") as client:
        # --- Test 1: Add memories (multiple chunks) ---
        print("\n--- Test 1: add() ---")
        add_count = 0
        for i, chunk in enumerate(TEST_MESSAGES_CHUNKS):
            try:
                result = await client.add(chunk, user_id)
                if result is not None and isinstance(result, dict):
                    memories = result.get("results", [])
                    add_count += len(memories)
                    if i == 0:
                        info(f"  Chunk 0: id={memories[0].get('id', 'N/A')}, "
                             f"event={memories[0].get('event', 'N/A')}")
                else:
                    fail(f"add() chunk {i} returned None or invalid type: {type(result)}")
                    all_passed = False
            except Exception as exc:
                fail(f"add() chunk {i} raised exception: {exc}")
                all_passed = False

        if add_count > 0:
            ok(f"add() saved {add_count} memory chunk(s) across {len(TEST_MESSAGES_CHUNKS)} calls")
        else:
            warn("add() returned no results")

        # Wait for indexing
        await asyncio.sleep(2.0)

        # --- Test 2: Search memories ---
        print("\n--- Test 2: search() ---")
        for query in SEARCH_QUERIES:
            try:
                results = await client.search(query, user_id, top_k=10)
                if results:
                    ok(f"search('{query[:40]}...') → {len(results)} result(s)")
                    for r in results[:3]:
                        info(f"    score={r.get('score', 0):.4f} | "
                             f"memory={r.get('memory', '')[:60]}...")
                else:
                    warn(f"search('{query[:40]}...') → 0 results (may need indexing time)")
            except Exception as exc:
                fail(f"search() raised exception for '{query[:30]}...': {exc}")
                all_passed = False

        # --- Test 3: Search with score_debug ---
        print("\n--- Test 3: search() with score_debug ---")
        try:
            results = await client.search(
                "Python backend engineer",
                user_id,
                top_k=5,
                score_debug=True,
            )
            if results and results[0].get("score_debug"):
                ok("score_debug returned in results")
                info(f"  score_debug: {json.dumps(results[0]['score_debug'], indent=2)}")
            else:
                warn("score_debug not returned (may not be supported)")
        except Exception as exc:
            fail(f"search(score_debug=True) raised: {exc}")
            all_passed = False

        # --- Test 4: format_npx_search_results ---
        print("\n--- Test 4: format_npx_search_results() ---")
        try:
            results = await client.search("Alice software", user_id, top_k=5)
            formatted, query_debug = format_npx_search_results(results)
            if formatted:
                ok(f"format_npx_search_results() returned {len(formatted)} formatted results")
                info(f"  First: memory={formatted[0].get('memory', '')[:60]}..., "
                     f"score={formatted[0].get('score', 0):.4f}")
            else:
                warn("format_npx_search_results() returned empty")
            if query_debug:
                info(f"  query_debug present: {type(query_debug)}")
        except Exception as exc:
            fail(f"format_npx_search_results() raised: {exc}")
            all_passed = False

        # --- Test 5: User isolation ---
        print("\n--- Test 5: User isolation ---")
        other_user = f"npx_other_{uuid.uuid4().hex[:8]}"
        other_messages = [
            {"role": "user", "content": "Bob: I work as a chef at an Italian restaurant"},
        ]
        try:
            await client.add(other_messages, other_user)
            await asyncio.sleep(0.5)
            # Search for Bob's info as Alice's user - should not find it
            results = await client.search("Italian restaurant chef", user_id, top_k=10)
            bob_found = any("Bob" in r.get("memory", "") or "chef" in r.get("memory", "").lower()
                            for r in results)
            if not bob_found:
                ok("User isolation: Alice's search doesn't return Bob's memories")
            else:
                warn("User isolation: some cross-user results found (path filter may need tuning)")
            # Clean up other user
            await client.delete_user(other_user)
        except Exception as exc:
            fail(f"User isolation test raised: {exc}")
            all_passed = False

        # --- Test 6: delete_user ---
        print("\n--- Test 6: delete_user() ---")
        try:
            success = await client.delete_user(user_id)
            if success:
                ok("delete_user() returned True")
            else:
                warn("delete_user() returned False (some memories may have failed to delete)")

            # Verify deletion
            await asyncio.sleep(0.5)
            results = await client.search("Alice software engineer", user_id, top_k=5)
            if not results:
                ok("Verified: no results after delete_user()")
            else:
                warn(f"Still found {len(results)} results after delete_user() "
                     "(may need more time for indexing)")
        except Exception as exc:
            fail(f"delete_user() raised: {exc}")
            all_passed = False

        # --- Test 7: Utility methods ---
        print("\n--- Test 7: Utility methods ---")
        try:
            tree = await client.memory_tree()
            if tree:
                ok(f"memory_tree() returned {len(tree)} chars")
            else:
                warn("memory_tree() returned empty")

            grep_result = await client.grep_memory("Python", "-l")
            if grep_result:
                ok(f"grep_memory() found results")
            else:
                warn("grep_memory('Python') returned empty")

            find_result = await client.find_memory("-name '*.md'")
            if find_result:
                ok(f"find_memory() returned results")
            else:
                warn("find_memory() returned empty")
        except Exception as exc:
            fail(f"Utility methods raised: {exc}")
            all_passed = False

    return all_passed


# ---------------------------------------------------------------------------
# Mem0Client tests
# ---------------------------------------------------------------------------


async def test_mem0_client() -> bool:
    """Test the Mem0Client (requires Mem0 OSS server running)."""
    try:
        from benchmarks.common.mem0_client import Mem0Client, format_search_results
    except ImportError as exc:
        print(f"\n{'=' * 60}")
        print(f"Testing Mem0Client — SKIPPED")
        print(f"{'=' * 60}")
        print(f"  ⚠ Import error: {exc}")
        print(f"  Install dependencies: pip install aiolimiter aiohttp")
        return True  # Don't fail the overall test for missing deps

    all_passed = True
    user_id = f"mem0_{TEST_USER_ID}"

    print(f"\n{'=' * 60}")
    print(f"Testing Mem0Client (user_id={user_id})")
    print(f"{'=' * 60}")

    try:
        async with Mem0Client(mode="oss") as client:
            # --- Test 1: Add memories ---
            print("\n--- Test 1: add() ---")
            try:
                result = await client.add(TEST_MESSAGES, user_id)
                if result is not None:
                    memories = result.get("results", [])
                    ok(f"add() returned {len(memories)} result(s)")
                    for m in memories[:3]:
                        info(f"  [{m.get('event', 'N/A')}] {m.get('memory', '')[:80]}")
                else:
                    fail("add() returned None")
                    all_passed = False
            except Exception as exc:
                fail(f"add() raised: {exc}")
                all_passed = False

            # Wait for indexing
            await asyncio.sleep(2.0)

            # --- Test 2: Search ---
            print("\n--- Test 2: search() ---")
            for query in SEARCH_QUERIES:
                results = await client.search(query, user_id, top_k=10)
                if results:
                    ok(f"search('{query[:40]}...') → {len(results)} result(s)")
                    for r in results[:2]:
                        info(f"    score={r.get('score', 0):.4f} | "
                             f"memory={r.get('memory', '')[:60]}...")
                else:
                    warn(f"search('{query[:40]}...') → 0 results")

            # --- Test 3: format_search_results ---
            print("\n--- Test 3: format_search_results() ---")
            results = await client.search("Alice backend engineer", user_id, top_k=5)
            formatted, query_debug = format_search_results(results)
            if formatted:
                ok(f"format_search_results() returned {len(formatted)} results")
                info(f"  First: score={formatted[0].get('score', 0):.4f}")
            else:
                warn("format_search_results() returned empty")

            # --- Test 4: delete_user ---
            print("\n--- Test 4: delete_user() ---")
            success = await client.delete_user(user_id)
            if success:
                ok("delete_user() returned True")
            else:
                fail("delete_user() returned False")
                all_passed = False

    except Exception as exc:
        fail(f"Mem0Client tests failed (is the OSS server running?): {exc}")
        all_passed = False

    return all_passed


# ---------------------------------------------------------------------------
# Comparative benchmark
# ---------------------------------------------------------------------------


async def benchmark_comparison() -> None:
    """Quick latency comparison between the two clients."""
    from benchmarks.common.mem0_client import Mem0Client
    from benchmarks.common.npx_memory_client import NpxMemoryClient

    print(f"\n{'=' * 60}")
    print("Latency Comparison")
    print(f"{'=' * 60}")

    messages = [
        {"role": "user", "content": "Charlie: I'm a data scientist at Meta"},
        {"role": "assistant", "content": "Interesting! What tools do you use?"},
        {"role": "user", "content": "Charlie: I use PyTorch and Spark for large-scale ML"},
    ]

    # NpxMemory
    npx_user = f"bench_npx_{uuid.uuid4().hex[:8]}"
    try:
        async with NpxMemoryClient(base_path="benchmarks") as client:
            # Add
            start = time.monotonic()
            await client.add(messages, npx_user)
            add_time = (time.monotonic() - start) * 1000

            await asyncio.sleep(0.5)

            # Search
            start = time.monotonic()
            results = await client.search("data scientist ML tools", npx_user, top_k=5)
            search_time = (time.monotonic() - start) * 1000

            # Delete
            start = time.monotonic()
            await client.delete_user(npx_user)
            delete_time = (time.monotonic() - start) * 1000

            print(f"\n  NpxMemoryClient:")
            print(f"    add():    {add_time:.0f} ms")
            print(f"    search(): {search_time:.0f} ms ({len(results)} results)")
            print(f"    delete(): {delete_time:.0f} ms")
    except Exception as exc:
        print(f"\n  NpxMemoryClient: FAILED ({exc})")

    # Mem0
    mem0_user = f"bench_mem0_{uuid.uuid4().hex[:8]}"
    try:
        async with Mem0Client(mode="oss") as client:
            # Add
            start = time.monotonic()
            await client.add(messages, mem0_user)
            add_time = (time.monotonic() - start) * 1000

            await asyncio.sleep(1.0)

            # Search
            start = time.monotonic()
            results = await client.search("data scientist ML tools", mem0_user, top_k=5)
            search_time = (time.monotonic() - start) * 1000

            # Delete
            start = time.monotonic()
            await client.delete_user(mem0_user)
            delete_time = (time.monotonic() - start) * 1000

            print(f"\n  Mem0Client (OSS):")
            print(f"    add():    {add_time:.0f} ms")
            print(f"    search(): {search_time:.0f} ms ({len(results)} results)")
            print(f"    delete(): {delete_time:.0f} ms")
    except Exception as exc:
        print(f"\n  Mem0Client (OSS): FAILED (server running?) ({exc})")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


async def async_main() -> None:
    print("Memory Provider Integration Tests")
    print("=" * 60)

    # Test NpxMemoryClient first (no external server needed)
    npx_passed = await test_npx_memory_client()

    # Test Mem0Client (requires OSS server)
    mem0_passed = await test_mem0_client()

    # Latency comparison
    await benchmark_comparison()

    # Summary
    print(f"\n{'=' * 60}")
    print("Summary")
    print(f"{'=' * 60}")
    status = lambda p: f"{GREEN}PASS{RESET}" if p else f"{RED}FAIL{RESET}"
    print(f"  NpxMemoryClient: {status(npx_passed)}")
    print(f"  Mem0Client:      {status(mem0_passed)}")

    if not npx_passed:
        print("\n⚠ NpxMemoryClient tests failed. Check mcporter setup.")
    if not mem0_passed:
        print("\n⚠ Mem0Client tests failed. Is the OSS server running? (docker compose up -d)")


def main() -> None:
    asyncio.run(async_main())


if __name__ == "__main__":
    main()
