"""Index-cache effectiveness must be observable.

A verified `--mode full` run reported `embed-cache=16 entries` from Phase 2
onward — pinned at `_INDEX_CACHE_MAX` — so the cache was evicting during the
36- and 28-cell sweeps. Entry count alone cannot say whether those evictions
cost re-encodes, so hit/miss/eviction counters are needed before changing the
eviction policy.
"""

from __future__ import annotations

import numpy as np
import pytest

from benchmark.memory.strategies import embeddings_strategy as es


@pytest.fixture(autouse=True)
def _isolate_cache():
    """Each test gets a clean module-level cache and counters."""
    es._INDEX_CACHE.clear()
    es._INDEX_CACHE_ORDER.clear()
    es.reset_index_cache_stats()
    yield
    es._INDEX_CACHE.clear()
    es._INDEX_CACHE_ORDER.clear()
    es.reset_index_cache_stats()


def _store(key: str) -> None:
    es._INDEX_CACHE[key] = (np.zeros((1, 2)), [key], np.ones(1), None)
    es._INDEX_CACHE_ORDER.append(key)


@pytest.mark.unit
def test_stats_start_at_zero() -> None:
    assert es.index_cache_stats() == {"hits": 0, "misses": 0, "evictions": 0}


@pytest.mark.unit
def test_eviction_is_counted() -> None:
    for i in range(es._INDEX_CACHE_MAX):
        _store(f"key-{i}")

    es._evict_index_cache_if_needed()

    assert es.index_cache_stats()["evictions"] == 1
    assert len(es._INDEX_CACHE) == es._INDEX_CACHE_MAX - 1


@pytest.mark.unit
def test_repeated_eviction_accumulates() -> None:
    for i in range(es._INDEX_CACHE_MAX + 3):
        _store(f"key-{i}")

    es._evict_index_cache_if_needed()

    # Evicts until strictly below the ceiling, counting every removal.
    assert es.index_cache_stats()["evictions"] >= 4


@pytest.mark.unit
def test_reset_clears_counters() -> None:
    es.record_index_cache_hit()
    es.record_index_cache_miss()
    assert es.index_cache_stats()["hits"] == 1
    assert es.index_cache_stats()["misses"] == 1

    es.reset_index_cache_stats()

    assert es.index_cache_stats() == {"hits": 0, "misses": 0, "evictions": 0}


@pytest.mark.unit
def test_cache_budget_adapts_entry_count_to_matrix_size() -> None:
    """A fixed entry count under-provisions small models and over-provisions large ones.

    On the 5,879-memory LoCoMo corpus one cached matrix is 8.6 MB at 384-dim but
    57.4 MB at 2560-dim, so a flat 16-entry ceiling spans 138 MB to 919 MB. The
    budget is expressed in bytes so the admissible entry count follows the real
    footprint.
    """
    small = es.index_cache_capacity_for(bytes_per_entry=9 * 1024 * 1024)
    large = es.index_cache_capacity_for(bytes_per_entry=57 * 1024 * 1024)

    assert small > 16, "small matrices should get more slots than the old flat 16"
    assert large >= 16, "large matrices must not lose capacity versus the old ceiling"
    assert small > large


@pytest.mark.unit
def test_budget_preserves_the_previous_worst_case_footprint() -> None:
    """Budget is derived from today's worst case (16 x 57.4 MB), not invented."""
    assert es._INDEX_CACHE_MAX_BYTES >= 919 * 1024 * 1024


@pytest.mark.unit
def test_eviction_respects_the_byte_budget() -> None:
    """Entries are evicted until the incoming matrix fits the budget."""
    entry_bytes = es._INDEX_CACHE_MAX_BYTES // 4
    rows = max(1, entry_bytes // (4 * 256))
    for i in range(4):
        key = f"big-{i}"
        es._INDEX_CACHE[key] = (
            np.zeros((rows, 256), dtype=np.float32),
            [key],
            np.ones(rows, dtype=np.float32),
            None,
        )
        es._INDEX_CACHE_ORDER.append(key)

    es._evict_index_cache_if_needed(incoming_bytes=entry_bytes)

    assert es.index_cache_stats()["evictions"] >= 1
    assert len(es._INDEX_CACHE) < 4
