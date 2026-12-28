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
