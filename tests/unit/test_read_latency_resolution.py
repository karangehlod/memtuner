"""ReadResponse.latency_ms is what the study reports as P50/P90/P99.

`time.monotonic()` resolves to one system timer tick on Windows (measured:
0.015625 s — the same as `time.time()`), so an in-memory read completes inside
a single tick and reports 0.0 ms. A verified `--mode full` run showed
`p50=0.0ms` on every semantic cell and `p50:16.0ms p90:31.0ms p99:32.0ms` on
its winner: all multiples of the tick. Durations must use `perf_counter()`.
"""

from __future__ import annotations

import pytest

from benchmark.memory.long_term.entity_store import EntityStore
from benchmark.memory.long_term.episodic_store import EpisodicStore
from benchmark.memory.long_term.preference_store import PreferenceStore
from benchmark.memory.long_term.semantic_store import SemanticStore
from benchmark.memory.short_term.context_buffer import ContextBuffer
from benchmark.memory.short_term.episodic_buffer import EpisodicBuffer
from benchmark.memory.short_term.scratchpad import Scratchpad
from benchmark.models.memory_event import MemoryEvent, MemoryType
from benchmark.models.query import ReadQuery, ReadQueryContext

FIXED_TIMESTAMP = 1_700_000_000.0


def _event(event_id: str) -> MemoryEvent:
    return MemoryEvent(
        id=event_id,
        user_id="user-a",
        type=MemoryType.EPISODIC,
        content="The user prefers Postgres over Pinecone for vector storage",
        timestamp=FIXED_TIMESTAMP,
        importance=0.8,
        entities=["postgres"],
        task_id="test",
    )


def _query() -> ReadQuery:
    return ReadQuery(
        query="postgres vector storage",
        top_k=5,
        context=ReadQueryContext(dataset_day=0, task_id="test", user_id="user-a"),
    )


MODULE_FACTORIES = [
    ("EpisodicStore", EpisodicStore),
    ("PreferenceStore", PreferenceStore),
    ("SemanticStore", SemanticStore),
    ("EntityStore", EntityStore),
    ("ContextBuffer", ContextBuffer),
    ("Scratchpad", Scratchpad),
    ("EpisodicBuffer", lambda: EpisodicBuffer(capacity=50)),
]
MODULE_IDS = [name for name, _ in MODULE_FACTORIES]


@pytest.mark.unit
@pytest.mark.parametrize("name,factory", MODULE_FACTORIES, ids=MODULE_IDS)
def test_read_latency_is_measurable(name, factory) -> None:
    module = factory()
    module.write(_event("M-001"))

    response = module.read(_query())

    assert response.latency_ms > 0.0, (
        f"{name} reported 0.0 ms for an in-memory read — the duration clock is "
        "too coarse to measure it"
    )


@pytest.mark.unit
@pytest.mark.parametrize("name,factory", MODULE_FACTORIES, ids=MODULE_IDS)
def test_repeated_reads_are_not_tick_quantized(name, factory) -> None:
    module = factory()
    module.write(_event("M-001"))

    latencies = {round(module.read(_query()).latency_ms, 9) for _ in range(40)}

    assert len(latencies) > 1, (
        f"{name} produced a single quantized latency across 40 reads: {latencies}"
    )
