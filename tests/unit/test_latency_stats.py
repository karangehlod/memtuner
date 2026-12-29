"""Tail-latency stats: p99/p99.9/p99.99 with sample-size reliability flags.

Production SLOs are judged at the tail, but a tail percentile estimated
from too few samples is a near-max value, not a percentile.  These tests
pin both the values and the honesty flags.
"""

from __future__ import annotations

import pytest

from benchmark.memory.adapters._sys_metrics import latency_stats

pytestmark = pytest.mark.unit


def test_known_distribution_percentiles() -> None:
    stats = latency_stats([float(i) for i in range(1, 1001)])  # 1..1000 ms
    assert stats["n"] == 1000
    assert stats["mean_ms"] == pytest.approx(500.5)
    assert stats["p50_ms"] == pytest.approx(500.5)
    assert stats["p95_ms"] == pytest.approx(950.05)
    assert stats["p99_ms"] == pytest.approx(990.01)
    assert stats["p999_ms"] == pytest.approx(999.001)
    assert stats["p9999_ms"] == pytest.approx(999.9001)
    assert stats["max_ms"] == 1000.0


def test_small_sample_tail_is_flagged_unreliable() -> None:
    stats = latency_stats([float(i) for i in range(1, 101)])  # n=100
    # Expected exceedances: p99 -> 1, p99.9 -> 0.1, p99.99 -> 0.01.
    assert stats["exceedances"]["p99"] == pytest.approx(1.0)
    assert stats["reliable"]["p99"] is False
    assert stats["reliable"]["p999"] is False
    assert stats["reliable"]["p9999"] is False


def test_reliability_thresholds_need_ten_expected_exceedances() -> None:
    # p99 reliable at n>=1000, p99.9 at n>=10000, p99.99 at n>=100000.
    assert latency_stats([1.0] * 1000)["reliable"]["p99"] is True
    assert latency_stats([1.0] * 999)["reliable"]["p99"] is False
    assert latency_stats([1.0] * 10_000)["reliable"]["p999"] is True
    assert latency_stats([1.0] * 100_000)["reliable"]["p9999"] is True
    assert latency_stats([1.0] * 10_000)["reliable"]["p9999"] is False


def test_empty_input_is_zeroed_not_crashing() -> None:
    stats = latency_stats([])
    assert stats["n"] == 0
    assert stats["p50_ms"] == 0.0
    assert stats["p9999_ms"] == 0.0
    assert stats["max_ms"] == 0.0
    assert stats["reliable"]["p99"] is False


def test_single_sample() -> None:
    stats = latency_stats([42.0])
    assert stats["n"] == 1
    assert stats["p50_ms"] == 42.0
    assert stats["p9999_ms"] == 42.0
    assert stats["max_ms"] == 42.0
