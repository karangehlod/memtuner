"""OS-level system metrics helpers used by memory adapters.

These functions sample OS-level resource counters at the moment they are
called; they are not background monitors.  Adapters invoke them inside
``get_metrics()`` to snapshot the process state after a benchmark phase.

Functions
---------
percentile(values, p)    — p-th percentile via linear interpolation
latency_stats(values)    — tail percentiles with sample-size reliability flags
peak_rss_mb()            — lifetime peak RSS of the process in MiB
cpu_percent_snapshot()   — instantaneous CPU% for this PID
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from importlib import import_module
from typing import Protocol, TypedDict, cast


class _ResourceUsage(Protocol):
    ru_maxrss: int


class _ResourceModule(Protocol):
    RUSAGE_SELF: int

    def getrusage(self, who: int) -> _ResourceUsage: ...


class _PsutilProcess(Protocol):
    def cpu_percent(self, interval: float | None = ...) -> float: ...


class _PsutilModule(Protocol):
    Process: Callable[[int], _PsutilProcess]


def percentile(values: Sequence[float], p: float) -> float:
    """Return the p-th percentile (0–100) of *values*. Returns 0.0 if empty.

    Algorithm: linear interpolation at fractional index
    ---------------------------------------------------
    idx    = (p / 100) × (n − 1)       # fractional position in sorted list
    lo     = floor(idx)
    hi     = min(lo + 1, n − 1)
    frac   = idx − lo
    result = values[lo] × (1 − frac) + values[hi] × frac

    This is identical to numpy.percentile with method='linear' (the default).

    Example
    -------
    values = [1, 2, 3, 4, 5],  p = 95
    idx  = 0.95 × 4 = 3.8
    lo = 3,  hi = 4,  frac = 0.8
    result = 4 × 0.2 + 5 × 0.8 = 4.8
    """
    if not values:
        return 0.0
    sorted_v = sorted(values)
    idx = (p / 100.0) * (len(sorted_v) - 1)
    lo, hi = int(idx), min(int(idx) + 1, len(sorted_v) - 1)
    frac = idx - lo
    return sorted_v[lo] * (1 - frac) + sorted_v[hi] * frac


# Tail percentiles reported by latency_stats, as (key, percentile).
_TAIL_PERCENTILES: tuple[tuple[str, float], ...] = (
    ("p99", 99.0),
    ("p999", 99.9),
    ("p9999", 99.99),
)

# A tail percentile is only quotable when the sample is expected to contain
# enough observations beyond it.  Below this many expected exceedances the
# estimate is dominated by the largest few samples (near-max), so callers
# must flag it instead of quoting it as a percentile.
_MIN_EXPECTED_EXCEEDANCES = 10.0


class LatencyStats(TypedDict):
    """Tail-latency summary returned by :func:`latency_stats`."""

    n: int
    mean_ms: float
    p50_ms: float
    p95_ms: float
    p99_ms: float
    p999_ms: float
    p9999_ms: float
    max_ms: float
    exceedances: dict[str, float]
    reliable: dict[str, bool]


def latency_stats(values_ms: Sequence[float]) -> LatencyStats:
    """Summarise latencies (ms) with tail percentiles and reliability flags.

    Returns n, mean, p50/p95/p99/p99.9/p99.99/max (linear interpolation,
    same method as :func:`percentile`), plus per-tail-percentile expected
    exceedances ``n * (1 - p/100)`` and a ``reliable`` flag that is true
    only when expected exceedances reach
    ``_MIN_EXPECTED_EXCEEDANCES`` (p99 needs n>=1,000, p99.9 n>=10,000,
    p99.99 n>=100,000).  Unreliable tail values are still returned so
    callers can show them labelled as near-max estimates.
    """
    n = len(values_ms)
    stats: LatencyStats = {
        "n": n,
        "mean_ms": sum(values_ms) / n if n else 0.0,
        "p50_ms": percentile(values_ms, 50.0),
        "p95_ms": percentile(values_ms, 95.0),
        "p99_ms": percentile(values_ms, 99.0),
        "p999_ms": percentile(values_ms, 99.9),
        "p9999_ms": percentile(values_ms, 99.99),
        "max_ms": max(values_ms) if n else 0.0,
        "exceedances": {},
        "reliable": {},
    }
    for key, p in _TAIL_PERCENTILES:
        expected = n * (1.0 - p / 100.0)
        stats["exceedances"][key] = expected
        # Epsilon guards float error at exact thresholds (10000 * 0.001
        # evaluates to 9.999...), which would flip a boundary sample.
        stats["reliable"][key] = expected >= _MIN_EXPECTED_EXCEEDANCES - 1e-9
    return stats


def peak_rss_mb() -> float:
    """Return the lifetime peak RSS of this process in MiB (0.0 if unavailable).

    Source: ``resource.getrusage(resource.RUSAGE_SELF).ru_maxrss``

    Platform units
    --------------
    macOS (Darwin): ru_maxrss is in **bytes**      → divide by 1 024 × 1 024
    Linux          : ru_maxrss is in **kilobytes** → divide by 1 024

    Why getrusage instead of psutil.rss
    ------------------------------------
    psutil.Process.memory_info().rss is a live snapshot — it reflects the
    current resident-set size and drops back down after memory is freed.
    resource.getrusage tracks the **high-water mark** across the entire
    process lifetime, so it correctly captures peak memory even if the
    allocation occurred earlier in the benchmark run.
    """
    try:
        import platform

        resource = cast("_ResourceModule", import_module("resource"))
        ru = resource.getrusage(resource.RUSAGE_SELF)
        if platform.system() == "Darwin":
            return ru.ru_maxrss / (1024 * 1024)   # bytes → MiB
        else:
            return ru.ru_maxrss / 1024              # kilobytes → MiB
    except Exception:
        return 0.0


def cpu_percent_snapshot() -> float:
    """Return instantaneous CPU% for this PID (0.0 if unavailable).

    Implementation: ``psutil.Process(os.getpid()).cpu_percent(interval=None)``

    Caveats
    -------
    The first call to ``cpu_percent(interval=None)`` always returns **0.0**
    because psutil needs a reference measurement to compute the delta.
    Subsequent calls return the CPU% accumulated since the previous call.
    """
    try:
        import os

        psutil = cast("_PsutilModule", import_module("psutil"))
        return psutil.Process(os.getpid()).cpu_percent(interval=None)
    except Exception:
        return 0.0
