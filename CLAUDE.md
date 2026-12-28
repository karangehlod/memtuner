# MemTuner — notes for coding agents

Adaptive benchmarking and configuration tuning for AI-agent memory retrieval.
A run sweeps memory type × retrieval strategy × embedding model × BM25/semantic
weight × reranker × decay across five phases and reports the best operating
point with bootstrap CIs.

Start with [README.md](README.md) for the idea, [docs/README.md](docs/README.md)
for the documentation index.

## Commands

```bash
make test-unit                  # pytest -m unit
make test                       # full suite (slow: loads embedding models)
make lint                       # ruff check
make type-check                 # mypy --strict
make check-all                  # lint + type-check + test

python -m pytest tests/unit/test_study_protocol.py -q -p no:randomly   # one file
memtuner doctor                 # hardware probe + a tuned command for this machine
memtuner study --mode quick     # BM25/recency sanity check, ~30 s, no GPU
memtuner study --mode full      # all five phases
```

mypy runs in `--strict` mode over `benchmark/` and must stay clean. Project
ruff/ruff-format config in `pyproject.toml` takes precedence over any general
style guidance.

## Layout

| Path | Role |
|---|---|
| `benchmark/memory/` | Memory stores and their adapters (what gets benchmarked) |
| `benchmark/retrieval/strategies/` | Retrieval strategy adapters (BM25, dense, hybrid, rerank) |
| `benchmark/evaluation/` | Metric evaluators — one class per metric |
| `benchmark/orchestrator/` | `ScenarioRunner` / `BenchmarkRunner`: per-day injection, query loop |
| `benchmark/workload/` | Study matrix, scheduler, aggregator (the five-phase sweep) |
| `benchmark/application/composer.py` | Wires a run together — **start here to trace behavior** |
| `benchmark/judge/` | Answer generation + LLM-as-judge (optional, needs an endpoint) |
| `scripts/study_runner.py` | Five-phase study entry point |
| `scripts/arena_runner.py` | Cross-system arena entry point |

## Invariants that are easy to get wrong

**Two evaluator families exist.** `evaluation/ranking.py` defines
`RecallAtKEvaluator` and `PrecisionAtKEvaluator`, but `BenchmarkComposer`
wires `RecallEvaluator` (`recall.py`) and `StandardPrecisionEvaluator`
(`precision.py`) for the headline Recall@K / Precision@K. Only
`PrecisionAtKEvaluator(top_k=1)` is live, for Precision@1. Editing
`RecallAtKEvaluator` changes nothing in a report. See
[METRIC_DEFINITIONS.md §6](docs/METRIC_DEFINITIONS.md).

**Durations use `time.perf_counter()` — not `time.time()`, and not
`time.monotonic()`.** On Windows both resolve to one ~15.6 ms timer tick, which
silently quantizes every per-query latency to 0 or a tick multiple. `time.time()`
is correct only for wall-clock timestamps stored on a memory
(`{"timestamp": ...}`) and ages compared against them; `monotonic()` is fine for
second-scale phase timers. The latency the study *reports* comes from
`ReadResponse.latency_ms`, built in `memory/long_term/base_store.py` and
`memory/short_term/*` — not from `memory/adapters/`, which is a separate
leaderboard path. Check which layer you are in before trusting a timing fix.

**The judge needs two endpoints, not one.** Answer generation reads
`BENCHMARK_LLM_BASE_URL`; judging reads `BENCHMARK_JUDGE_BASE_URL`. Configuring
only one leaves the other on its `.env` value and every cell fails. CLI flags
must override `.env` — `_load_repo_env()` runs first, so `os.environ.setdefault`
in a flag handler makes that flag a silent no-op.

**Results are only comparable within one protocol.** Holdout fraction,
evaluation horizon/workload window, K, and leakage handling all change which
queries are scored. Numbers measured before 2026-12-16 predate the
normalization and leakage fixes. Any result table needs a date and protocol
stamp; never present a fresh number next to an old one as a trend.

**Datasets are never committed.** `data/input/`, `data/generated/`, and
`data/output/` are git-ignored and were purged from history for licensing
(LoCoMo CC BY-NC, MS MARCO research-only — see `NOTICE`). Never add dataset
content, or model text derived from it, to a tracked path. Regenerate with
`memtuner prepare-datasets --download --convert`.

**Console output is Unicode.** Reports print box-drawing and status glyphs.
Entry points call `benchmark.common.stdio.ensure_utf8_stdio()` because Windows
defaults a redirected stdout to cp1252 and would raise `UnicodeEncodeError`.
Add that call to any new entry point that prints a report.

**Study cells share a thread pool.** BM25/recency cells run concurrently in
`ThreadPoolExecutor`; embedding/hybrid cells run sequentially because they own
the GPU. Per-cell output files must be keyed by `cell_id`, not just `run_id`, or
concurrent cells overwrite each other.

**The judge is optional and must fail loudly, not silently.** With no LLM
endpoint configured, retrieval metrics still run and judge scores are skipped
with a warning. Never substitute a default or placeholder score.

## Conventions

- Tests are marked `unit` / `contract` / `integration`; put pure logic in `unit`.
- Prefer extending an existing evaluator/adapter over adding a parallel one —
  there are already two metric families, do not create a third.
- Validate at boundaries and raise specific errors; do not swallow failures.
  An empty gold set is a `ValueError`, not a 0.0 score.
