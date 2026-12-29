# Architecture

MemTuner is a local experiment runner for comparing memory and retrieval configurations on a gold dataset. It is not a hosted service or a production memory database. The study runner exercises the benchmark's memory stores, retrieval strategies, and evaluators, then aggregates the resulting cells into reports.

For commands, installation, and result interpretation, see the [runbook](RUNBOOK.md). Metric semantics and comparison requirements are in the [evaluation protocol](EVALUATION_PROTOCOL.md) and [metric definitions](METRIC_DEFINITIONS.md).

## Study execution path

```mermaid
flowchart TD
    CLI["memtuner study / study_runner.py"] --> PRE["Dataset preflight and evaluation scope"]
    PRE --> PLAN["StudyExpander: phases and StudyCells"]
    PLAN --> SCHED["StudyScheduler"]
    SCHED --> CPU["BM25 / recency cells: thread pool"]
    SCHED --> EMB["Embedding / hybrid cells: sequential"]
    CPU --> COMPOSE["BenchmarkComposer"]
    EMB --> COMPOSE
    COMPOSE --> SCENARIO["ScenarioRunner: inject memories and process queries"]
    SCENARIO --> RETRIEVE["Memory stores and retrieval strategies"]
    RETRIEVE --> EVAL["Recall, precision, ranking, temporal and optional judge metrics"]
    EVAL --> AGG["StudyAggregator and StudyReporter"]
    AGG --> OUT["Grid CSV, summary JSON, text report, optional plots"]
```

### 1. Entry point and evaluation scope

The `memtuner study` CLI delegates to [`scripts/study_runner.py`](../scripts/study_runner.py); the script can also be run directly. It parses the selected mode/phases and dataset paths, validates the dataset, determines the evaluation horizon, and establishes the query/holdout scope before spending time on study cells.

### 2. Study plan and scheduling

[`benchmark/workload/study_matrix.py`](../benchmark/workload/study_matrix.py) defines study cells and expands the requested phase plan. [`benchmark/workload/study_scheduler.py`](../benchmark/workload/study_scheduler.py) runs each cell and emits progress/checkpoint output. BM25 and recency work can share a thread pool; embedding and hybrid work runs sequentially to avoid competing model/GPU ownership. Increasing worker count does not parallelize those sequential cells.

### 3. Cell composition and query execution

Each cell is converted to benchmark configuration and passed to [`benchmark/application/composer.py`](../benchmark/application/composer.py). The composer wires memory stores, retrieval strategy, evaluators, and optional answer/judge components. [`benchmark/orchestrator/scenario_runner.py`](../benchmark/orchestrator/scenario_runner.py) injects dataset memories by day, executes in-scope queries, gathers retrieval results, and collects per-query metrics and latency.

The main extension boundaries are:

| Concern | Location |
|---|---|
| Study phases, cells, and workload | `benchmark/workload/` |
| Composition and benchmark dependencies | `benchmark/application/composer.py` |
| Memory stores and adapters | `benchmark/memory/` |
| Retrieval strategies | `benchmark/retrieval/strategies/` |
| Metric evaluators | `benchmark/evaluation/` |
| Optional answer generation and judge | `benchmark/judge/` |
| Aggregation and reports | `benchmark/workload/study_aggregator.py` |

The canonical headline metrics are wired by the composer; consult [metric definitions](METRIC_DEFINITIONS.md) before changing an evaluator. Multiple evaluator classes have similar names, and not all are used in study reports.

### 4. Aggregation and artifacts

[`benchmark/workload/study_aggregator.py`](../benchmark/workload/study_aggregator.py) combines cell results and writes a grid CSV, summary JSON, and text report. Plots and additional outputs depend on the run options. Failed cells remain failures and must be reviewed rather than interpreted as zero-valued scores. The [evaluation protocol](EVALUATION_PROTOCOL.md) describes which provenance is required for defensible comparisons and which fields are not guaranteed as standalone artifacts.

## Performance behavior

- Models are cached to avoid repeated model loads; the model cache keeps at most two models resident.
- Encoded corpus indexes are cached under a 1 GiB byte budget and a 128-entry hard cap. Actual retained capacity depends on embedding dimensions and corpus size.
- BM25/recency cells may use CPU threads; embedding/hybrid cells run sequentially.
- Reported per-query retrieval latency comes from the memory read response. Duration measurement uses `time.perf_counter()`; do not replace it with wall-clock time or low-resolution Windows timers.
- A full-study duration depends on dataset, models, phase plan, hardware, cache state, and worker settings. Use `memtuner doctor` for a machine-specific estimate and the completed report for measured duration/resource evidence.

These mechanisms describe execution behavior, not a guaranteed speedup. Compare runs only when their workload, protocol, and cache conditions are sufficiently alike.

## Study versus arena

[`scripts/arena_runner.py`](../scripts/arena_runner.py) is a separate cross-system comparison workflow. It does not replace the adaptive multi-phase study and may require optional backend SDKs and judge endpoints. See the arena-specific documentation before running it.
