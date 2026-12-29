# Agent Guide

MemTuner is an adaptive benchmark runner for comparing AI-agent memory retrieval configurations. Read the [README](README.md) for the product overview and [docs/README.md](docs/README.md) for the documentation index. Project-specific invariants and code navigation notes are in [CLAUDE.md](CLAUDE.md).

## Common commands

Run these from the repository root with the project's active Python environment:

```powershell
python -m pytest -m unit -q
python -m ruff check benchmark/ scripts/
python -m mypy benchmark/
python scripts/study_runner.py --gold-dataset data/input/locomo10.json --mode quick
```

For a full study, use `memtuner doctor` to inspect local hardware and estimate a suitable run command, then consult the [runbook](docs/RUNBOOK.md). `make` wrappers are optional and require Make.

## Important boundaries

- The main study entry point is `memtuner study` (or `python scripts/study_runner.py`); `scripts/arena_runner.py` is a separate cross-system workflow.
- The judge is optional. Missing judge scores are not zero scores; answer generation and judging use separate endpoint settings.
- Compare results only when dataset, scored query scope, workload/horizon, K, holdout, and other protocol settings match. Read the [evaluation protocol](docs/EVALUATION_PROTOCOL.md).
- Dataset files and generated/model-derived dataset content must remain out of version control. See `NOTICE` for dataset licensing.
- Per-query durations use `time.perf_counter()`. BM25/recency cells may run concurrently; embedding/hybrid cells run sequentially.

Keep changes focused, preserve existing behavior, and run the smallest relevant tests plus the repository checks affected by the change.
