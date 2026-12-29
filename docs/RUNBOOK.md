# MemTuner Runbook

This runbook covers the current adaptive study workflow. For the project idea and a short first run, see the [README](../README.md). For metric definitions and comparability requirements, see the [evaluation protocol](EVALUATION_PROTOCOL.md).

## What a study does

MemTuner evaluates memory and retrieval configurations against a gold dataset. A study expands the selected mode into phases of configurations, runs each cell, and reports retrieval metrics, query latency, resource use, and optional judge scores. Results are evidence for comparing configurations on the selected dataset and protocol; they are not a universal production recommendation.

The judge is optional. Without both a judge model and endpoint configured, retrieval evaluation still runs and judge scores are skipped with a warning. Answer generation and judging use separate endpoint settings; see [Judge configuration](#optional-llm-judge).

## Prerequisites

- Python 3.11 or later, matching the project's supported Python range.
- Install the project dependencies in a virtual environment.
- A supported gold dataset. Dataset files are not committed; see [Dataset preparation](#dataset-preparation) and the licensing notice in the repository.
- For embedding phases, enough RAM/VRAM for the selected model. GPU availability does not make every phase parallel.

### Install

From the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

On macOS/Linux, activate with `source .venv/bin/activate`. If the project is already installed, skip installation and use that environment's Python executable.

## Dataset preparation

The default LoCoMo dataset can be downloaded and converted with:

```powershell
memtuner prepare-datasets --download --convert
```

This writes ignored local data under `data/input/`. Do not commit dataset files or generated/model-derived dataset content. Respect the licenses recorded in `NOTICE`.

If you already have a supported dataset, pass its path with `--gold-dataset`. Check the CLI help for accepted formats and options:

```powershell
python scripts/study_runner.py --help
```

## Preflight and tests

Use the machine diagnostic before a long run:

```powershell
memtuner doctor
```

The diagnostic reports available hardware and a suggested command; it is an estimate, not a runtime guarantee. Run the focused unit tests and static checks with:

```powershell
python -m pytest -m unit -q
python -m ruff check benchmark/ scripts/
python -m mypy benchmark/
```

`make` targets are convenience wrappers on systems with Make installed. The commands above work directly with the active Python environment.

## Run a study

Start with `quick` to validate the dataset and execution path. `default` selects the default phases; `full` runs all five phases. The exact cell count depends on the selected dataset, model availability, and CLI filters; do not assume a fixed count.

```powershell
python scripts/study_runner.py --gold-dataset data/input/locomo10.json --mode quick
python scripts/study_runner.py --gold-dataset data/input/locomo10.json --mode full
```

To set worker count and output location explicitly:

```powershell
python scripts/study_runner.py --gold-dataset data/input/locomo10.json --mode full --workers 19 --output-dir data/output
```

Use `python scripts/study_runner.py --help` for current options, including phase selection, model filters, workload, holdout, small-sample, and plotting controls. Use `--allow-small-sample` only for a smoke run; its scores are not suitable for reportable comparisons.

### Worker behavior

BM25/recency cells can run concurrently. Embedding and hybrid cells run sequentially because they own shared model/GPU resources. Increasing `--workers` therefore does not make those phases concurrent; select a worker count based on the machine's CPU capacity and other workloads.

## Optional LLM judge

The judge is not required for retrieval metrics. Configure the judge model and endpoint explicitly when answer-quality scoring is needed. `BENCHMARK_JUDGE_BASE_URL` is used for judging; `BENCHMARK_LLM_BASE_URL` is the answer-generation endpoint. The CLI exposes corresponding overrides; confirm the exact names and precedence with `--help`. Do not assume configuring one endpoint configures the other.

If an endpoint is absent or unavailable, judge scores are not produced. Do not substitute zero, a default, or a placeholder score for missing judge output.

## Results

Each run creates a run-specific directory under the output directory. The study writes a per-cell grid CSV, a summary JSON, and a human-readable report; optional plots and other artifacts depend on the selected options. Use the paths printed by the completed run as the source of truth.

Review the summary for failed cells before comparing metrics. Keep the dataset identity, run date, code revision, Python/dependency versions, hardware, study mode, seed, workload/evaluation horizon, holdout fractions, and model/backend settings with any reported results. Comparisons are valid only when protocol and scored query scope match; see the [evaluation protocol](EVALUATION_PROTOCOL.md).

## Troubleshooting

### A cell fails to load a model

Check network/model-cache access and available RAM/VRAM. Run `memtuner doctor` and try a supported smaller model using the study runner's model-filter options. A failed cell is an error to investigate, not a zero-valued successful result.

### The run is slower than expected

Compare phase/cell progress and resource measurements in the report. CPU worker count helps only parallel-safe CPU cells; embedding/hybrid cells are sequential. Cold model loads, corpus encoding, and GPU memory pressure can dominate. Do not infer speedup from a single run or compare runs with different models, cache state, dataset, or query scope.

### Windows console encoding errors

Use the supported CLI entry points, which configure UTF-8 output. If invoking lower-level reporting code directly, ensure the process uses UTF-8 standard streams.

### No cells are scored

Check that the selected evaluation horizon and validation window contain queries. Use a smoke run only with `--allow-small-sample`; do not use that option to conceal a dataset/protocol mismatch.
