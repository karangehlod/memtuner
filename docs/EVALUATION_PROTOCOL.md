# Evaluation Protocol

## Purpose

This document defines the protocol requirements for running MemTuner in a reproducible, fair, and auditable way.

The protocol specifies what must be recorded, what must remain controlled, and which artifacts are required for benchmark claims.

## Protocol Goals

The protocol exists to guarantee:

- Reproducibility
- Fair comparison
- Artifact traceability
- Explicit configuration identity
- Clear separation between benchmark configuration and machine-specific runtime setup

## Canonical Execution Pipeline

A study run follows this pipeline:

1. Select dataset(s), mode/phases, and runtime options with `memtuner study` or `scripts/study_runner.py`.
2. Validate the dataset and establish evaluation horizon, query scope, and holdout boundaries.
3. Expand the study into configuration cells and schedule them.
4. Compose each cell's memory stores, retrieval strategy, and evaluators.
5. Execute the workload and collect retrieval metrics, latency, resource measurements, and optional judge results.
6. Aggregate the successful and failed cells and write the grid, summary, and report artifacts.

The [architecture guide](architecture.md) maps these stages to the current source tree.

## Required Provenance

A protocol-compliant benchmark run must capture at least the following:

- Dataset identifier
- Dataset fingerprint
- Dataset version or source reference when available
- Benchmark configuration
- Retrieval strategy and retrieval settings
- Model identifiers and revisions when applicable
- Memory-policy settings
- Seed or deterministic execution settings
- Repository revision or release version
- Python version
- Platform and hardware details
- Library and dependency versions relevant to the run
- Output path and artifact manifest

## Configuration Rules

### YAML Configuration

YAML defines the benchmark itself.

Examples of benchmark-defined settings:

- Enabled memory modules
- Retrieval strategy
- Per-strategy retrieval parameters
- Embedding model selection when configured there
- Decay and pruning policies
- Simulated days
- Seeds
- Observability behavior
- Answering or judging behavior

### Environment Configuration

Environment variables and `.env` define machine-specific runtime setup.

Examples of environment-defined settings:

- API keys
- Tokens
- Base URLs
- Endpoint URLs
- Provider credentials
- Default provider model names when intended as runtime defaults

The benchmark must not depend on hidden machine-local settings for any comparison-critical behavior that is absent from the stored run artifacts.

## Determinism Rules

A run should be deterministic when the benchmark mode and underlying components support deterministic replay.

At minimum:

- Seeds must be recorded when randomness is used.
- Dataset fingerprints must be deterministic.
- The effective benchmark configuration must be stored.
- Any non-deterministic dependency must be disclosed in the run metadata.

## Fair Comparison Rules

A fair comparison requires:

1. Shared datasets and evaluation tasks
2. Shared protocol version
3. Explicitly recorded configuration differences
4. Shared or justified runtime assumptions
5. No hidden post-processing differences between compared systems

If systems are compared under different budgets, different candidate counts, or different providers, those differences must be disclosed in the report and encoded in metadata.

## Required Artifact Set

For a reportable comparison, retain a standard evidence set with the run. The study runner currently writes a grid CSV, summary JSON, and text report; plots are optional. These are the current study outputs, not a guarantee that every provenance field below is captured automatically.

Recommended evidence to retain:

- Study grid CSV, summary JSON, and text report
- Dataset path/identity and fingerprint from summary metadata
- Effective mode/phases, seed(s), model/backend settings, workload/evaluation horizon, and holdout configuration
- Repository revision, Python/dependency versions, machine/hardware, and any machine-specific runtime settings
- Relevant optional plots or diagnostics

Keep any manually recorded provenance alongside the run. Do not include dataset content or secrets in a report.

## Current Implementation Surface

The adaptive study is the primary benchmark workflow. `memtuner study` delegates to `scripts/study_runner.py`; the script can also be invoked directly. The study writes files named `study_<timestamp>_<run-id>_grid.csv`, `study_<timestamp>_<run-id>_summary.json`, and `study_<timestamp>_<run-id>_report.txt`. Plots are optional. The summary contains `run_metadata` including dataset path/fingerprint and evaluation/leakage/holdout details, plus study-level protocol information.

`memtuner analyze` is a separate analysis command and is not the canonical entry point for the multi-phase tuning study. Do not describe its artifact set as the output of `memtuner study`.

## Current Gaps Between Protocol Intent And Implementation

The study output does not by itself guarantee a complete, standalone environment/provenance bundle. In particular, callers should retain or add the following when making a reportable claim:

- repository revision/release identifier
- Python and relevant dependency versions
- hardware and runtime/provider configuration
- a fully reconstructable effective configuration and explicit protocol version
- a durable artifact manifest/checksum list

The study does record a dataset fingerprint and evaluation metadata in its summary, but that does not replace the remaining provenance above. Documentation and reports must distinguish generated fields from information the operator must retain separately.

## Reportability Rules

A run may be used in benchmark reporting only if:

- The artifacts are complete enough to interpret the run
- The configuration is reconstructable
- The dataset identity is known
- The reported metrics match the stored outputs
- The run is not known to violate benchmark fairness assumptions

## Failure Handling Rules

A failed or partial run should still preserve enough information for diagnosis when possible.

At minimum, failure records should include:

- Benchmark phase or stage where execution stopped
- Relevant configuration identity
- Dataset identity
- Error summary
- Environment context
- Any partial outputs already produced

Partial or failed runs must not be silently upgraded into benchmark evidence.

## Protocol Versioning

The protocol should be versioned whenever a change affects:

- Required artifacts
- Required metadata
- Fair-comparison assumptions
- Metric semantics
- Benchmark execution stages

Reports and paper artifacts should identify the protocol version used.

## Benchmark Review Checklist

Before using a run in a report or paper, verify:

- Dataset fingerprint exists
- Effective config exists
- Relevant model and retrieval settings are recorded
- Seed or determinism mode is recorded
- Runtime environment is captured
- Metric outputs and report outputs match
- Any caveats are documented

## Relationship to the Roadmap

This document defines the evidence standard for current study runs and identifies where implementation support is incomplete. Update its implementation notes when study output shapes or evaluation semantics change.
