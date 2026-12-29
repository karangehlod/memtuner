# MemTuner Documentation

Start with the [project README](../README.md) for what MemTuner is and why it
exists. This index covers the reference material behind it.

## Start here

| Doc | Read it when |
|---|---|
| [RUNBOOK.md](RUNBOOK.md) | Current installation, preflight, study execution, and result-interpretation workflow. |
| [METRIC_DEFINITIONS.md](METRIC_DEFINITIONS.md) | **Single source of truth** for every reported metric — formula, denominator rule, edge cases, and the class that actually computes it. |
| [EVALUATION_PROTOCOL.md](EVALUATION_PROTOCOL.md) | What a run is allowed to claim: holdout, seeds, and comparability rules. |
| [architecture.md](architecture.md) | Current study pipeline, component boundaries, and scheduling behavior. |

## Running and interpreting studies

| Doc | Covers |
|---|---|
| [EXPERIMENT_GUIDELINES.md](EXPERIMENT_GUIDELINES.md) | Designing a defensible experiment before you burn GPU hours. |
| [PLOTS_GUIDE.md](PLOTS_GUIDE.md) | Every generated figure and how to read it. |
| [ARTIFACT_SCHEMA.md](ARTIFACT_SCHEMA.md) | Output schema for the separate `memtuner analyze` command; adaptive study outputs are covered by the runbook and evaluation protocol. |
| [DECAY_CONFIGURATION_GUIDE.md](DECAY_CONFIGURATION_GUIDE.md) | Choosing a decay policy and λ. |
| [DECAY_CLIFF_VISUALIZATION.md](DECAY_CLIFF_VISUALIZATION.md) | Reading the decay-cliff plot specifically. |
| [USER_ISOLATION.md](USER_ISOLATION.md) | Per-user corpora and why cross-user leakage invalidates a run. |

## Data

| Doc | Covers |
|---|---|
| [CUSTOM_DATA.md](CUSTOM_DATA.md) | Bringing your own corpus and gold queries. |
| [DATASET_PROFILER_SPEC.md](DATASET_PROFILER_SPEC.md) | How a dataset profile is derived and what each field means. |

## Configuration and hardware

| Doc | Covers |
|---|---|
| [CONFIG_DESIGN.md](CONFIG_DESIGN.md) | Why configuration is layered the way it is, and where a setting belongs. |
| [NVIDIA_RUN_CHECKLIST.md](NVIDIA_RUN_CHECKLIST.md) | Pre-flight for a CUDA run, including reranker/VRAM constraints. |

## Cross-system arena

| Doc | Covers |
|---|---|
| [ARENA_METHODOLOGY.md](ARENA_METHODOLOGY.md) | The protocol for comparing MemTuner against external memory systems, plus the opt-in per-query audit trace. |
| [ARENA_PLAN.md](ARENA_PLAN.md) | Roadmap and the acceptance gates a result must clear before publication. |

## Extending MemTuner

| Doc | Covers |
|---|---|
| [api_reference.md](api_reference.md) | Models and interfaces to implement against (`MemoryWriter`, `MemoryReader`, `LifecyclePolicy`, …). |
| [../CONTRIBUTING.md](../CONTRIBUTING.md) | Workflow, checks, and review expectations. |

## Superseded

| Doc | Status |
|---|---|
| [metrics.md](metrics.md) | Consolidated into [METRIC_DEFINITIONS.md](METRIC_DEFINITIONS.md). Kept as a link target only. |

---

**Reading published numbers?** Measurements taken before 2026-12-16 predate the
normalization and leakage fixes and are not comparable with current runs. Check
for a protocol and date stamp next to any result table before citing it.
