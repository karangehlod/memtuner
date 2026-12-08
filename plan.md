# MemTuner implementation audit and remediation plan

This file separates defects reproduced and fixed in the current work from audit questions that
still need source-level verification or a product/methodology decision. Backlog items are not
claims that the behavior is defective.

## Verified and fixed

| Area | Finding and change | Evidence |
|---|---|---|
| Sweep configuration | Removed the unsupported `benchmark.recall_k` field; routed `--k-values` through composition and `--alphas` to `ranking_alpha`; bounded K to 1–100 and lambda/alpha to 0–1. | Real CLI regression test verifies the saved sweep result and effective K/alpha. |
| K override composition | Added a validated optional `recall_k` override, applied consistently to the copied dataset criteria, scenario, evaluators, and run plan. | The real CLI test asserts scenario, `RecallEvaluator`, and `RunPlan` K values. |
| Query correctness without judge | `_retrieved_set` was only initialized when an LLM answer evaluator was enabled, but query correctness always used it. Moved initialization to the shared path. | Real sweep first reproduced `NameError` with answering disabled; the same run now completes. |
| BM25 index cache | Cache identity now includes ordered memory IDs, content, and user ownership, which determine its index and lookup maps. | Regression tests cover content/user changes and ordering. |
| Leakage n-gram cache | Cache identity now includes ID/content pairs, so changed corpus text invalidates the cached index while item ordering remains irrelevant. | Regression test changes corpus content under stable IDs and checks rebuilt results. |
| Quantized retrieval | Clamp quantized values to int8 range and widen arithmetic before distance subtraction/squaring to avoid wraparound. | Regression tests cover saturation and large-distance calculations. |
| NDCG details | Detail count now uses the same deduplicated retrieved-item semantics as the metric. | Regression test covers duplicate retrieved IDs. |
| Temporal applicability | Persist `temporal_query_count` and retain the temporal composite weight when temporal queries were evaluated, even if their accuracy is zero; old rows without the count retain legacy inference. | Regression tests cover zero accuracy, non-applicability, legacy rows, CSV round-trip, and report/plot score parity. |
| Multi-seed final test | Select the validation configuration by mean composite across seeds, then run every configured final-test seed and aggregate successes while recording failed/missing seeds. | Focused tests cover mean-based selection, one cell per seed, complete and partial aggregation, plus the runner orchestration wiring and report status. |
| Phase 5 rankings | Preserve Phase 5 rows in general rankings as approved; specialized reranker comparisons remain available. | Decision recorded; no behavior change. |
| Ruff configuration | Corrected the ignored import-rule selector from `TC001` to `TCH001`, matching Ruff's rule family. | Ruff passes on all changed Python files. |

Related implementation and tests: [composer](benchmark/application/composer.py),
[sweep command](benchmark/cli/commands/sweep_command.py),
[scenario runner](benchmark/orchestrator/scenario_runner.py), and the focused tests under
`tests/unit/` for sweep, BM25 retrieval, leakage, quantization, and ranking.

## Deferred work

### P1 — Verify benchmark methodology and metric claims

**Status: Partially verified; replay, temporal applicability, multi-seed selection, final-test aggregation, Phase 5 ranking, and adaptive-routing documentation decisions are implemented. Timestamp metadata persistence remains deferred to the artifact-schema audit.**

- Trace holdout defaults, final holdout behavior, query windows, and every scoring path from the
  CLI through scenario execution; compare observable behavior with [README.md](README.md) and
  [EVALUATION_PROTOCOL.md](docs/EVALUATION_PROTOCOL.md).
- Verify the audit's open questions about adaptive-routing labels, proxy metrics, synthetic dates,
  strategy parameter coverage, and claims of dataset comparability. Treat each as unconfirmed
  until a code path or test demonstrates it.
- For any confirmed mismatch, add a failing regression test first; document whether the fix is a
  correction or an intentional metric/protocol change. Ask for approval where a change affects
  benchmark meaning, holdout policy, or reported comparisons.

**Verified findings and remaining decisions**

- Final-test replay previously lost decay parameters and backend identity. The selected cell's
  full configuration is now copied; the helper and CSV round-trip have focused regression tests.
- The `adaptive` retrieval strategy is a deterministic keyword heuristic. Its feedback API is not
  connected to retrieval or the benchmark runner, so previous source comments overstated learning
  and oracle behavior. The module and README now describe the implemented behavior.
- Temporal applicability is persisted as `temporal_query_count`. A positive count keeps the
  temporal weight active even when accuracy is exactly zero; zero means not applicable. Legacy
  rows without the field preserve the previous `temporal_accuracy > 0` inference. Report and plot
  composite calculations use the same rule.
- Validation configurations are selected by mean composite across seeds. Final testing runs one
  cell per configured seed and aggregates successful results, explicitly recording failed or
  missing seeds and partial completion.
- Phase 5 rows remain included in general rankings, as approved; phase-specific reranker
  comparisons continue to distinguish the controlled comparison.
- The study scheduler captures timestamp-normalization metadata in memory, but the study reporter
  does not currently include it in its persisted run metadata. The direct grid-search writer does.
  Carrying it into study artifacts remains deferred until the artifact-schema audit defines the
  backward-compatible output contract and consumers.
- Timestamp normalization shifts only event days when events are stale, keeps query days and
  event-to-event spacing unchanged, and records the shift metadata in grid-search output. Metric
  definitions are otherwise aligned: temporal accuracy measures time-window fit of retrieved
  items, while module accuracy uses gold source constraints and is not part of the composite.
- Current decay phases vary policy/lambda and archival floor; `ranking_alpha` is fixed at `0.5`
  for nonzero decay and the archival threshold/tiered working days remain fixed. This is parameter
  coverage, not a complete sweep of every `DecaySpec` field.

**Acceptance:** documented defaults match the CLI/schema; tests exercise successful and
invalid/empty-window paths; temporal applicability and composite values agree across persisted
results, reports, and plots; selection uses mean validation score and final-test output covers all
configured seeds with failures visible. Timestamp metadata persistence remains outside this item.

**Continuation checks:** `python -m pytest -q tests/unit/test_arena_backend.py tests/unit/test_matrix_expander.py` — 48 passed; Ruff on the changed Python files — passed; `git diff HEAD --check` — passed. The adaptive documentation-only correction does not require a behavioral test.

### P1 — Audit judge behavior and failure reporting

**Status: Needs verification; the previous audit's judge-fallback concern is not confirmed.**

- Trace judge enabled, disabled, missing-answer, provider-error, and malformed-response paths.
- Establish whether failures are distinguishable from valid scores in returned metrics and saved
  artifacts; do not turn provider errors into success-shaped results.
- Confirm expected retry/fallback behavior with the owner before changing compatibility behavior.

**Acceptance:** deterministic tests cover enabled/disabled and relevant error cases; output records
judge enablement and failure state clearly enough not to misreport an unevaluated answer as scored.

### P1 — Align run artifacts with protocol requirements

**Status: Partially specified in existing docs; command-by-command implementation comparison remains.**

- Compare `study`, `sweep`, `run`, and `analyze` outputs against [ARTIFACT_SCHEMA.md](docs/ARTIFACT_SCHEMA.md)
  and [EVALUATION_PROTOCOL.md](docs/EVALUATION_PROTOCOL.md).
- Verify which outputs include effective config, dataset fingerprint, command/seed, environment,
  protocol/metric version, partial-run state, and sweep parameters (including K, lambda, and alpha).
- Extend artifacts only after defining a backwards-compatible schema and consumers.

**Acceptance:** each command's actual output is documented; required provenance is present and
round-trips through schema validation; failures cannot be mistaken for completed benchmark evidence.

### P2 — Verify public claims and CLI guidance

**Status: README now documents the direct Cartesian `sweep`; broader performance/statistical claims
remain unverified.**

- Reconcile claims about adaptive studies, confidence intervals, dataset support, offline operation,
  hardware, and result comparability with the implementation and current test evidence.
- Qualify or remove claims that do not have reproducible supporting evidence. Keep `study` (adaptive
  phases) distinct from `sweep` (explicit Cartesian parameter grid).

**Acceptance:** every command example matches `--help` and runs against an available fixture; every
quantitative or methodological claim names its scope/conditions and has reproducible evidence.

### P2 — Review CI and cross-version verification

**Status: Workflow coverage audited; local validation completed on Python 3.12 only.**

- Compare configured CI checks with supported Python versions and the project gates in
  `pyproject.toml` (Ruff, strict mypy, tests, and 90% coverage threshold).
- Identify existing gaps without weakening required checks or adding unrelated infrastructure.

**Verified findings**

- CI runs Python 3.11, 3.12, and 3.13, but currently executes only the visualization dependency
  smoke test, Ruff, and unit/contract pytest selection. It does not run mypy or enforce the
  configured 90% coverage threshold.
- The local WSL venv used Python 3.12.16, so the Python 3.11 and 3.13 matrix jobs were not
  reproduced locally.
- Pytest's `Unknown config option: asyncio_default_fixture_loop_scope` warning is fixed by removing
  the unsupported no-op option; the dev dependency set does not include `pytest-asyncio`, and no
  async pytest test functions or fixtures currently require it.
- Strict mypy is not currently a passing gate: the full configured command reports 792 errors in
  115 files (240 source files checked). The diagnostics include broad existing annotation and
  missing-stub issues; this run is not a baseline comparison and does not establish that all are
  pre-existing.
- The configured 90% coverage threshold is not met by CI's selected unit/contract tests: coverage
  is 44.90% across `benchmark`, although the tests themselves pass. The full-suite coverage run
  was interrupted at 19% progress after roughly ten minutes; it has no final coverage result and
  cannot establish whether the full suite reaches the threshold.
- The invalid pytest option was removed instead of adding `pytest-asyncio`: no async pytest test
  functions or fixtures are present; the async methods found are contract-test implementations.
  The selected plot reliability tests pass without the warning. This removes a no-op config option
  without adding a dependency.

**Acceptance:** CI workflow coverage and local commands are recorded; required jobs pass on supported
environments, or each pre-existing failure is isolated and reported.

## Validation record for the current fixes

| Check | Status |
|---|---|
| `python -m pytest -q tests/unit/test_sweep_command.py tests/unit/test_quantized_adapter.py tests/unit/test_leakage_checker.py tests/unit/test_retrieval_strategies.py tests/unit/test_ranking_evaluators.py tests/unit/test_scenario.py` | Verified: 106 passed. Covers the real sweep/composer/runner path, parameter bounds, cache invalidation, quantized distances, and ranking details. Two existing environment/config warnings remain (Pydantic `model_name` namespace and unknown pytest asyncio option). |
| `python -m pytest -q tests/unit/test_study_protocol.py tests/unit/test_study_visualizer.py` | Verified: 10 passed. Covers temporal applicability/scoring, CSV round-trip, validation selection, all-seed final-test cell scheduling, partial aggregation through the study-runner orchestration helper, and report visualization. The same two existing environment/config warnings remain. |
| `python -m ruff check` on all changed Python files | Verified: all checks passed after correcting the Ruff selector and test import order. |
| `git diff --check` | Verified: passed after final code/test edits. |
| Targeted `python -m mypy ...` using the configured Python 3.11 target | Failed before checking project files: installed NumPy stubs use Python 3.12 `type` syntax. |
| Targeted `python -m mypy --python-version 3.12 ...` diagnostic | Failed with 119 errors across 35 files, including missing optional dependency stubs and strict typing diagnostics. Errors in touched modules are outside the changed behavior; they were not baseline-compared, so attribution remains unresolved. This override does not verify the configured Python 3.11 target. |
| `python -m mypy --follow-imports=skip scripts/study_runner.py` | Failed with 51 diagnostics in the runner (including existing untyped functions and unavailable optional-module stubs); no diagnostics point to the new final-test helper. This isolation run is not a clean full project type check, and baseline attribution remains unverified. |
| Full test suite | Not run; validation stayed scoped to the affected regression suites. |

### WSL environment validation continuation

The isolated environment was `/home/karangehlod/.venvs/memtuner`, using Ubuntu 26.04.1,
Python 3.12.16, PyTorch 2.15.0+cu132, CUDA, and an RTX PRO 3000 Blackwell GPU (12,227 MiB).
Other Python processes occupied about 8.9 GiB of VRAM during validation, so GPU validation was
limited to a small tensor operation rather than a memory/performance benchmark.

| Check or finding | Status |
|---|---|
| Regression reproduction: `python -m pytest tests/unit/test_plot_reliability.py::test_formula_doc_renders_dataset_results_without_shadowing_helper -q` before the fix | Verified red: `NameError` from `_temporal_count` being shadowed in `write_formula_doc`. |
| Same focused regression test after renaming the loop variable to `_temporal_query_count` | Verified green: 1 passed. |
| `python -m ruff check benchmark/ scripts/` | Verified: passed. |
| Visualization dependency smoke test from CI | Verified: passed. |
| `python -m pytest tests/ -m "unit or contract" -q --tb=short` | Verified: 1,159 passed, 1 skipped, 320 deselected. Pytest emitted the unknown `asyncio_default_fixture_loop_scope` option warning. |
| Small CUDA tensor smoke test | Verified: passed on the RTX PRO 3000; does not validate benchmark-scale GPU behavior. |
| `git diff --check HEAD` | Verified: passed. |
| `python -m mypy benchmark scripts` | Failed: 792 errors in 115 files (240 source files checked). |
| Python 3.11 and 3.13 local checks; full test suite; coverage-threshold run | Not run: local venv is Python 3.12, and validation remained within the requested CI selection. |

The focused reporting fix and regression test are in `scripts/generate_reports.py` and
`tests/unit/test_plot_reliability.py`. The pytest warning is resolved. The mypy baseline and
coverage target remain open; do not treat either as resolved based on the passing selected CI tests.

### Follow-up: mypy, coverage, and model-service validation

On 2026-11-30, the WSL venv reproduced the strict mypy baseline: 792 errors in 115 files (240
source files checked). No mypy CI job was added because the configured check currently fails.
Pylance type-analysis tools needed for a broad, evidence-backed annotation pass were unavailable
in this session; resolve the diagnostics incrementally once those checks are available rather than
adding guessed annotations or weakening strictness.

The CI-selected suite was also run with coverage: 1,159 passed, 1 skipped, 320 deselected, but
coverage was only 44.90% and pytest-cov failed the existing 90% threshold. The full-suite run was
stopped after about ten minutes at 19% progress with no final result. Do not add a failing coverage
gate to CI or lower the threshold to manufacture a pass; identify a safe full-suite command and
measure its final coverage before deciding how to meet the configured target.

Pytest's unsupported `asyncio_default_fixture_loop_scope` setting was removed from `pyproject.toml`.
`python -m pytest tests/unit/test_plot_reliability.py -q --tb=short` then passed (3 passed) without
the unknown-option warning. The project has no async pytest test functions/fixtures requiring that
plugin, so no new dependency was added.

GPU/model-service check: the `local-model-stack-startup.service` unit is a completed oneshot;
the actual model APIs are separate, active WSL services. Their verified OpenAI-compatible
`/v1/models` endpoints and IDs are:

| Service | Base URL | Model ID |
| --- | --- | --- |
| Qwen generation | `http://127.0.0.1:18180/v1` | `qwen2.5-3b-instruct-awq` |
| BGE-M3 embeddings | `http://127.0.0.1:18181/v1` | `bge-m3` |
| BGE reranker | `http://127.0.0.1:18182/v1` | `bge-reranker-v2-m3` |

Unauthenticated model-list requests returned HTTP 401; authenticated read-only requests returned
HTTP 200 using the existing local service credential. Its value was not displayed or persisted.
The Windows listeners on 664 and 16993 are Intel AMT, not model APIs. At the check, the RTX PRO
3000 reported 8,896 MiB allocated of 12,227 MiB and 0% utilization. The credential was authorized
for model-list requests only; obtain separate explicit approval before using it for benchmark
generation, embeddings, or other inference. Existing MemTuner paths support OpenAI-compatible
endpoints (including `BENCHMARK_OPENAI_BASE_URL`, judge endpoint configuration, and the
`--ollama-url` option).

Run commands from the repository root. Current gates are defined in `pyproject.toml`. Categorize
and fix the strict mypy diagnostics without weakening the configured rules, and establish a
completed coverage run before treating either gate as passing; do not infer that the full suite
passed from the focused checks.
