# Changelog

All notable changes to MemTuner are documented here.
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
Versioning follows [Semantic Versioning](https://semver.org/).

---

## [Unreleased] — will become 0.1.0 after cloud validation run

### Added
- **Tail-latency percentiles with reliability flags.** `latency_stats()` in
  `benchmark/memory/adapters/_sys_metrics.py` reports p50/p95/p99/p99.9/
  p99.99/max plus expected exceedances and a `reliable` flag per tail
  percentile (quotable only at >=10 expected exceedances: p99 needs
  n>=1,000, p99.9 n>=10,000, p99.99 n>=100,000; below that the value is a
  near-max estimate and is flagged, not quoted). Scaling analysis
  (`ScalingPoint`) now carries p99.9/p99.99, sample count, and the flags,
  backward-compatible with existing constructors.

### Fixed (2026-12-29)
- **Per-query latency was quantized to ~15.6 ms on Windows.** Both `time.time()`
  *and* `time.monotonic()` resolve to a single system timer tick on Windows
  (measured: 0.015625 s for each; `perf_counter` is 1e-07 s). Every in-memory
  read therefore recorded as 0.0 ms and the reported P50/P90/P99 collapsed onto
  multiples of the tick — a verified run reported `p50:16.0ms p90:31.0ms
  p99:32.0ms` for its winning cell and `p50=0.0ms` for every semantic cell.
  Fixed in the reported-latency path (`memory/long_term/base_store.py`,
  `memory/short_term/*`, `memory/external/*_store.py`), in the
  leaderboard/adapter path (103 sites across `memory/adapters/` and
  `retrieval/strategies/`), and in the analyze/sweep/scaling report paths.
  `time.time()` remains only for wall-clock timestamps stored on a memory;
  second-scale phase timers still use `monotonic()`, where tick resolution is
  irrelevant. Re-verified on LoCoMo: latencies now read 0.1–19.2 ms with real
  variance instead of 0.0/16.0/32.0.
  **Latency figures measured on Windows before this fix are not comparable with
  figures measured after it.** Recall/precision/MRR/NDCG are unaffected.
- **An explicit `--judge-url` was silently ignored when `.env` set the same
  variable.** `_configure_judge_environment()` used `os.environ.setdefault()`,
  but `_load_repo_env()` runs first, so the flag became a no-op: the run printed
  "LLM judge: model @ \<flag url\>" while actually calling the `.env` endpoint.
  CLI flags now win over `.env` for the judge endpoint, matching normal
  configuration precedence. A deliberately separate generator endpoint is still
  preserved.
- **`--ollama-url` could strand the answer generator.** Judging drives two roles;
  the flag forces the judge endpoint but intentionally leaves an
  already-configured generator alone, so a stale `BENCHMARK_LLM_BASE_URL`
  survived and every cell failed with `Cannot connect to LLM at <url>` naming an
  endpoint the operator never passed (verified: 0/6 cells). The runner now warns
  up front, naming both endpoints and how to reconcile them.
- **`memtuner doctor` crashed whenever stdout was redirected on Windows.** The
  report's box-drawing characters cannot be encoded in cp1252, so the documented
  first step of the workflow failed with `UnicodeEncodeError` into any log file
  or CI step (it worked only in an interactive console). Entry points now call
  `benchmark.common.stdio.ensure_utf8_stdio()`; `arena_runner.py` gained the
  same guard, and `study_runner.py`'s ad-hoc version was replaced by it.
- **Doctor's run-time estimates were understated by more than 10×.** Phases 3–5
  were modelled as flat constants despite being cell-count-driven sweeps, and
  the model count was read from `study_matrix.EMBEDDING_MODELS_LOCAL`, a
  deliberately empty backward-compat stub that always collapsed it to one model.
  `--mode full` advertised "~5 min" against a measured 80 min. Estimates are now
  cell-count aware and read the real model list from `configs/study_defaults.yaml`
  (new `estimate_run_times()` / `configured_embedding_models()`), and are
  calibrated against a 90-cell LoCoMo run: predicted 80.4 min vs 80.2 measured.
- **Partial holdout metadata was reported as complete.** When only some cells
  recorded a `test_holdout_fraction`, the report header, plot captions, and
  `study_summary()` showed the recorded value alone — exactly the inference the
  runbook warns against for merged legacy grids. They now disclose
  `<fraction> (+ unrecorded for some cells)` and a
  `results_missing_test_holdout_fraction` count.
- **Query-audit traces lost records across study cells.** `_write_query_audit()`
  keyed its filename on `run_id` only and opened it with mode `"w"`, so each
  cell truncated the previous one; because BM25 cells share a
  `ThreadPoolExecutor`, concurrent cells could also interleave partial lines.
  Artifacts are now per `(run, cell)` and created owner-only (`0600`).

### Added (2026-12-29)
- `benchmark/py.typed` (PEP 561), declared as package data and verified present
  in a built wheel. `benchmark/` is maintained under `mypy --strict`, but
  without the marker every downstream type checker ignored those annotations.
- Index-cache effectiveness counters (`index_cache_stats()`), reported per phase
  alongside bytes used. Entry count alone could not distinguish a full, working
  cache from a thrashing one; measurement showed Phase 2 at a 0% hit rate
  (0 hits / 24 misses / 8 evictions) and Phase 3 at 41% (18/26/10), both pinned
  at the 16-entry ceiling.
- The index cache is now bounded by a **memory budget** rather than a flat entry
  count. One cached matrix on the 5,879-memory LoCoMo corpus is 8.6 MB at
  384-dim but 57.4 MB at 2560-dim, so the old ceiling of 16 spanned 138 MB to
  919 MB — the code comment claimed 272 MB. The budget is pinned to that
  previous worst case (1 GiB), which keeps large-model runs at the footprint
  they already had (17 entries at 2560-dim) while letting bge-base hold 59
  instead of 16.
- `CLAUDE.md` — repository guide for coding agents, including the invariants
  that are easiest to get wrong (two evaluator families, the duration-clock
  rule, protocol comparability, dataset licensing).
- `docs/README.md` — documentation index; five previously unreachable docs are
  now linked.
- CI runs a `windows-latest` leg, enforces `mypy --strict` (already clean, and
  promised by CONTRIBUTING but previously unenforced), and smoke-tests the real
  CLI entry points with stdout redirected — the combination that would have
  caught the crash above.
- `tests/integration/test_judge_pipeline_live.py` — the retrieve → generate →
  judge path against a real loopback HTTP server (stdlib, no model weights, no
  GPU). It previously had no automated coverage at all: existing tests mock
  `httpx` or inject a fake client, and a study run silently skips judging when
  no endpoint is configured. Covers URL joining, the two-call generator/judge
  shape, 1–5 → 0–1 score normalization, `token_f1` staying offline, and an
  unreachable endpoint reporting unavailable rather than fabricating a score.

### Documentation (2026-12-29)
- The README's historical Phase 1–5 tables are now stamped as predating the
  current protocol, with the measured divergence stated (BM25 episodic
  Recall@10 0.270 today vs 53.1% published).
- `METRIC_DEFINITIONS.md` documents `contamination_rate` and `temporal_accuracy`
  (previously absent from the single source of truth), corrects the Recall@K and
  Precision@K implementation pointers — they named `ranking.py` classes that the
  composer does not wire — and absorbs the K-propagation section.
- `docs/metrics.md` is superseded by `METRIC_DEFINITIONS.md` and reduced to a
  pointer.

### Changed
- **License: MIT → Apache 2.0** with a NOTICE file carrying dataset
  attributions. Datasets are never redistributed; each remains under its
  original license (non-commercial datasets flagged explicitly).
- **CLI surface simplified** — `memtuner --help` now shows the 8 core
  commands (doctor, study, prepare-datasets, reports, plots, explore,
  compare, validate); legacy/advanced commands remain functional but hidden.
- **Datasets auto-prepare on demand** — `memtuner study` downloads and
  converts any missing requested dataset before running; `memtuner doctor`
  reports per-dataset availability. With `HF_TOKEN` in `.env`, HuggingFace
  sources download authenticated; without it they are attempted anonymously
  and failures are logged with a fix hint.
- `memtuner validate` help now states exactly what it validates (scenario
  configs in `configs/profiles/`, schema `benchmark/config/schema.py`) and
  that `configs/benchmark_config.yaml` is runtime tuning edited directly.

### Removed
- **Dead experimental subsystems** — `benchmark/memory/{enterprise,distributed,production}/`,
  the legacy standalone runner in `benchmark/retrieval/` (`benchmark_orchestrator`,
  `performance_tester`, `sample_benchmark_runner`, `leaderboard_generator`), and five
  unwired strategy modules. None were reachable from the CLI or study pipeline;
  their test files were removed with them.
- **Committed datasets** — third-party datasets (LoCoMo, LongMemEval, SQuAD, CoQA)
  are no longer redistributed in the repository. `scripts/prepare_datasets.py
  --download --convert` fetches all of them (LoCoMo included) from their original
  sources under their original licenses. Cuts the repo from ~60 MB to ~5 MB.
- **Internal planning documents** — roadmap/phase-plan/assessment docs removed from
  `docs/`; the user-facing architecture, API reference, runbook, and metric
  definitions remain.

### Added
- Community health files: `CODE_OF_CONDUCT.md`, `SECURITY.md`, `CITATION.cff`, `.github/CODEOWNERS`, and Dependabot config for pip and GitHub Actions.
- Trove classifiers in `pyproject.toml`.
- **Memory-System Arena** (`scripts/arena_runner.py`) — runs external memory
  systems and the native stack through one identical ingest→query→judge
  protocol; zero-cost/local-only by ground rule (`docs/ARENA_PLAN.md`).
  Adapters behind the store contract: `Mem0Store` (mem0ai 2.1.0, documented
  Ollama local stack), `GraphitiStore` (graphiti-core 0.30.2, vendor Ollama
  recipe + embedded FalkorDB Lite), `ZepStore` (Zep Cloud, dormant — paid).
  Vendor configs committed verbatim with doc citations, SDK pins, and
  disclosed deviations under `configs/arena/`. Contract test suite with
  API-faithful fakes (`tests/contract/test_external_store_contract.py`).
- **`backend` / `scoring_mode` study dimensions** — external-backend cells
  carry provenance through cell → config → grid CSV and are excluded from
  native strategy rankings; `memory_type="all"` runs the full native system
  (all long-term stores) for fair arena baselines.
- **Judge scores in results** — `llm_judge_score` / `llm_judge_queries` now
  survive worker→result→CSV round-trips (previously computed by the scenario
  runner and silently dropped); `RetrievedMemory.content` lets external
  systems hand the judge the text they actually returned (their IDs resolve
  to nothing in the gold store — the judge previously saw an empty context).
- **Judge pinned in config** — `judge.model` in `configs/study_defaults.yaml`
  is now wired (was dead config); endpoint via `--ollama-url` or
  `BENCHMARK_JUDGE_BASE_URL`; reported-run protocol in `docs/RUNBOOK.md`.
- **`--doctor` command** — reads CPU, RAM, GPU and installed packages; prints
  hardware capability matrix and copy-paste ready run command tailored to the
  detected hardware. Runs as `python scripts/study_runner.py --doctor` or `memtuner doctor`.
- **Recency baseline strategy** (`RecencyStrategy`) — returns K most recently
  injected memories, ignoring query content. Runs automatically in Phase 1
  alongside BM25. Anchors all comparisons with a query-agnostic lower bound.
- **Bootstrap confidence intervals** (`bootstrap_ci`, `significance_table`) —
  95% non-parametric percentile bootstrap per strategy group. Activated via
  `--seeds 42 123 456`. Non-overlapping CIs flagged with ★ in report.
- **Multi-seed runs** (`--seeds`) — run each cell once per seed and pool results
  for statistical significance reporting.
- **Early stopping for Phase 4** (`--early-stop-patience`) — stops testing λ
  values per decay policy once composite score plateaus for N consecutive steps.
  Default patience=3; saves 30–50% of Phase 4 decay cells on typical datasets.
- **Per-dataset recommendations** — `rank_by_dataset()` in aggregator; separate
  best-config table per dataset in report (LoCoMo vs LongMemEval differ).
- **Model filtering flags** — `--skip-models`, `--only-models`, `--skip-rerankers`
  for excluding large/slow models without editing source.
- **Apple MPS support** — `hw_probe.py` detects Apple Silicon MPS backend;
  all embedding and reranker models now use `DEVICE` from hw_probe instead of
  hardcoded `"cuda" if ... else "cpu"`.
- **Math correctness test suite** — 41 unit tests covering all formulas:
  decay functions (all policies + archival floor), composite score (weights + gate),
  recency ordering, bootstrap CI properties, and RRF k=60 fusion.
- **Simulation figures** — `benchmark.reporting.simulation_plots` generates
  publication-quality mathematical figures: decay curves, composite sensitivity,
  RRF fusion analysis, λ×time phase-space contour plot.
- **Incremental embedding index** — each memory encoded exactly once per cell
  (not once per day); reduces total encoding work from O(N²) to O(N).
- **Query prewarm** — all day's queries batch-encoded in one GPU call before
  the per-query loop; eliminates N single-query kernel launches per day.
- **Full-corpus reranking** — CrossEncoder scores all memories, not a BM25 top-N
  subset. Gold memories can no longer be dropped before reranking.
- **Direct CrossEncoder on GPU** — reranker models (`ms-marco-MiniLM-L6-v2`,
  `bge-reranker-base`) now use `CrossEncoder.predict()` directly; no Ollama or
  HTTP overhead.
- **LLM judge integration** — `--judge-model` + `--ollama-url` enables
  `EndToEndEvaluator` (Nemotron-Mini-4B-Instruct / Gemma-4B via Ollama).
  Works with any OpenAI-compatible endpoint including OpenAI API and local models.
- **CoQA adapter fix** — questions were passed as dicts instead of strings;
  now correctly extracts `input_text` field.
- **LongMemEval adapter fix** — `_date_to_day()` now uses days-since-epoch
  (no more day-of-month collisions across months); `haystack_session_ids` mapped
  to generated memory IDs correctly.
- **Synthetic adapter fix** — query day now guaranteed ≥ max injection day of
  gold memories (temporal validity enforced).
- **`Dockerfile`** — multi-stage CPU/GPU build; `--gpus all` for NVIDIA.
- **GitHub templates** — issue templates (bug report, feature request),
  PR template with math-test checklist.
- **`CONTRIBUTING.md`** — dev setup, test commands, adapter/strategy guides,
  PR checklist.
- **`CHANGELOG.md`** (this file).

### Changed
- `EMBEDDING_MODELS_OLLAMA` is now `[]` — bge-m3 and qwen3-embedding moved to
  `EMBEDDING_MODELS_LOCAL` (direct PyTorch, no HTTP overhead).
- `EMBEDDING_MODELS_LOCAL` now includes `Qwen/Qwen3-Embedding-4B` (7.6 GB,
  fits alone on 16 GB GPU).
- Startup banner shows GPU backend (`cuda`/`mps`/`cpu`), dependency status,
  and auto-skips Phases 2–4 if `sentence-transformers` is not installed.
- pyproject.toml version bumped to 0.1.0; added keywords, project URLs, `bm25`/`judge`/`stats` optional dependency extras. `httpx` pin loosened to `>=0.28.0`.
- `strategy_ranking` in aggregator now separates fallback cells (OOM, 404)
  into `embeddings_fallback` label so they don't dilute real strategy averages.
- 404 "model not found" errors in `base_store.py` are now hard failures (cell
  marked failed) instead of silent strategy-disable producing fallback recalls.

### Fixed
- **Holdout/horizon interaction** — the temporal-holdout split day was
  computed from the (possibly padded) evaluation horizon; a horizon larger
  than a dataset's day span pushed the scoring window past every query, and
  the cells were recorded as `✓ success, recall=0.0`. Split now derives from
  the days that contain data, zero-scored cells are recorded as **failed**,
  and the loader warns when holdout queries reference only held-out memories
  (same-day-gold datasets). `memtuner doctor` flags unscorable gold files.
- **Reranker lift artifact** — `rank_by_reranker()` pooled every study phase
  into the "none" baseline and the phase-5 control used a different stage-1
  (semantic) than the llm_rerank treatment (BM25). Lift now compares phase-5
  cells only and the control is a `bm25` cell; previously published negative
  lifts were meaningless.
- **Multi-store index clobbering** — all enabled stores shared one retrieval
  strategy instance, so the last store to index (often an empty one) wiped
  the index for the rest; any multi-store config silently scored 0. The
  composer now builds one strategy instance per module.
- **Mem0 v2 API compatibility** — `search()` uses
  `filters={"user_id": …}` + `top_k` (top-level `user_id`/`limit` are
  rejected by mem0ai ≥2); the contract-test fake enforces the real signature
  so drift fails in CI.
- `_INDEX_CACHE` in `EmbeddingsStrategy` stored a list alias instead of a copy;
  incremental appends corrupted the cached list, causing `IndexError` in later
  cells hitting the same corpus hash.
- All `open()` calls in `aggregator.py` and `study_aggregator.py` now include
  `encoding="utf-8"` (Windows ANSI locale corruption fix).
- `.env` loader now uses `encoding="utf-8"`.
- `EmbeddingsStrategy.is_available()` no longer requires `BENCHMARK_EMBEDDING_MODEL`
  env var — it now checks only whether `sentence-transformers` is importable.
- OOM during embedding encode now halves `batch_size` and retries instead of
  crashing the cell.
- Phase 4 seed sanitization: when recommended strategy requires Ollama but
  recommended model is local-only, strategy corrected to `"embeddings"`.
- Squad gold file preflight check: 0-byte files detected and skipped before
  scheduling 96 cells that would all fail.

---

## [0.0.1] — 2026-08-09 (initial development release; no GitHub release tag)

### Added
- Initial five-phase adaptive study runner (`scripts/study_runner.py`)
- BM25 retrieval strategy with corpus cache
- EmbeddingsStrategy with model singleton LRU cache
- HybridStrategy with Reciprocal Rank Fusion (RRF, k=60)
- LLMRerankStrategy (CrossEncoder n-gram baseline)
- Four decay policies: exponential, linear, logarithmic, tiered
- Four memory stores: Episodic, Semantic, Preference, Entity
- Dataset adapters: LoCoMo, LongMemEval, SQuAD 2.0, CoQA, Synthetic
- Metrics: Recall@K, Precision@K, MRR, NDCG, F1, Temporal Accuracy, Composite
- 6-panel PNG study report (publication-quality, 300 DPI)
- `benchmark` CLI entry point
- GitHub Actions CI: lint + test + build

---

[Unreleased]: https://github.com/karangehlod/memtuner/tree/main

[0.0.1]: https://github.com/karangehlod/memtuner/tree/v0.0.1
