# MemTuner

<p align="center">
  <strong>Adaptive benchmarking and configuration tuning for AI agent memory retrieval systems.</strong><br>
  Sweep every configuration in one command · Get one report with the optimal operating point
</p>

<p align="center">
  <a href="https://github.com/karangehlod/memtuner/actions/workflows/ci.yml">
    <img src="https://github.com/karangehlod/memtuner/actions/workflows/ci.yml/badge.svg" alt="CI">
  </a>
  <a href="https://github.com/karangehlod/memtuner/actions/workflows/math_tests.yml">
    <img src="https://github.com/karangehlod/memtuner/actions/workflows/math_tests.yml/badge.svg" alt="Math Tests">
  </a>
  <img src="https://img.shields.io/badge/python-3.11%2B-blue" alt="Python">
  <img src="https://img.shields.io/badge/license-Apache%202.0-green" alt="License">
  <img src="https://img.shields.io/badge/version-0.0.1-informational" alt="Version">
  <img src="https://img.shields.io/badge/status-research--ready-orange" alt="Status">
</p>

---

## Overview

MemTuner is an adaptive experiment runner for AI agent memory retrieval systems. It systematically evaluates retrieval strategies, embedding models, hybrid BM25/semantic fusion, reranking, temporal decay, and memory types to produce evidence and dataset-specific recommendations. Its rankings are not universal production prescriptions: they apply to the evaluated dataset, workload, hardware, metric weights, and evaluation protocol.

Most memory benchmarks answer: *"Can model X remember fact Y?"*

MemTuner answers: *"Which combination of memory type, retrieval strategy, embedding model, BM25/semantic weight, reranker, and decay rate gives the best recall–precision tradeoff — and how does changing each knob move the needle?"*

**Why this matters:** Production agent memory systems require five independent design decisions: what to store (memory type), how to find it (retrieval strategy), which model to use (embedding), how to rank results (reranker), and when to forget (decay). Without a systematic sweep, developers make guesses. MemTuner provides empirical answers.

---

## When to use MemTuner — and why

### Use it when you are:

**Building a production agent with long-term memory**
You're integrating a memory layer into a chatbot, coding assistant, or autonomous agent and need to decide: BM25 vs embeddings vs hybrid? Which embedding model? Should I add temporal decay? MemTuner gives you empirical answers on your actual corpus and query distribution — not generic benchmarks on unrelated data.

**Evaluating an existing memory system before shipping**
You have a prototype working. Before deploying, you want to know if recall@10 is actually good enough and which configuration to ship. MemTuner's five-phase sweep identifies the optimal configuration and reports bootstrap CIs so you know how stable the answer is.

**Comparing retrieval strategies across datasets**
You want to know whether BM25 + semantic hybrid outperforms pure semantic across LoCoMo, SQuAD, and MS MARCO — and whether the answer changes by dataset. MemTuner's per-dataset recommendations are precisely designed for this.

**Writing a research paper on agent memory**
You need reproducible, statistically-grounded ablation results. MemTuner outputs CSV/JSON artifacts, generates publication-quality figures, computes 95% bootstrap CIs, and flags leakage. The five-phase adaptive design is citation-ready (BibTeX in README).

**Debugging why your memory system has low recall**
You have a system with poor recall and you're not sure whether it's the embedding model, the BM25 weight, or the decay policy. Run `--mode default` on your dataset and the Phase 3 hybrid weight curve will show exactly where the tradeoff breaks.

---

### Do NOT use it when:

- **You need very large-scale or approximate retrieval** — MemTuner's dense index is exact and held in memory. Check the [capacity guidance](#scale-limits), estimate memory use for your embedding dimensions, and run a representative workload before deciding whether it fits.
- **You want a quick "is my RAG working?" check** — Use `memtuner study --mode quick` (BM25 baseline only, ~1 min) as a sanity check, but for production validation you want Phases 2–4.
- **You need online/streaming memory evaluation** — MemTuner evaluates a static corpus with pre-defined gold queries. It does not model memory growth over a live session.
- **Your task is generation quality, not retrieval** — MemTuner measures Recall@K, MRR, and NDCG. If your primary concern is answer fluency or factual accuracy of generated text, add `--judge-model` to layer an LLM judge on top.
- **You need a universal strategy recommendation** — configuration rankings are evidence for the tested data and workload. Validate the selected configuration on an untouched production-like holdout before deployment.

---

### Why MemTuner over alternatives?

| | MemTuner | MTEB | RAGAS | LlamaIndex eval |
|---|---|---|---|---|
| **What it measures** | Retrieval config quality for agent memory | Embedding model quality | RAG pipeline quality (answer faithfulness, context recall) | RAG answer quality |
| Agent-specific memory types (episodic/semantic/preference) | ✅ | ❌ | ❌ | ❌ |
| Five-knob retrieval config sweep | ✅ | ❌ | ❌ | ❌ |
| Temporal decay policies | ✅ | ❌ | ❌ | ❌ |
| Per-dataset adaptive seeding | ✅ | ❌ | ❌ | ❌ |
| IR metrics (Recall@K, MRR, NDCG) | ✅ | ✅ | Partial | Partial |
| Bootstrap CIs + significance | ✅ | ✅ | ❌ | ❌ |
| Works fully offline (no LLM API) | ✅ | ✅ | Optional¹ | Optional¹ |
| Datasets included out of the box | 14 | 129 | 3 | Varies |
| One command → full config report | ✅ | ❌ | ❌ | ❌ |
| LLM judge for answer quality | Optional (`--judge-model`) | ❌ | ✅ (core feature) | ✅ (core feature) |

¹ RAGAS and LlamaIndex eval default to OpenAI but can use any LLM via LiteLLM — the LLM judge is optional in MemTuner too.

**The key difference**: MTEB tells you *which embedding model is best* across a fixed benchmark suite. RAGAS tells you *whether your generated answers are faithful*. MemTuner tells you *which combination of memory type, embedding model, BM25 weight, reranker, and decay policy gives the best retrieval* on your specific corpus and query distribution — and it does so without requiring any LLM call for the core benchmark.

### Key design decisions

- **Five-phase adaptive study** — each phase uses the prior winner as seed, so later phases automatically build on the best earlier configuration
- **Local model execution where configured** — sentence-transformers embeddings and cross-encoder rerankers use the locally selected device (CUDA, MPS, or CPU); optional endpoint-backed models are separate
- **Statistical summaries** — Bootstrap confidence intervals and significance summaries are available; report sample/seed counts and interpret them in the context of the study design
- **Early stopping** — Phase 4 can skip subsequent decay-policy work when earlier results show no benefit over the no-decay baseline
- **Per-dataset recommendations** — the best strategy varies significantly by dataset; results are reported per-dataset, not just as a cross-dataset average

---

## Table of Contents

- [When to use MemTuner](#when-to-use-memtuner--and-why)
- [Benchmark Design](#benchmark-design)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Memory-System Arena](#memory-system-arena)
- [Models](#models)
- [Running the Benchmark](#running-the-benchmark)
- [Output](#output)
- [Datasets](#datasets)
- [Mathematical Foundations](#mathematical-foundations)
- [Results](#results)
- [Statistical Analysis](#statistical-analysis)
- [Simulation Figures](#simulation-figures)
- [Architecture](#architecture)
- [Documentation](#documentation)
- [Development](#development)
- [Contributing](#contributing)
- [Citation](#citation)
- [License](#license)

---

## Benchmark Design

### Five adaptive phases

Each phase seeds the next from its winner. The BM25 weight found in Phase 3 flows into Phase 4 decay cells; the best embedding from Phase 2 flows into all later phases.

Here, “adaptive” describes the multi-phase experiment schedule. The separate `adaptive` retrieval strategy uses deterministic keyword rules to route queries; it is neither gold-labeled oracle routing nor feedback-trained learning.

```mermaid
flowchart LR
    DS[(Dataset\nGold JSON)] --> P1

    subgraph P1["Phase 1 — Baselines"]
        direction TB
        B1[BM25]
        R1[Recency]
    end

    subgraph P2["Phase 2 — Embedding Sweep"]
        direction TB
        E1[MiniLM-L6]
        E2[BGE-base ✓]
        E3[BGE-M3]
        E4[Qwen3-0.6B]
        E5[EmbeddingGemma]
    end

    subgraph P3["Phase 3 — Hybrid Weight"]
        direction TB
        H1["bm25w=0.1…1.0\nfine zoom around best"]
    end

    subgraph P4["Phase 4 — Decay × Lambda"]
        direction TB
        D1["exponential × 8λ"]
        D2["logarithmic × 8λ"]
        D3["linear × 8λ"]
        D4["tiered × 8λ"]
    end

    subgraph P5["Phase 5 — Reranker ⚠️ CUDA only"]
        direction TB
        RR1[bge-reranker-base]
        RR2[ms-marco-MiniLM]
        RR3[none baseline]
    end

    OUT[(Reports\nCSV · JSON · PNG)]

    P1 -->|"best strategy\n+ BM25 recall"| P2
    P2 -->|"best embed\n+ backend"| P3
    P3 -->|"best embed\n+ bm25_weight"| P4
    P4 -->|"best embed\n+ decay policy"| P5
    P5 --> OUT
```

> **Hardware note:** Phase 5 (CrossEncoder reranking) requires CUDA (NVIDIA GPU). MPS (Apple Silicon) hangs on `CrossEncoder.predict()`. Phases 1–4 run fully on MPS and CPU.

### Memory types benchmarked

| Type | Stores | Example content |
|------|--------|-----------------|
| **Episodic** | `EpisodicStore` | Conversation turns, events with timestamps |
| **Semantic** | `SemanticStore` | Facts, knowledge, structured information |
| **Preference** | `PreferenceStore` | User preferences, personal context |
| **Entity** | `EntityStore` | Named entities and their attributes (pass `--memory-types episodic semantic preference entity` to include) |

---

## Installation

**Requirements:** Python 3.11+

```bash
git clone https://github.com/karangehlod/memtuner.git
cd memtuner

python -m venv .venv
source .venv/bin/activate          # Linux/macOS
.venv\Scripts\activate             # Windows PowerShell

pip install -e ".[viz]"
cp .env.example .env
```

### GPU support by platform

The benchmark auto-detects the best available GPU backend at startup via `hw_probe.py`.
Batch sizes and worker counts are computed from actual hardware — no manual tuning needed.

| Platform | GPU backend | Detected as | Notes |
|----------|------------|-------------|-------|
| **Windows / Linux — NVIDIA** | CUDA | `device=cuda` | Full support, recommended hardware |
| **macOS — Apple Silicon (M1/M2/M3/M4)** | MPS | `device=mps` | Full support via PyTorch MPS backend |
| **Linux — AMD (ROCm)** | ROCm via CUDA compat | `device=cuda` | Install ROCm build of PyTorch |
| **Any — CPU only** | None | `device=cpu` | Supported; embedding phases may take longer. Use `memtuner doctor` to estimate local runtime. |

**Windows — CUDA PyTorch (NVIDIA GPU):**
```powershell
# Find your CUDA version: nvidia-smi (look for "CUDA Version: X.Y")
pip uninstall torch torchvision torchaudio -y
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
# cu124 = CUDA 12.4   cu121 = CUDA 12.1   cu118 = CUDA 11.8

python -c "import torch; print('CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0))"
# Expected: CUDA: True  NVIDIA RTX A4000
```

**macOS Apple Silicon — MPS backend:**
```bash
# Standard PyTorch install includes MPS — no extra steps needed
pip install torch torchvision torchaudio
python -c "import torch; print('MPS:', torch.backends.mps.is_available())"
# Expected: MPS: True
```

**Linux — AMD GPU (ROCm):**
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/rocm5.7
python -c "import torch; print('ROCm CUDA:', torch.cuda.is_available())"
```

---

## Quick Start

Two commands. Datasets download and convert themselves the first time a run
needs them — there is no separate data-preparation step.

```bash
memtuner doctor              # 1. hardware check + a copy-paste command tuned to your machine
memtuner study --mode quick  # 2. fast sanity check on all datasets (BM25 + recency, no GPU)
```

`doctor` prints your CPU/RAM/GPU, which of the 5 phases your machine can run,
which datasets are already on disk, and the exact `study` command to run next.
Example on a 16 GB NVIDIA GPU:

```
  ✓  CPU: 24 logical cores
  ✓  RAM: 64.0 GB total
  ✓  GPU: NVIDIA CUDA — RTX A4000 (16384 MB VRAM, 48 SMs)
  ✓  Phases 1–5 — all phases including CrossEncoder reranker

  memtuner study --mode full --workers 23
```

> **HuggingFace datasets:** if `HF_TOKEN` is set in `.env`, all datasets
> download authenticated. Without it, HuggingFace-hosted sources are tried
> anonymously; any that fail are skipped with a log line telling you to add
> `HF_TOKEN=hf_...` to `.env` — everything else still downloads and runs.

### The whole thing — every dataset, every phase

The proper full benchmark, start to finish:

```bash
memtuner doctor --apply               # 1. hardware check; writes worker/model config to .env
memtuner study --mode full            # 2. all datasets × all 5 phases, merged report
memtuner reports                      # 3. HTML dashboard + data JS from all past runs
memtuner plots                        # regenerate PNG charts from past runs
memtuner plots --dpi 300              # high-res for publication
```

With no `--gold-dataset` argument, `study` auto-downloads every available
dataset and merges the results into one report. No extra flags are needed for
a correct run: the evaluation horizon follows each dataset's natural span
(so long-range datasets like LoCoMo evaluate **all** their queries), and
query↔corpus overlap is reported as a per-dataset note rather than a refusal.

**If a dataset is skipped or its numbers look wrong:**

```bash
# "cannot load dataset — Failed to parse gold dataset JSON" → the gold file is
# corrupt (doctor flags 0-byte/non-JSON gold files). Delete it and rebuild:
rm data/input/<name>_gold.json
python scripts/prepare_datasets.py --convert --force

# After pulling adapter changes, gold files do NOT regenerate on their own —
# plain --convert skips existing files. Force a rebuild so fixes take effect:
python scripts/prepare_datasets.py --convert --force
```

Warnings a run may print, and what they mean: `[horizon]` — a pinned window
excludes some queries (the run auto-uses the natural span unless you pinned
one); `OVERLAP NOTE` — queries verbatim-overlap the corpus, which favors
lexical strategies (expected for retrieval benchmarks; weigh bm25-vs-semantic
gaps accordingly); `[size]` — fewer than 30 queries, results are anecdotal.

### Scoped runs — one dataset, or specific phases

```bash
# One dataset (auto-downloaded if missing), full 5 phases
memtuner study --gold-dataset data/input/locomo10.json --mode full

# Quick sanity check on one dataset (~1 min, no GPU)
memtuner study --gold-dataset data/input/locomo10.json --mode quick

# Only specific phases (1=baselines 2=embeddings 3=hybrid 4=decay 5=reranker)
memtuner study --gold-dataset data/input/locomo10.json --mode custom --phases 1 2

# Example repeated-seed run. Runtime grows with the repeated cells.
# Interpret each reported interval using its actual N and the study protocol;
# seed count alone does not establish independent observations.
memtuner study --gold-dataset data/input/locomo10.json --mode full --seeds 42 123 456

# With LLM judge for answer-quality scoring (any OpenAI-compatible endpoint).
# Recommended for any run whose numbers you plan to report or compare:
# retrieval metrics alone measure "was the right memory in the top K",
# the judge measures "did we produce the right answer".
memtuner study --gold-dataset data/input/locomo10.json --mode full \
  --ollama-url http://localhost:11434/v1 --judge-model nemotron-3-nano:4b
```

### Verify your install

```bash
python -m pytest tests/ -m "unit or contract" -q    # ~15 s, same suite CI runs
```

### Configuration — what lives where

| File | Purpose | Validated by |
|---|---|---|
| `.env` | Secrets and machine overrides (`HF_TOKEN`, `BENCHMARK_WORKERS`, judge endpoint). `memtuner doctor --apply` writes the hardware block for you. | — |
| [configs/benchmark_config.yaml](configs/benchmark_config.yaml) | Runtime tuning: composite score weights, dataset display names, plot colors. Any value can be overridden with a `BENCHMARK_*` variable in `.env`. Edit directly. | — |
| [configs/profiles/*.yaml](configs/profiles/) | Scenario/workload configs (queries-per-day profiles) used by `memtuner run`. | `memtuner validate -c <file>` |
| [configs/study_defaults.yaml](configs/study_defaults.yaml) | Which embedding/reranker models the study sweeps; also sets default `seed`, `workers`, `recall_k`, and judge endpoint. Pass with `--study-config`. | — |

All outputs go to `data/output/study_<run_id>/`.

---

## Memory-System Arena

The arena runs **third-party memory systems and MemTuner's native stack
through one identical protocol** — ingest the dataset's timeline, answer the
holdout queries, score the answers with a pinned local LLM judge — so systems
can be compared on the same footing instead of on vendor self-reports.

**Everything is free and local.** No API keys, no per-token billing, no cloud
services: judge, embedders, and every arena backend run on your own hardware
(the full policy is ground rule 9 in [docs/ARENA_PLAN.md](docs/ARENA_PLAN.md)).
Vendors publish managed-platform numbers; the arena answers a different
question — *what do these systems do when you run them yourself, for free?*

```bash
# One-time model pulls (see docs/RUNBOOK.md for the full list)
ollama pull nemotron-3-nano llama3.1:8b nomic-embed-text

python scripts/arena_runner.py \
  --systems native mem0 graphiti \
  --gold-dataset data/input/locomo10.json \
  --seeds 42 123 456 \
  --ollama-url http://localhost:11434/v1
```

Add `--query-audit` to write opt-in per-query JSONL traces in the run output
directory — one file per study cell. No raw query, gold answer, or
retrieved-context *field* is recorded, but the generated answer and raw judge
response are model-written text that **may quote any of them**, so treat the
traces as dataset-derived: keep them local, keep the output directory
git-ignored, and review before sharing. See
[docs/ARENA_METHODOLOGY.md](docs/ARENA_METHODOLOGY.md) for the protocol, trace
fields, limitations, and outstanding publication gates.

| System | What runs | Config (cited & pinned) | Scoring |
|---|---|---|---|
| `native` | MemTuner's own stores, **all enabled** (full system) | `configs/arena/baseline_rag.yaml` (frozen tuning winner) | gold-ID retrieval + judge |
| `mem0` | Mem0 OSS (`mem0ai`), local stack: Ollama LLM + embedder, embedded Qdrant | [configs/arena/mem0.yaml](configs/arena/mem0.yaml) | judge-primary; gold-ID recall is a provenance-mapped lower bound |
| `graphiti` | Graphiti (`graphiti-core`) — the OSS graph framework that powers Zep — Ollama recipe + embedded FalkorDB Lite | [configs/arena/graphiti.yaml](configs/arena/graphiti.yaml) | judge-primary (facts, no gold IDs) |
| `zep` | ⛔ Zep **Cloud** — paid managed service, outside the free arena; adapter kept for self-funded comparisons (`ZEP_API_KEY`) | [configs/arena/zep.yaml](configs/arena/zep.yaml) | judge-primary |

How the numbers stay honest:

- **The judge is mandatory.** Judged answer accuracy is the only metric that
  is defined for every system; the runner refuses to start without a judge
  endpoint (`--allow-no-judge` runs retrieval-only and marks the output
  non-publishable). Retrieval Recall@K is shown for context but external
  systems rewrite memories at ingest, so their recall is a lower bound at
  best — compare systems on the judge column.
- **No tuning phases, no per-system tuning.** One flat cell per
  system × dataset × seed. Each external system runs its vendor's
  *documented* configuration, committed verbatim under
  [configs/arena/](configs/arena/) with the doc URL, retrieval date, and SDK
  version pin — and a `deviations:` list for every departure (e.g. Mem0's
  LLM switched from OpenAI to its documented Ollama provider to satisfy the
  zero-cost rule). Vendors are welcome to correct their config via PR.
- **Same holdout, same horizon.** 20% trailing-days holdout, natural-span
  horizons, and cells that score zero queries fail loudly instead of
  reporting 0.0.
- **Isolation is contract-tested.** Every adapter passes a substitutability
  suite ([tests/contract/test_external_store_contract.py](tests/contract/test_external_store_contract.py)):
  per-cell namespace isolation, verified teardown, and API-faithful fakes
  that make vendor SDK signature drift fail in CI.

Letta (f.k.a. MemGPT) is not in the roster yet: its self-hostable V1 Python
API server was retired to an archive branch in favor of the TypeScript-first
"Letta Code" — the adapter waits until there is a stable Python surface to
verify against. Roadmap, protocol, and acceptance criteria:
[docs/ARENA_PLAN.md](docs/ARENA_PLAN.md).

MemoryAgentBench is a possible future complementary benchmark, not a current
MemTuner result. Its adapter, task fit, constituent-data provenance, and
licenses must be reviewed before inclusion.

---

## Models

All models download automatically from HuggingFace on first run and are cached locally. **Pre-download recommended** before long runs:

```python
# Save as download_models.py and run once
from sentence_transformers import SentenceTransformer, CrossEncoder

SentenceTransformer("all-MiniLM-L6-v2")                           #   90 MB
SentenceTransformer("BAAI/bge-base-en-v1.5")                      #  210 MB
SentenceTransformer("BAAI/bge-m3")                                # 1,100 MB
SentenceTransformer("Qwen/Qwen3-Embedding-0.6B",
                    trust_remote_code=True)                        # 1,200 MB
SentenceTransformer("Qwen/Qwen3-Embedding-4B",
                    trust_remote_code=True)                        # 7,600 MB  (fits alone on 16GB GPU)

CrossEncoder("cross-encoder/ms-marco-MiniLM-L6-v2")               #   90 MB
CrossEncoder("BAAI/bge-reranker-base")                            #  210 MB
print("All models cached.")
```

**Total download: ~3.5 GB** (one-time; all runs reuse the cache)

### VRAM usage

| Scenario | Models active | VRAM used | A4000 headroom |
|----------|--------------|-----------|----------------|
| Embedding only (bge-m3) | weights + activations | ~1,400 MB | 14.1 GB free |
| Reranker (bge-m3 + bge-reranker) | both resident | ~1,700 MB | 13.8 GB free |
| Embedding + judge (bge-base + nemotron Q4) | both resident | ~3,400 MB | 12.1 GB free |
| Qwen3-4B embedding alone | weights + activations | ~8,000 MB | 7.5 GB free |

Batch sizes are auto-computed from GPU VRAM at startup (`benchmark/resources/hw_probe.py`). CUDA OOM triggers automatic batch-size halving and retry.

---

## Running the Benchmark

### CLI entry point

All benchmark runs go through `memtuner study` (or `python scripts/study_runner.py` directly).
The `memtuner` command requires `pip install -e .` with the venv active.

```bash
# Both of these are equivalent:
memtuner study --gold-dataset data/input/locomo10.json --mode quick
python scripts/study_runner.py --gold-dataset data/input/locomo10.json --mode quick
```

For a direct Cartesian sweep of explicit retrieval parameters, use `memtuner sweep`:

```bash
memtuner sweep --dataset data/input/locomo10.json \
  --strategies bm25 --k-values 5 --k-values 10 \
  --lambdas 0 --lambdas 0.05 --alphas 0 --alphas 0.5 \
  --output data/output
```

Each combination runs independently. `--k-values` sets Recall@K for the scenario and evaluators;
`--lambdas` sets the decay rate, and `--alphas` sets the decay-ranking weight. K must be 1–100;
lambda and alpha must be 0–1. Results are written to `sweep_results.json`. This explicit grid is
separate from the adaptive multi-phase `memtuner study` workflow.

### Run options

| Flag | Default | Description |
|------|---------|-------------|
| `--gold-dataset PATH [PATH ...]` | required* | One or more dataset paths. Omit to auto-download and run all available. |
| `--mode` | `default` | `quick` (ph1) · `default` (ph1–3) · `full` (ph1–5) · `custom` |
| `--phases N [N ...]` | from mode | Run specific phases only, e.g. `--phases 1 2` or `--phases 4 5` |
| `--workers N` | `cpu_count - 1` | Parallel threads for BM25/recency phases |
| `--seed N` | `42` | Single random seed |
| `--seeds N [N ...]` | `[--seed]` | Multiple seeds for bootstrap CIs, e.g. `--seeds 42 123 456` |
| `--test-holdout-fraction F` | `0.20` | Validation fraction used for phase selection; `0` is exploratory only. |
| `--final-test-holdout-fraction F` | `0` | Optional untouched tail. The configuration is selected by mean validation composite across seeds, then tested once per configured seed; successful runs are aggregated and failed/missing seeds are reported. Validation and final fractions must sum to less than `1`. |
| `--allow-small-sample` | off | Allow a nonzero validation window with fewer than 30 scored queries only as an explicitly labeled smoke run. Zero scored queries are always skipped. |
| `--early-stop-patience N` | `3` | Phase 4 early-stopping patience; `0` disables |
| `--ollama-url URL` | none | Ollama / OpenAI-compatible judge endpoint |
| `--judge-model MODEL` | none | LLM judge model, e.g. `nemotron-3-nano:4b` |
| `--workload` | unset | `low_qpd` (14d) · `medium_qpd` (50d) · `high_qpd` (90d). Passing this **pins** the evaluation window to the profile's day-range; leaving it unset lets the horizon follow each dataset's natural span. **Different windows evaluate different query subsets — results are not comparable across them.** |
| `--leakage-policy` | `warn` | `warn` prints each dataset's verbatim query↔corpus overlap rate (expected for retrieval benchmarks; it signals lexical-strategy advantage) and records it in run metadata. `fail` refuses overlapping datasets — use when evaluating generation, not retrieval. |
| `--memory-types` | `episodic semantic preference` | Memory types to benchmark (auto-pruned to types present in dataset) |
| `--skip-models MODEL [MODEL ...]` | none | Exclude specific embedding models by name (e.g. models too large for your VRAM) |
| `--only-models MODEL [MODEL ...]` | none | Whitelist: only run these embedding models |
| `--skip-rerankers MODEL [MODEL ...]` | none | Exclude specific reranker models from Phase 5 |
| `--evaluation-horizon N` | dataset max | Positive number of dataset days to evaluate; an explicit value is a strict cap and queries on later days are excluded. Defaults to each dataset's natural span. Precedence: this flag > `--workload` profile window > natural span. A horizon leaving zero scored validation queries skips the dataset. By default, fewer than 30 scored validation queries also skips it; use `--allow-small-sample` only for smoke tests. |
| `--study-config YAML` | `configs/study_defaults.yaml` | YAML file controlling which models are swept and default parameters |
| `--no-plots` | off | Skip PNG generation (useful on headless / CI servers) |
| `--output-dir PATH` | `data/output` | Output root directory |
| `--merge CSV [CSV ...]` | — | Merge existing grid CSVs into one unified report (no re-running) |
| `--doctor` | — | Print hardware analysis and copy-paste commands, then exit |

---

### Running each phase individually

Run phases independently with `--mode custom --phases N`. Each standalone phase uses
sensible defaults for the upstream seed values (best embedding, best bm25_weight, etc.).
Pass `--skip-models` to exclude models that don't fit your VRAM.

```bash
# Phase 1 — BM25 + Recency baselines (~1 min, no GPU)
memtuner study \
  --gold-dataset data/input/locomo10.json \
  --mode custom --phases 1

# Phase 2 — Embedding model sweep (runtime depends on models, dataset, and device)
memtuner study \
  --gold-dataset data/input/locomo10.json \
  --mode custom --phases 2

# Phase 3 — Hybrid BM25/semantic weight sweep
memtuner study \
  --gold-dataset data/input/locomo10.json \
  --mode custom --phases 3

# Phase 4 — Temporal decay sweep
memtuner study \
  --gold-dataset data/input/locomo10.json \
  --mode custom --phases 4

# Phase 5 — Reranker comparison (CUDA required)
# On Apple Silicon / CPU: CrossEncoder cells are automatically skipped
memtuner study \
  --gold-dataset data/input/locomo10.json \
  --mode custom --phases 5

# Phases 1+2 only (baseline + embedding, skip hybrid/decay/reranker)
memtuner study \
  --gold-dataset data/input/locomo10.json \
  --mode custom --phases 1 2
```

---

### Running multiple datasets

Omit `--gold-dataset` to run **everything** — each dataset runs sequentially
(auto-downloading if missing) and a merged report is produced at the end:

```bash
memtuner study --mode full
```

Or name a specific subset:

```bash
# Recommended first publication run — LoCoMo + LongMemEval
memtuner study \
  --gold-dataset data/input/locomo10.json data/input/longmemeval_oracle_gold.json \
  --mode full

# Rough full-study times on an NVIDIA A4000 (16 GB):
#   locomo10.json           ~3–4 h   longmemeval  ~2–3 h
#   squad_gold              ~4–6 h   coqa_gold    ~3–5 h
```

---

### Running on a CUDA machine

On a machine with an NVIDIA GPU, all 5 phases run including CrossEncoder rerankers.
Run `memtuner doctor` first to get the hardware-tuned command:

```bash
memtuner doctor   # prints recommended workers + any models to skip

# Typical CUDA full run (A4000 16 GB, 24 cores):
memtuner study \
  --gold-dataset data/input/locomo10.json \
                 data/input/longmemeval_oracle_gold.json \
                 data/input/squad_gold.json \
                 data/input/coqa_gold.json \
  --mode full \
  --workers 23 \
  --seeds 42 123 456

# With LLM judge for answer-quality scoring
memtuner study \
  --gold-dataset data/input/locomo10.json \
  --mode full \
  --workers 23 \
  --ollama-url http://localhost:11434/v1 \
  --judge-model nemotron-3-nano:4b
```

---

### Merging results from multiple runs

If you ran phases separately or across machines, merge the grid CSVs into one report:

```bash
memtuner study --merge \
  data/output/study_abc/study_*_grid.csv \
  data/output/study_def/study_*_grid.csv
```

---

## Running on Multiple Machines

Running Phases 1–4 on Mac (MPS) and Phase 5 on a CUDA machine lets you get full results
without needing a GPU for the entire run.

### Per-machine capability

| Phase | Mac Apple Silicon (MPS) | Linux/Windows NVIDIA (CUDA) |
|-------|------------------------|----------------------------|
| 1 — BM25 + Recency | ✅ Full | ✅ Full |
| 2 — Embedding sweep | ✅ Full (embedding only) | ✅ Full |
| 3 — Hybrid sweep | ✅ Full | ✅ Full |
| 4 — Decay sweep | ✅ Full | ✅ Full |
| 5 — Reranker (CrossEncoder) | ⚠️ `none` baseline only | ✅ Full (bge-reranker, ms-marco) |

### Workflow

**Step 1 — Configure each machine once:**
```bash
memtuner doctor --apply
# Writes BENCHMARK_WORKERS and BENCHMARK_SKIP_MODELS to .env
```

**Step 2 — Run full study on CUDA machine (recommended):**
```bash
# All datasets, all phases, statistical run
memtuner study \
  --gold-dataset data/input/locomo10.json \
                 data/input/longmemeval_oracle_gold.json \
                 data/input/squad_gold.json \
                 data/input/coqa_gold.json \
  --mode full \
  --seeds 42 123 456
```

**Step 3 — Or run phases on separate machines and merge:**
```bash
# On Mac: run Phases 1–4 only
memtuner study \
  --gold-dataset data/input/locomo10.json \
  --mode custom --phases 1 2 3 4

# On CUDA machine: run Phase 5 only (reranker needs CUDA)
memtuner study \
  --gold-dataset data/input/locomo10.json \
  --mode custom --phases 5

# Merge both grid CSVs into one report
memtuner study --merge \
  data/output/mac_run/study_*_grid.csv \
  data/output/cuda_run/study_*_grid.csv
```

**Recall@K metrics are platform-independent** — same model weights, same computation.
Only latency numbers differ between MPS and CUDA.

---

## Output

Each run writes to `data/output/study_<run_id>/`:

```
data/
├── input/                              ← datasets (do not modify)
│   ├── locomo10.json
│   ├── longmemeval_oracle_gold.json
│   ├── squad_gold.json
│   ├── coqa_gold.json
│   └── synthetic_gold.json
│
└── output/
    └── study_<run_id>/
        ├── progress_<run_id>.csv       ← LIVE: one row per completed cell (crash-safe)
        ├── study_<ts>_<id>_report.txt  ← ranked text report + per-dataset recommendations
        ├── study_<ts>_<id>_grid.csv    ← flat table, one row per cell (35+ columns)
        └── study_<ts>_<id>_summary.json← machine-readable rankings + bootstrap CIs
```

The `progress_<run_id>.csv` file is written incrementally — one row per cell as it
completes. If a run crashes at cell 50 of 100, the first 50 results are already on disk.

**What each file contains:**
- `progress_*.csv` — live checkpoint: `completed_at`, `study_phase`, `memory_type`, `retrieval_strategy`, `recall_at_k`, `mrr`, `peak_ram_mb`, `success`, …
- `_report.txt` — human-readable tables: strategy ranking, per-dataset breakdown, bootstrap CI significance table (when `--seeds` used)
- `_grid.csv` — one row per cell; import into pandas, Excel, or R for custom analysis
- `_summary.json` — structured JSON with all rankings, CIs, and recommendations

**leaderboards.json** (in `benchmark_results/`) is updated after every run with the latest per-dataset best configurations.

---

## Datasets

MemTuner benchmarks against 14 datasets, but they do not make the same claim.
**Agent-memory core evidence** is LoCoMo, LongMemEval profiles, controlled
conflict/update tasks, and validated proprietary traces. General QA and IR
datasets are reported as **transfer coverage**, not proof of end-to-end agent
memory quality. **None are redistributed in this
repository** — every dataset is downloaded from its original source the first
time a run needs it and remains under its original license. We are grateful
to the authors of these datasets; full citations and license notices are in
[NOTICE](NOTICE).

| Dataset | Path (`data/input/`) | Queries | License | What it tests |
|---------|----------------------|---------|---------|---------------|
| **LoCoMo** | `locomo10.json` | 1,977 | CC BY-NC 4.0 ([Snap Research](https://github.com/snap-research/locomo)) | Long-horizon episodic conversation memory |
| **LongMemEval** | `longmemeval_oracle_gold.json` | 470 | MIT ([Wu et al.](https://github.com/xiaowu0162/LongMemEval)) | Agent-memory core: temporal reasoning + knowledge updates; use S/M full-history profiles for scale |
| **Conflict/Update Controlled** | `conflict_update_gold.json` | 3 | This repo (Apache 2.0) | Controlled verification of corrections, authority, and deletions |
| **SQuAD 2.0** | `squad_gold.json` | 11,873 | CC BY-SA 4.0 ([Stanford NLP](https://rajpurkar.github.io/SQuAD-explorer/)) | Reading comprehension |
| **CoQA** | `coqa_gold.json` | 7,983 | Mixed ([Stanford NLP](https://stanfordnlp.github.io/coqa/)) | Conversational QA |
| **HotpotQA** | `hotpotqa_gold.json` | 5,000 | CC BY-SA 4.0 ([Yang et al.](https://hotpotqa.github.io/)) | Multi-hop reasoning |
| **PersonaChat** | `personachat_gold.json` | 3,681 | See source ([FAIR](https://huggingface.co/datasets/bavard/personachat_truecased)) | Persona-grounded dialogue |
| **FEVER** | `fever_gold.json` | 6,666 | CC BY-SA 3.0 ([fever.ai](https://fever.ai/)) | Fact verification |
| **MS MARCO** | `msmarco_gold.json` | 10,000 | Research-only ([Microsoft](https://microsoft.github.io/msmarco/)) | Large-scale web QA |
| **MultiWOZ 2.2** | `multiwoz_gold.json` | 3,845 | MIT ([Budzianowski et al.](https://github.com/budzianowski/multiwoz)) | Task-oriented dialogue state |
| **NarrativeQA** | `narrativeqa_gold.json` | 10,557 | Apache 2.0 ([DeepMind](https://github.com/deepmind/narrativeqa)) | Long-narrative comprehension |
| **NaturalQuestions** | `naturalquestions_gold.json` | 2,000 | CC BY-SA 3.0 ([Google](https://ai.google.com/research/NaturalQuestions)) | Real search queries |
| **WebQuestions** | `webquestions_gold.json` | 2,032 | See source ([Berant et al.](https://huggingface.co/datasets/stanfordnlp/web_questions)) | KB factoid QA |
| **Wizard of Wikipedia** | `wizard_gold.json` | 3,939 | CC BY-NC 4.0 mirror ([ParlAI](https://parl.ai/projects/wizard_of_wikipedia/)) | Knowledge-grounded dialogue |
| **Synthetic** | `synthetic_gold.json` | 200 | This repo (Apache 2.0) | Controlled experiments, known ground truth |

> **License courtesy:** using MemTuner with a dataset means accepting that
> dataset's own terms. LoCoMo, MS MARCO, and the Wizard mirror are
> **non-commercial** — do not use results derived from them commercially,
> regardless of MemTuner's Apache 2.0 license.

**Manual preparation (optional — `memtuner study` does this automatically):**
```bash
memtuner prepare-datasets --download --convert       # core 7 datasets
python scripts/prepare_datasets.py --convert --longmemeval-profile small  # full-history LongMemEval S
python scripts/prepare_datasets.py --convert           # includes conflict/update controlled fixture
python scripts/prepare_extended_datasets.py          # extended 7 datasets
```

With `HF_TOKEN` set in `.env`, HuggingFace sources download authenticated;
without it they are attempted anonymously and any failures are logged with
instructions to add the token.

> **Leakage note (LoCoMo):** 57.6% of LoCoMo queries overlap the memory corpus verbatim.
> The benchmark warns about this at startup. Results are valid for model selection and
> engineering comparisons, but should not be reported as unbiased recall estimates in papers
> without a clean evaluation split.

### Coverage boundaries and additions

The bundled suite has strong retrieval, dialogue, temporal, and multi-hop coverage, but it is not sufficient by itself to establish a universal agent-memory recommendation. Add datasets or production traces that cover:

| Missing or weakly represented behavior | Add before making a broad claim |
|---|---|
| Contradictory memories and corrections | Conflicting facts, source authority, and update resolution |
| Personalization | Longitudinal per-user preferences with isolation checks |
| Multi-session agent work | Goals, tool outcomes, retries, and long-running task state |
| Production retrieval | De-identified traces with observed queries, relevance labels, latency, and cost |

Custom additions should include a documented license, deterministic conversion to Gold JSON, query-to-memory provenance, a leakage check, and an untouched final-test split. This prevents a larger dataset count from becoming superficial coverage.

---

## Mathematical Foundations

### Decay functions

Four policies implemented in `benchmark/memory/long_term/base_store.py`.
All apply an **archival floor** (0.65) for memories older than 90 days — without it, long-lived gold memories collapse to near-zero and become unretrievable.

| Policy | Formula | Half-life (λ=0.01) |
|--------|---------|-------------------|
| **Exponential** | `f(t) = e^{−λt}` | 69 days |
| **Linear** | `f(t) = max(0, 1 − λt)` | 50 days |
| **Logarithmic** | `f(t) = 1 / (1 + λt)` | 100 days |
| **Tiered** | `1 (t≤7);  e^{−λ(t−7)} (7<t<90);  1 (t≥90)` | — |

With archival floor: `f(t) = max(0.65, f_raw(t))  for t ≥ 90`

Lambda sweep: `{0.001, 0.005, 0.01, 0.02, 0.05, 0.10}`
Corresponding exponential half-lives: 693, 139, 69, 35, 14, 7 days

### Composite score

```
C = recall_gate × (0.40 × Recall@K  +  0.25 × Precision@K  +  0.20 × MRR  +  0.15 × TemporalAccuracy)

recall_gate = 0  if Recall@K < 0.01
            = 1  otherwise
```

Weights: Recall (40%) is the primary objective. Precision (25%) penalises noisy results. MRR (20%) rewards correct top-1. Temporal accuracy (15%) rewards correct time-window retrieval (zero-weighted when not applicable).

> **Scope:** the composite is MemTuner's *internal tuning objective* for ranking configurations. Phase 4's decay early-stop decisions use Recall@K against a no-decay baseline, not this composite. Neither measure is comparable to answer-quality results from other memory systems; for answer-quality numbers, run with the [LLM judge](#llm-judge-configuration) enabled.

### Hybrid strategy — Reciprocal Rank Fusion

```
score_RRF(d) = w_BM25 / (60 + rank_BM25(d))  +  w_embed / (60 + rank_embed(d))
```

`k=60` (Cormack et al. 2009 standard constant). `w_BM25` swept over `{0.2, 0.5, 0.8}`. Documents in both ranked lists receive additive contributions — the key advantage over score-based fusion.

### Bootstrap confidence intervals

```
For each group g with n observations:
  1. Resample with replacement B=1000 times → compute mean each time
  2. 95% CI = (2.5th percentile, 97.5th percentile) of bootstrap means
  3. Two groups are significantly different if their CIs do not overlap
```

Standard non-parametric percentile bootstrap (Sakai 2006, Voorhees 2001).

### Early stopping (Phase 4 — decay sweep)

Phase 4 compares each decay policy's best broad-sweep Recall@K with its
no-decay baseline and skips the fine zoom when decay does not improve recall.
For embedding/hybrid strategies, an optional fast check first tests the
strongest decay value; a gain of no more than one percentage point skips that
policy's remaining broad sweep. `--early-stop-patience` controls how many
consecutive policies without a recall improvement stop checking later
policies. BM25-based broad sweeps are scheduled together, so patience does not
reduce their already-scheduled broad-sweep cells. The amount of work skipped
depends on the strategy and observed results; no fixed savings are guaranteed.

---

## Results

### Stage B — local native-stack validation (2026-12-19)

This run evaluated the frozen native configuration on a 20% temporal holdout.
All six dataset/seed cells completed successfully. These are preliminary local
measurements of one configuration, not results from a complete five-phase
tuning run or a quality pass/fail test.

| Dataset profile | Successful cells | Held-out queries per cell | Recall@10 | Precision@10 | MRR | NDCG | LLM judge score¹ | Judge coverage | Composite² |
|-----------------|-------------------|---------------------------|-----------|--------------|-----|------|------------------|----------------|------------|
| LoCoMo (`locomo10.json`) | 3/3 | 1,229 | 0.3246 | 0.0437 | 0.2024 | 0.2177 | 0.5087 | 951/1,229 | 0.2062 |
| LongMemEval Oracle (`longmemeval_oracle_gold.json`) | 3/3 | 94 | 0.3354 | 0.6000 | 0.7264 | 0.6064 | 0.4574 | 94/94 | 0.5794 |

**Configuration and environment:** native full-memory stack; hybrid retrieval
with `BAAI/bge-base-en-v1.5` (sentence-transformers), BM25 weight 0.20,
top-K 10, no reranker, and no decay. The local Hugging Face judge was
`nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16`; generation/judge token limits were
128/16. Stage A's separate synthetic judge calibration passed 20/20 cases.
The run used Windows 11, Python 3.12.10, and an NVIDIA RTX PRO 3000 Blackwell
Laptop GPU. The exact cached BGE model revision was not recorded.

¹ The judge score is the mean 1–5 judge rating divided by 5 (normalized
0.2–1.0); it is not a percentage of answers judged correct. The LoCoMo holdout
contained 278 queries without a gold answer, so they were not judge-scored.
² Composite is MemTuner's internal retrieval score; it is not a
cross-system comparison metric.

**Interpretation limits:** all three seed-labeled native runs produced
identical retrieval and judge metrics. In this native path the seed labels do
not create independent samples, so these results do not support seed-based
confidence intervals or variability claims. LongMemEval here is the 94-query
Oracle profile, not the full-haystack profile specified for the arena report.
Its seed-42 p99 latency was 12,234 ms, while seeds 123 and 456 reported 63 ms;
with 94 observations, nearest-rank p99 is the maximum. No per-query latency
trace was saved to identify the outlier.

Treat these numbers as **preliminary**, not publication-ready under
[`docs/ARENA_PLAN.md`](docs/ARENA_PLAN.md): that protocol calls for at least
10 baseline seeds, a second-judge agreement check, a human spot-check, and
traceable raw per-query judge outputs. The local run reports are under
`data/output/stage_b_nemotron_hf_20261218_venv_utf8/` (LoCoMo run
`aae58ff88432`; LongMemEval run `7257cbbc098e`).

### Existing multi-phase tuning run — LoCoMo (10 conversations, 1,977 queries, 5,879 memories)

> Measured on Apple Silicon MPS. Phase 5 CrossEncoder cells require CUDA and were skipped on this machine.

> [!IMPORTANT]
> **These tables predate the current evaluation protocol and do not reproduce
> with today's default command.** They score **all 1,977 queries with no
> holdout**, under the pre-leakage-fix protocol and a pinned 50-day window.
>
> The current default (`--mode full` on `locomo10.json`) instead scores
> **1,229 validation queries** after a 20% holdout, follows the dataset's
> natural 722-day span, and reports the query/corpus overlap the leakage
> checker now detects (28.6% on this dataset). A verification run on
> 2026-12-28 measured **BM25 episodic Recall@10 = 0.270** where the Phase 1
> table below reports 53.1%, and **all-MiniLM-L6-v2 = 0.302** against 57.7%.
>
> As the [`--workload` note](#run-options) warns, different evaluation
> windows and query subsets are **not comparable**. Treat the numbers below as
> a historical record of relative phase-over-phase movement, not as the output
> you should expect from a fresh run. The dated
> [Stage B](#stage-b--local-native-stack-validation-2026-12-19) results are the
> current-protocol reference point.

#### Phase 1 — Baselines

| Strategy | Recall@10 | MRR | Notes |
|----------|-----------|-----|-------|
| **BM25** | **53.1%** | **0.396** | Episodic memory |
| Recency | 7.5% | 0.024 | Lower bound — K most recent |

#### Phase 2 — Embedding models (episodic, direct GPU)

| Model | Params | Recall@10 | Latency P50 | vs BM25 |
|-------|--------|-----------|-------------|---------|
| all-MiniLM-L6-v2 | 22M | 57.7% | ~7 ms | +4.6pp |
| Qwen3-Embedding-0.6B | 0.6B | 59.0% | ~10 ms | +5.9pp |
| google/embeddinggemma-300m | 300M | 56.6% | ~11 ms | +3.5pp |
| BAAI/bge-m3 | 570M | 52.7% | ~10 ms | −0.4pp |
| **BAAI/bge-base-en-v1.5** | **110M** | **65.7%** | **~9 ms** | **+12.6pp** ✓ winner |

#### Phase 3 — Hybrid weight sweep (episodic, bge-base-en-v1.5)

| BM25 Weight | Recall@10 | MRR | Notes |
|-------------|-----------|-----|-------|
| 0.0 (pure semantic) | 65.7% | 0.293 | Phase 2 baseline |
| 0.2 | 69.5% | 0.396 | |
| **0.35** | **71.5%** | **0.429** | ✓ winner |
| 0.4 | 71.0% | 0.434 | |
| 0.5 | 67.8% | 0.431 | |
| 1.0 (pure BM25) | 53.1% | 0.299 | Phase 1 baseline |

#### Phase 4 — Temporal decay sweep (episodic, hybrid bge-base bm25w=0.35)


| Policy | Best λ | Recall@10 | MRR | vs no-decay |
|--------|--------|-----------|-----|-------------|
| No decay | — | ~71.5% | ~0.429 | baseline |
| Tiered | ~0.0017 | ~67.9% | **~0.493** | −3.6pp recall, **+6.4pp MRR** |
| Exponential | — | ~67.8% | ~0.489 | No improvement in recall |
| Logarithmic | — | ~67.7% | ~0.487 | No improvement in recall |

Decay trades recall breadth for ranking quality. Tiered policy improves MRR significantly (better top-1 ranking) while slightly reducing raw recall.

#### Two operating points

| Objective | Configuration | Recall@10 | MRR |
|-----------|--------------|-----------|-----|
| **Max recall** | BGE-base + hybrid + bm25w=0.35 + no decay | **71.5%** | 0.429 |
| **Max ranking quality** | BGE-base + hybrid + bm25w=0.35 + tiered decay λ≈0.0017 | ~67.9% | **~0.493** |

> Results vary by dataset. Always check the per-dataset section of the generated report — the best strategy and BM25 weight differ significantly across LoCoMo, LongMemEval, SQuAD, and CoQA.

---

## Statistical Analysis

### Metrics reference

| Metric | Formula | What it measures |
|--------|---------|-----------------|
| **Recall@K** | `\|retrieved ∩ gold\| / \|gold\|` | Coverage of gold evidence |
| **Precision@K** | `\|retrieved ∩ gold\| / K` | Fraction of results that are relevant |
| **F1** | `2PR / (P+R)` | Harmonic mean |
| **MRR** | `1 / rank_of_first_relevant` | Is the top result correct? |
| **NDCG@K** | `DCG / IDCG` (log₂) | Position-discounted ranking quality |
| **Precision@1** | Precision at rank 1 | Critical for single-result systems |
| **Contamination** | FP / total retrieved | Noise ratio |
| **Composite** | `0.40R + 0.25P + 0.20MRR + 0.15T` | Single ranking score for tuning (MemTuner-internal, not cross-system comparable) |
| **Judge score** | LLM-judged answer correctness (`--judge-model`) | Answer quality — the metric to use when comparing against other memory systems |
| **Latency P50/P90/P99** | ms | Typical and tail query latency |

Evaluation K defaults to 10. Override: `BENCHMARK_RECALL_K=5 python scripts/study_runner.py ...`

### Statistical significance

Run with multiple seeds to get bootstrap CIs:

```bash
python scripts/study_runner.py --mode full --seeds 42 123 456
```

Illustrative output (values and N vary with the run):
```
  STATISTICAL SIGNIFICANCE (95% Bootstrap CI, Recall@K):
    Strategy               Mean    95% CI              Std     N  Sig
    ────────────────────────────────────────────────────────────────
    embeddings             0.6657  [0.6527, 0.6780]  0.0312  30  ★
    bm25                   0.5258  [0.5138, 0.5341]  0.0218  30  ★
    recency                0.1805  [0.1663, 0.1943]  0.0431  30
    ★ = CIs do not overlap (p < 0.05 approx.)
```

The report flags intervals with fewer than 10 observations as unreliable. For
publication, follow the applicable study protocol and report the actual sample
counts; a seed count is not itself the bootstrap sample size.

---

## Local GPU Full-Study Profile

For OpenAI-compatible local services, use `configs/study_local_gpu.yaml`. It
uses BGE-M3 API embeddings, the BGE reranker API, and Qwen for answer generation
and judging;
the study runner auto-discovers all available datasets when `--gold-dataset`
is omitted. Keep credentials in environment variables, not in the profile:

```bash
export BENCHMARK_OPENAI_BASE_URL=http://127.0.0.1:18181/v1
export OPENAI_API_KEY=<embedding-service-key>
export BENCHMARK_OLLAMA_BASE_URL=http://127.0.0.1:18182
export BENCHMARK_OLLAMA_API_KEY=<reranker-service-key>
export BENCHMARK_RERANKER_API_PROVIDER_ORDER=ollama
export BENCHMARK_LLM_BASE_URL=http://127.0.0.1:18180/v1
export BENCHMARK_LLM_API_KEY=<generation-service-key>
export BENCHMARK_LLM_MODEL=qwen2.5-3b-instruct-awq
export BENCHMARK_JUDGE_BASE_URL=http://127.0.0.1:18180/v1
export BENCHMARK_JUDGE_API_KEY=<judge-service-key>
export BENCHMARK_JUDGE_MODEL=qwen2.5-3b-instruct-awq

python scripts/study_runner.py --mode full --workers 4 \
  --study-config configs/study_local_gpu.yaml
```

This runs all five study phases for all auto-discovered datasets. The worker
limit keeps concurrent requests bounded while the GPU services are shared.

---

## LLM Judge Configuration

The LLM judge runs the full pipeline — retrieve → generate an answer from the retrieved memories → judge it against the gold answer — instead of stopping at retrieval ID matching. **Enable it whenever you want to make claims about answer quality.** Recall@K only says the right memory appeared somewhere in the top K; it is the *ceiling* for a downstream answer stage, not an accuracy. Published memory-system results (Mem0 and Zep on LoCoMo / LongMemEval, MemGPT/Letta on DMR) are LLM-judged answer accuracy, so judge scores are the only MemTuner numbers you can meaningfully put next to theirs — and even then, match their dataset profile and protocol before comparing.

It works with **any OpenAI-compatible endpoint** — Ollama, OpenAI API, Anthropic (via proxy), or local vLLM.

```bash
# Option 1: Local Ollama (recommended for reproducibility)
ollama pull nemotron-3-nano    # ~2.7 GB Q4
python scripts/study_runner.py --mode full \
  --ollama-url http://localhost:11434/v1 \
  --judge-model nemotron-3-nano:4b

# Option 2: OpenAI API
BENCHMARK_JUDGE_BASE_URL=https://api.openai.com/v1
BENCHMARK_JUDGE_API_KEY=sk-your-key
BENCHMARK_JUDGE_MODEL=gpt-4o-mini
python scripts/study_runner.py --mode full

# Option 3: Any OpenAI-compatible server (vLLM, LM Studio, etc.)
BENCHMARK_JUDGE_BASE_URL=http://localhost:8000/v1
BENCHMARK_JUDGE_MODEL=your-model-name
python scripts/study_runner.py --mode full
```

When enabled, each query produces an additional `llm_judge_score` (0–1) alongside `recall_at_k`.
This closes the gap between "did we find the right memory IDs?" and "did those memories produce the right answer?"

---

## Simulation Figures

Generate publication-quality mathematical figures for papers:

```bash
python -m benchmark.reporting.simulation_plots --output docs/figures/
```

| Figure | Content |
|--------|---------|
| `fig1_decay_curves.png` | All 4 decay policies × 5 λ values over 300 days |
| `fig2_composite_sensitivity.png` | One-at-a-time weight sensitivity + recall vs composite |
| `fig3_hybrid_fusion.png` | RRF contribution curves + hybrid score vs BM25 weight |
| `fig4_lambda_phase_space.png` | 2D (λ, t) phase space contour plot (MATLAB-equivalent) |

---

## Architecture

### Module layout

```mermaid
graph TD
    CLI["benchmark CLI\nmemtuner study / doctor / analyze"]
    SR["study_runner.py\nmain entry point"]

    CLI --> SR

    subgraph WORKLOAD["workload/"]
        SE["StudyExpander\ngenerate cells per phase"]
        SS["StudyScheduler\nrun cells in parallel threads"]
        SA["StudyAggregator\nrank · CI · significance"]
        SREP["StudyReporter\nwrite CSV · JSON · PNG"]
    end

    subgraph GOLD["gold/"]
        ORC["GoldOracle\nload + validate dataset"]
        ADP["Adapters\nLoCoMo · LongMemEval\nSQuAD · CoQA · Synthetic"]
        LC["LeakageChecker\nquery-corpus overlap"]
    end

    subgraph MEMORY["memory/"]
        STORES["Stores\nEpisodic · Semantic\nPreference · Entity"]
        STRATS["Strategies\nBM25 · Embeddings\nHybrid-RRF · Recency\nCrossEncoder"]
        DECAY["Decay Policies\nexp · log · linear · tiered"]
    end

    subgraph RESOURCES["resources/"]
        HW["hw_probe.py\nGPU · CPU · VRAM"]
    end

    subgraph EVAL["evaluation/"]
        MET["Recall@K · Precision\nMRR · NDCG · F1\nTemporal · Bootstrap CI"]
    end

    subgraph JUDGE["judge/"]
        LLM["LLM-as-Judge\nOllama / OpenAI-compat"]
    end

    SR --> WORKLOAD
    WORKLOAD --> GOLD
    WORKLOAD --> MEMORY
    WORKLOAD --> RESOURCES
    MEMORY --> EVAL
    EVAL --> LLM
```

---

### Execution flow

```mermaid
flowchart TD
    START([memtuner study]) --> PRE

    subgraph PRE["Startup"]
        DL["scripts/prepare_datasets.py\ndownload + convert"]
        HWP["hw_probe.py\ndetect GPU · CPU · VRAM"]
        LEAK["LeakageChecker\nwarn if query∩corpus overlap"]
    end

    PRE --> LOOP

    subgraph LOOP["For each dataset (sequential)"]
        PF["Preflight\nvalidate gold JSON"]
        MT["detect memory types\nonly benchmark types that exist"]

        subgraph PHASES["Five adaptive phases"]
            direction LR
            PH1["Phase 1\nBM25 + Recency\nThreadPool"]
            PH2["Phase 2\nEmbedding sweep\nin-process GPU"]
            PH3["Phase 3\nHybrid weight\nin-process GPU"]
            PH4["Phase 4\nDecay × lambda\nin-process GPU"]
            PH5["Phase 5\nReranker\nin-process CUDA"]

            PH1 -->|best strategy| PH2
            PH2 -->|best embed| PH3
            PH3 -->|best bm25_weight| PH4
            PH4 -->|best policy| PH5
        end

        CKPT["progress_run_id.csv\nappend after every cell"]

        PF --> MT --> PHASES --> CKPT
    end

    LOOP --> AGG

    subgraph AGG["Aggregation"]
        RANK["StudyAggregator\nrank by strategy · embed · reranker · decay"]
        CI["bootstrap_ci()\n95% CI per group · significance flags"]
        RECS["per-dataset recommendations\nbest config per objective"]
    end

    AGG --> OUT

    subgraph OUT["Output  data/output/study_id/"]
        CSV["study_grid.csv\none row per cell"]
        JSON["study_summary.json\nrankings + CIs"]
        TXT["study_report.txt\nhuman-readable tables"]
        LB["benchmark_results/leaderboards.json\nupdated after every run"]
    end
```

---

### Single-cell execution (inside each phase)

```mermaid
sequenceDiagram
    participant SS as StudyScheduler
    participant W as Cell Worker
    participant GO as GoldOracle
    participant MS as MemoryStore
    participant RS as RetrievalStrategy
    participant EV as Evaluator
    participant CK as CellCheckpointer

    SS->>W: _run_study_cell_worker(cell_dict)
    W->>GO: load_dataset(gold_path) [cached]
    W->>MS: index_memories(memory_events)
    Note over MS: encode batch on GPU\ncache embedding index
    loop For each query in horizon
        W->>RS: retrieve(query, top_k=10)
        Note over RS: BM25 / embed / hybrid / rerank
        RS-->>W: [(memory_id, score), ...]
        W->>EV: evaluate(retrieved, gold_ids)
        EV-->>W: recall · precision · mrr · ndcg
    end
    W-->>SS: StudyRunResult
    SS->>CK: on_cell_done() → append CSV row
```

---

### Data flow — input to output

```mermaid
flowchart LR
    subgraph IN["data/input/"]
        LCM["locomo10.json\n5,879 memories\n1,977 queries"]
        LME["longmemeval_oracle_gold.json\n10,288 memories · 470 queries"]
        SQ["squad_gold.json\n11,873 queries"]
        CQ["coqa_gold.json\n7,983 queries"]
    end

    subgraph PROC["benchmark core"]
        ADC["Dataset Adapter\ngold schema"]
        SCH["StudyScheduler\nphase cells × memory types"]
        CPU2["BM25 · Recency\nThread pool"]
        GPU["Embeddings · Hybrid\nDecay · Reranker\nIn-process GPU"]
        METRIC["Evaluator\nRecall@K · MRR · NDCG"]
    end

    subgraph OUT["data/output/study_id/"]
        PROG["progress_id.csv\nlive checkpoint"]
        GRID["study_grid.csv\nfull results table"]
        SUM["study_summary.json"]
        REP["study_report.txt"]
    end

    LB["benchmark_results/\nleaderboards.json"]

    IN --> ADC --> SCH
    SCH --> CPU2 --> METRIC
    SCH --> GPU --> METRIC
    METRIC --> PROG
    METRIC --> GRID
    GRID --> SUM
    GRID --> REP
    GRID --> LB
```

---

### Package structure

```mermaid
graph LR
    subgraph PKG["benchmark/"]
        APP["application/\nBenchmarkComposer"]
        CLI2["cli/\nClick commands\nstudy · doctor · analyze · sweep"]
        CFG["config/\nPydantic schema"]
        EVL["evaluation/\nmetrics · leakage · ranking"]
        FAC["factory/\nregistry · DI"]
        GLD["gold/\nadapters · oracle · schema"]
        JDG["judge/\nLLM-as-judge"]
        MEM["memory/\nstores · strategies · policies"]
        ORC2["orchestrator/\nBenchmarkRunner"]
        RPT["reporting/\nCSV · JSON · visualizer"]
        RES["resources/\nhw_probe"]
        WKL["workload/\nexpander · scheduler\naggregator · reporter"]
    end

    APP --- CLI2
    APP --- CFG
    APP --- FAC
    APP --- GLD
    APP --- MEM
    APP --- ORC2
    ORC2 --- EVL
    ORC2 --- JDG
    WKL --- APP
    WKL --- RPT
    WKL --- RES
```

---

### Performance optimisations

| Optimisation | Where | Effect |
|---|---|---|
| Incremental embedding index | `EmbeddingsStrategy` | Each memory encoded once per cell, not per day |
| Query prewarm | `EmbeddingsStrategy` | All queries batch-encoded in one GPU call |
| Two-stage reranking | `LLMRerankStrategy` | BM25 full corpus (`reranker_top_n=0`, default) → CrossEncoder; set a positive value to cap candidates |
| Embedding-index cache | `_INDEX_CACHE` (1 GiB byte budget, 128-entry hard cap) | Same corpus+model → reuse encoded index; retained capacity varies with matrix size |
| CrossEncoder cache | `_CE_MODEL_CACHE` | Reranker loaded once, reused across Phase 5 cells |
| BM25 corpus cache | `_BM25_CORPUS_CACHE` | Tokenize corpus once per unique corpus |
| Exact dense index (faiss) | `EmbeddingsStrategy` | Uses `IndexFlatIP` for corpora ≥ 10K memories when FAISS is installed; exact search, not approximate nearest-neighbor search |
| BM25 punctuation stripping | `BM25Strategy`, `BM25LStrategy` | Compiled regex removes attached punct before tokenizing — "memory." and "memory" match |
| User mask cache | `BM25Strategy`, `EmbeddingsStrategy` | Boolean mask built once per (user, corpus); reused for all 1,977 queries |
| Gold oracle O(1) lookups | `GoldOracle` | Pre-built `{(day, query): result}` index; eliminates O(N) scan per query call |
| NDCG IDCG table | `NDCGEvaluator` | Precomputed at init; O(1) per query vs O(K) log2 calls |
| Vectorized bootstrap CI | `StudyAggregator` | Uses NumPy vectorized resampling instead of per-sample Python RNG loops |
| Heap-based top-k fusion | `HybridStrategy` | `heapq.nlargest` O(M log K) vs `sorted` O(M log M) for RRF |
| Dataset parse cache | `GoldOracle` | 2.7 MB JSON parsed once per phase, shared across cells |
| Thread pool (BM25/Recency) | `StudyScheduler` | Up to `cpu_count-1` true-parallel workers via threads |
| Hard worker cap | `StudyScheduler` | `min(requested, cpu_count-1, n_parallel_cells)` — no idle threads |
| OMP/MKL thread cap | startup env | GPU kernel threads not starved by numpy/blas threads |
| Checkpoint file handle | `CellCheckpointer` | Keeps the file open across cell writes and flushes progress incrementally |

### Scale limits

Dense retrieval is exact: below the configured threshold it uses NumPy matrix operations; when FAISS is installed and the corpus reaches 10,000 memories it uses `IndexFlatIP`, which is also exact. Both approaches scan the indexed vectors, so runtime and memory use depend on corpus size, embedding dimensions, selected model, device, and cache state. There is no universal supported corpus-size cutoff.

As a rough planning estimate, a single float32 embedding matrix uses approximately $4ND$ bytes for $N$ memories and $D$ embedding dimensions, before model weights, temporary arrays, indexes, or cache entries. Measure a representative workload on the target machine and monitor the report's resource metrics.

**Exact dense index (FAISS)** is available as an optional dependency:
```bash
pip install ".[ann]"   # installs faiss-cpu
```
- Threshold: corpora ≥ 10,000 memories use `faiss.IndexFlatIP` when FAISS is installed. The index performs exact cosine search on normalized vectors; performance depends on hardware and corpus shape.
- Corpora < 10,000 use numpy directly (faster for small N due to no index-build overhead)
- Uses NumPy when FAISS is unavailable; run `memtuner doctor` to check optional dependency availability

**Tips for large corpora:**
- Use `--workload low_qpd` to reduce evaluation horizon and query count.
- Use `--skip-models` to exclude large embedding models (bge-m3, Qwen3-4B) on memory-constrained machines.
- The RAM guard in `EmbeddingsStrategy` warns before attempting an allocation that would OOM the process.

Study duration and cell count vary with the dataset, selected phases, available models, hardware, and cache state. Use `memtuner doctor` for a machine-specific estimate and the completed study report for measured duration/resource data; do not treat timings from a different setup as a guarantee.

---

## Documentation

Deeper reference material lives in [docs/](docs/) — see
**[docs/README.md](docs/README.md)** for the full index, including the
configuration, dataset-profiler, arena, and hardware-checklist guides not
listed below. Agents should start with [AGENTS.md](AGENTS.md) and use
[CLAUDE.md](CLAUDE.md) for additional project-specific invariants.

| Document | Contents |
|---|---|
| [architecture.md](docs/architecture.md) | Full technical architecture — module map, data flow, design decisions |
| [RUNBOOK.md](docs/RUNBOOK.md) | Current study workflow — setup, preflight, execution, and result interpretation |
| [METRIC_DEFINITIONS.md](docs/METRIC_DEFINITIONS.md) | Formal definition of every reported metric |
| [api_reference.md](docs/api_reference.md) | Public API reference for the key classes |
| [EVALUATION_PROTOCOL.md](docs/EVALUATION_PROTOCOL.md) | Reproducibility and fairness protocol for runs |
| [EXPERIMENT_GUIDELINES.md](docs/EXPERIMENT_GUIDELINES.md) | How to design, run, review, and archive experiments |
| [CUSTOM_DATA.md](docs/CUSTOM_DATA.md) | Bringing your own dataset (gold format + adapters) |
| [DECAY_CONFIGURATION_GUIDE.md](docs/DECAY_CONFIGURATION_GUIDE.md) | Tuning temporal decay policies |
| [ARTIFACT_SCHEMA.md](docs/ARTIFACT_SCHEMA.md) | Structured artifacts emitted by `memtuner analyze`; study outputs are summarized in the runbook |

---

## Development

### Setup

```bash
pip install -e ".[dev]"
pip install pre-commit
pre-commit install
```

### Running tests

```bash
# All tests
python -m pytest tests/ -q

# Unit tests only (fast, no I/O)
python -m pytest tests/ -m unit -q

# Integration tests
python -m pytest tests/ -m integration -q

# Math correctness tests specifically
python -m pytest tests/unit/test_math_correctness.py -v
```

The math test suite (`tests/unit/test_math_correctness.py`) covers:
- All four decay formula implementations with boundary conditions
- Composite score formula, recall gate, and weight correctness
- Recency strategy ordering and score properties
- Bootstrap CI mean fidelity, CI containment, and width vs variance
- RRF fusion with k=60, pure-BM25 and pure-embed degenerate cases

### Adding a new retrieval strategy

1. Create `benchmark/memory/strategies/my_strategy.py` implementing `RetrievalStrategy`
2. Register in `benchmark/factory/bootstrap.py`
3. Add to `EMBEDDING_MODELS_LOCAL` or `EMBEDDING_MODELS_OLLAMA` in `study_matrix.py`
4. Add math tests in `tests/unit/test_math_correctness.py`

### Adding a new dataset adapter

1. Create `benchmark/gold/adapters/my_adapter.py` implementing `DatasetAdapter`
2. Ensure gold memory IDs match between `memory_events` and `queries.expected.memory_ids`
3. Ensure `query.day >= injection_day(gold_memory)` for all queries (temporal validity)

---

## Contributing

Contributions are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md) for the full guide — it covers dev setup, test commands, how to add a new dataset adapter or retrieval strategy, and the PR checklist. Please follow the [Code of Conduct](CODE_OF_CONDUCT.md). Report security issues privately as described in [SECURITY.md](SECURITY.md).

Quick start:
```bash
git clone https://github.com/karangehlod/memtuner.git
cd memtuner
pip install -e ".[dev]"
python -m pytest tests/unit/test_math_correctness.py -v   # math tests must pass
```

Please open an issue (or GitHub Discussion for questions) before starting large changes.

---

## Citation

If you use this benchmark in your research, please cite:

```bibtex
@software{memtuner_2026,
  title   = {MemTuner: Adaptive Benchmarking and Configuration Tuning
             for AI Agent Memory Retrieval Systems},
  author  = {Gehlod, Karan},
  year    = {2026},
  url     = {https://github.com/karangehlod/memtuner},
  note    = {Five-phase adaptive sweep: BM25 baseline, embedding model
             comparison, hybrid weight sweep, reranker comparison,
             decay policy sweep with early stopping}
}
```

---

## Troubleshooting

**Check which GPU backend was detected:**
```bash
BENCHMARK_HW_DEBUG=1 python -c "import benchmark.resources.hw_probe"
# Shows: device=cuda|mps|cpu  VRAM=...MB  batch(384)=...  workers=...
```

**`device=cpu` on Windows/Linux with NVIDIA GPU**
```powershell
pip uninstall torch torchvision torchaudio -y
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
python -c "import torch; print(torch.cuda.is_available())"  # must print True
```

**`device=cpu` on macOS Apple Silicon**
```bash
pip install --upgrade torch  # MPS included in standard PyTorch ≥ 2.0
python -c "import torch; print(torch.backends.mps.is_available())"  # must print True
```

**`CUDA out of memory` during encoding**
Batch size auto-halves and retries. If it keeps failing:
```bash
BENCHMARK_RERANKER_BATCH_SIZE=64 python scripts/study_runner.py ...
```

**`squad_gold.json` all cells fail / `[skip] cannot load dataset`**
The file is empty from a failed prior conversion. Delete and re-run:
```powershell
del data\squad_gold.json
python scripts/study_runner.py --mode full
```

**Models still showing as `ollama_embeddings` after code update**
Stale `.pyc` bytecode. Cleared automatically on startup. Force-clear manually:
```powershell
Get-ChildItem -Recurse -Filter "*.pyc" benchmark/ | Remove-Item
```

**Phase 4 ran more decay cells than expected**
Early stopping is conditional: fine zoom is skipped when a policy does not
beat its no-decay Recall@K baseline, and the GPU-strategy fast check can skip a
policy's broad sweep when its strongest decay setting gains no more than one
percentage point. BM25-based broad cells are scheduled together. Check the
`[phase4-fast]` and `[early-stop]` messages; adjust `--early-stop-patience` only
if a different stopping tradeoff is intended.

**`sentence-transformers` crash (SIGSEGV / exit 139)**
On macOS ARM + Python 3.13, spawned subprocesses crash on CUDA init. Fixed: embedding cells run in-process. BM25/recency cells run in the thread pool unaffected.

**Phase 5 CrossEncoder rerankers skipped / `require CUDA` warning**
CrossEncoder `predict()` hangs indefinitely on MPS (Apple Silicon) and CPU on macOS ARM.
This is a known PyTorch/sentence-transformers limitation. Phase 5 automatically removes
`bge-reranker-base` and `ms-marco-MiniLM-L6-v2` on non-CUDA machines and runs only the
`none` reranker baseline. Run Phase 5 on a machine with an NVIDIA GPU to get reranker results.

**Workers showing higher than expected**
Default is `cpu_count - 1` (all cores except one for the OS). The banner shows
`N / M cores` where N is the effective count after capping. Passing `--workers 20`
on a 10-core machine silently caps to 9.

---

## License

Apache License 2.0 — see [LICENSE](LICENSE) and [NOTICE](NOTICE).

Apache 2.0 allows broad commercial use and grants contributors' patent rights;
redistributed modified files must indicate that changes were made, and the
attribution notices in [NOTICE](NOTICE) must be preserved.

**Datasets are not covered by this license.** Each benchmark dataset is
downloaded from its original source at run time and remains under its own
license (see [Datasets](#datasets) and [NOTICE](NOTICE)); datasets marked
non-commercial may not be used commercially regardless of MemTuner's license.
