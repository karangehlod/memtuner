"""Comprehensive Study Runner — LoCoMo (and other datasets) memory benchmark.

Runs a structured study across five phases, each isolating one dimension:

  Phase 1 — BM25 baseline (no embedding model required)
  Phase 2 — Semantic embedding model comparison (local + Ollama)
  Phase 3 — Hybrid BM25 weight sweep (keyword vs semantic balance)
  Phase 4 — Decay × lambda sweep on the winning strategy
  Phase 5 — Reranker comparison (cross-encoder models)

After each phase the study uses the best result to seed the next phase,
so later phases automatically build on the winner of the prior phase.

Usage:
    python scripts/study_runner.py --gold-dataset data/input/locomo10.json
    python scripts/study_runner.py --gold-dataset data/input/locomo10.json --phases 1 2 3
    python scripts/study_runner.py --gold-dataset data/input/locomo10.json --mode quick
    python scripts/study_runner.py --gold-dataset data/input/locomo10.json --mode full \\
        --ollama-url http://localhost:11434/v1

Outputs (inside --output-dir):
    study_<run_id>/
        study_*_summary.json      — machine-readable full summary + recommendations
        study_*_grid.csv          — flat table, one row per cell
        study_*_report.txt        — human-readable ranked report
        phase1_bm25_baseline.png
        phase2_embedding_comparison.png
        phase3_hybrid_weight.png
        phase4_decay_heatmap.png
        phase5_reranker_comparison.png
        phase6_per_dataset.png     — merged multi-dataset runs only
        phase7_leaderboard.png
        study_report.png           — all panels combined
        (+ noise_quality, efficiency, resource_usage, recall_k_variation,
           ci_comparison, parameter_sensitivity, decay_curves,
           phase_progression, composite_breakdown; merged runs also get
           cross_dataset_heatmap.png and narrative_report.txt)
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import uuid
from collections.abc import Mapping, Sequence
from hashlib import sha256
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    from benchmark.gold.schema import GoldDataset, GoldQuery
    from benchmark.workload.study_aggregator import ConfigurationSelection, StudyAggregator
    from benchmark.workload.study_matrix import StudyCell, StudyExpander
    from benchmark.workload.study_scheduler import StudyRunResult, StudyScheduler

MIN_SCORED_QUERIES = 30

# Ensure the project root (parent of scripts/) is on sys.path so that
# `import benchmark` works whether this script is run from the project root,
# from within scripts/, or via `memtuner study`.
_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

# Invalidate stale .pyc bytecode for the benchmark package on every run.
# On Windows, copying files (e.g. via zip extract) preserves the source mtime
# but not the pyc mtime, so Python may silently run old bytecode that doesn't
# reflect recent source changes (e.g. EMBEDDING_MODELS_OLLAMA = []).
def _purge_pycache(root: str) -> None:
    import contextlib
    import glob
    import os as _os
    for pyc in glob.glob(f"{root}/**/__pycache__/*.pyc", recursive=True):
        with contextlib.suppress(OSError):
            _os.remove(pyc)

_purge_pycache(str(Path(_PROJECT_ROOT) / "benchmark"))

# ── CPU thread cap ──────────────────────────────────────────────────────────
# HuggingFace tokenizers and numpy/OpenBLAS use ALL cores by default, pinning
# CPU at 100% even when the GPU is doing the heavy work.  Cap each library at
# half of available cores so Ollama and the OS retain breathing room.
# Must happen before any torch / sentence-transformers / numpy import.
_cpu_cores = os.cpu_count() or 4
_thread_cap = str(max(1, _cpu_cores // 2))
os.environ.setdefault("OMP_NUM_THREADS", _thread_cap)
os.environ.setdefault("MKL_NUM_THREADS", _thread_cap)
os.environ.setdefault("OPENBLAS_NUM_THREADS", _thread_cap)
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")  # disables HF tokenizer fork warning + excess threads

# ── HuggingFace Hub retry-noise suppression ──────────────────────────────────
# After loading a model from cache, sentence-transformers probes huggingface.co
# for optional config files (adapter_config.json, preprocessor_config.json,
# video_preprocessor_config.json, …). Each probe retries 5× with exponential
# backoff. On machines without direct HTTPS access, or with self-signed
# corporate proxies (SSL: CERTIFICATE_VERIFY_FAILED), these retries fill the
# terminal with hundreds of red lines that have zero functional impact —
# models load correctly from cache regardless.
#
# Fix: suppress the retry-WARNING level at the logging layer unconditionally.
# This does NOT block actual model downloads or first-time cache population.
# HF_TOKEN controls auth; verbosity is a separate concern.
import logging as _logging

_logging.getLogger("huggingface_hub.utils._http").setLevel(_logging.ERROR)
_logging.getLogger("huggingface_hub.file_download").setLevel(_logging.ERROR)
_logging.getLogger("huggingface_hub.utils._cache_manager").setLevel(_logging.ERROR)
_logging.getLogger("filelock").setLevel(_logging.ERROR)
os.environ.setdefault("HF_HUB_VERBOSITY", "error")
# Fix SSL certificate verification on macOS where Python's bundled certs may
# not include the intermediate CA used by HuggingFace's CDN.
try:
    import certifi as _certifi
    os.environ.setdefault("SSL_CERT_FILE", _certifi.where())
    os.environ.setdefault("REQUESTS_CA_BUNDLE", _certifi.where())
except ImportError:
    pass  # certifi not installed — SSL errors may still appear, but are cosmetic


def main() -> None:
    import argparse

    from benchmark.common.stdio import ensure_utf8_stdio

    ensure_utf8_stdio()

    parser = argparse.ArgumentParser(
        description="MemTuner — Comprehensive Study Runner",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
First time? Run the system check first:
  python scripts/study_runner.py --doctor
  memtuner doctor              (if installed via pip install -e .)

This reads your CPU, RAM, and GPU, then prints the exact command
to run for your hardware — no configuration needed.

Modes:
  quick   — BM25 baseline only (phase 1). Fast sanity check.
  default — Phases 1–3: baseline + embedding models + hybrid sweep.
  full    — All 5 phases including reranker and decay sweep.
  custom  — Specify --phases explicitly.

Study phases:
  1  BM25 baseline         (no model required)
  2  Embedding comparison  (local: MiniLM, bge-base; Ollama if --ollama-url set)
  3  Hybrid weight sweep   (bm25_weight ∈ {0.2, 0.5, 0.8})
  4  Decay × lambda sweep  (exponential / logarithmic / linear × 6 lambda values)
  5  Reranker comparison   (n-gram baseline vs cross-encoder models)

Dataset behaviour:
  No --gold-dataset  → auto-downloads all available datasets, runs all, merges results
  One path           → runs only that dataset, writes one report
  Multiple paths     → runs each, then merges into one unified report

Examples:
  # Run everything — download datasets if needed, benchmark all, merge report
  python scripts/study_runner.py --mode full --ollama-url http://localhost:11434/v1

  # Run only LoCoMo
  python scripts/study_runner.py --gold-dataset data/input/locomo10.json --mode full \\
      --ollama-url http://localhost:11434/v1

  # Run two specific datasets and get a merged report
  python scripts/study_runner.py --gold-dataset data/input/locomo10.json data/input/squad_gold.json --mode full

  # Quick sanity check on LoCoMo only
  python scripts/study_runner.py --gold-dataset data/input/locomo10.json --mode quick
""",
    )

    parser.add_argument(
        "--gold-dataset",
        nargs="+",
        default=None,
        help=(
            "One or more gold dataset paths. "
            "If omitted, all available datasets are auto-downloaded and run, "
            "then results are merged into one unified report. "
            "Examples:\n"
            "  data/input/locomo10.json                    (single dataset)\n"
            "  data/input/locomo10.json data/input/squad_gold.json  (specific pair)"
        ),
    )
    parser.add_argument(
        "--output-dir",
        default="data/output",
        help="Parent directory for study results (default: data/output)",
    )
    parser.add_argument(
        "--mode",
        choices=["quick", "default", "full", "custom"],
        default="default",
        help="Study mode (default: default = phases 1-3)",
    )
    parser.add_argument(
        "--phases",
        nargs="+",
        type=int,
        choices=[1, 2, 3, 4, 5],
        default=None,
        help="Specific phases to run (overrides --mode)",
    )
    parser.add_argument(
        "--memory-types",
        nargs="+",
        default=["episodic", "semantic", "preference"],
        help="Memory types to include (default: episodic semantic preference)",
    )
    parser.add_argument(
        "--workload",
        default=None,
        choices=["low_qpd", "medium_qpd", "high_qpd"],
        help=(
            "Workload profile (default: medium_qpd). Passing this pins the "
            "evaluation horizon to the profile's day-window; without it (and "
            "without --evaluation-horizon) the horizon follows each dataset's "
            "natural span so no queries are silently excluded."
        ),
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Max parallel workers (default: cpu_count - 1, leaving 1 core for OS)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed (default: 42)",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=None,
        metavar="SEED",
        help=(
            "Run each cell multiple times with different seeds for statistical significance. "
            "Results are pooled and 95%% bootstrap CIs are reported. "
            "Example: --seeds 42 123 456   (3 runs per cell, ~3x wall time). "
            "Omit for a single run (default)."
        ),
    )
    parser.add_argument(
        "--evaluation-horizon",
        type=int,
        default=None,
        help="Cap evaluation at this many dataset days (queries after the cap are excluded)",
    )
    parser.add_argument(
        "--allow-small-sample",
        action="store_true",
        help=(
            "Allow fewer than 30 scored validation queries for an explicitly labeled "
            "smoke run; datasets with zero scored queries are always skipped."
        ),
    )
    parser.add_argument(
        "--test-holdout-fraction",
        type=float,
        default=0.20,
        help=(
            "Reserve this trailing fraction of the timeline for final evaluation only "
            "(default: 0.20). Use 0 only for exploratory, non-holdout runs."
        ),
    )
    parser.add_argument(
        "--final-test-holdout-fraction",
        type=float,
        default=0.0,
        help=(
            "Reserve a disjoint trailing timeline fraction for one final evaluation of "
            "the tuning winner (default: disabled). When set, --test-holdout-fraction "
            "becomes the validation fraction used for phase selection."
        ),
    )
    parser.add_argument(
        "--leakage-policy",
        choices=["fail", "warn"],
        default="warn",
        help=(
            "How to handle verbatim query/corpus overlap (default: warn). "
            "Overlap is intrinsic to retrieval benchmarks (the corpus contains the "
            "answers) and mainly signals lexical-strategy advantage; the rate is "
            "recorded in run metadata either way. Use fail to refuse overlapping "
            "datasets, e.g. when evaluating GENERATION rather than retrieval."
        ),
    )
    parser.add_argument(
        "--ollama-url",
        default="",
        help="Ollama base URL — used only for the LLM judge (not embeddings). "
             "Example: http://localhost:11434/v1",
    )
    parser.add_argument(
        "--early-stop-patience",
        type=int,
        default=3,
        metavar="N",
        help=(
            "Phase 4 (decay sweep) early-stopping patience (default: 3). "
            "If composite score does not improve for N consecutive λ steps on a "
            "given decay policy, remaining steps are skipped. Use 0 to disable."
        ),
    )
    parser.add_argument(
        "--judge-model",
        default="",
        help=(
            "Ollama model to use as LLM judge for answer quality evaluation. "
            "Recommended: nvidia/nemotron-mini-4b-instruct or gemma3:4b. "
            "Requires --ollama-url. When set, each query is scored 1-5 by the judge "
            "after retrieval — adds ~2-5s per query but measures real answer quality, "
            "not just retrieval ID matching. Omit to skip judge evaluation."
        ),
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Skip visualization (matplotlib not required)",
    )
    parser.add_argument(
        "--skip-models",
        nargs="+",
        default=[],
        metavar="MODEL",
        help=(
            "Embedding models to exclude from Phase 2. "
            "Use the short name (last path component) or full HuggingFace ID. "
            "Example: --skip-models Qwen3-Embedding-4B bge-m3 "
            "(removes large/slow models you don't want to wait for)"
        ),
    )
    parser.add_argument(
        "--skip-rerankers",
        nargs="+",
        default=[],
        metavar="RERANKER",
        help=(
            "Reranker models to exclude from Phase 5. "
            "Example: --skip-rerankers bge-reranker-base "
            "(keeps only ms-marco-MiniLM and none)"
        ),
    )
    parser.add_argument(
        "--only-models",
        nargs="+",
        default=[],
        metavar="MODEL",
        help=(
            "Run Phase 2 with ONLY these embedding models (whitelist). "
            "Example: --only-models all-MiniLM-L6-v2 bge-base-en-v1.5 "
            "(fastest Phase 2 run)"
        ),
    )
    parser.add_argument(
        "--doctor",
        action="store_true",
        help=(
            "Run hardware capability check. Shows what this machine can run "
            "and the exact command to use. Use with --apply to write config to .env."
        ),
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help=(
            "Used with --doctor: write hardware-derived settings (BENCHMARK_WORKERS, "
            "BENCHMARK_SKIP_MODELS) to .env so every subsequent run uses them automatically."
        ),
    )
    parser.add_argument(
        "--study-config",
        default="configs/study_defaults.yaml",
        metavar="YAML",
        help=(
            "YAML file controlling model lists and benchmark settings. "
            "Edit this instead of touching code to change which models are tested. "
            "Default: configs/study_defaults.yaml"
        ),
    )
    parser.add_argument(
        "--merge",
        nargs="+",
        metavar="CSV",
        help=(
            "Merge one or more previously written grid CSVs into a single unified report. "
            "Example: --merge data/output/study_A/study_*_grid.csv data/output/study_B/study_*_grid.csv"
        ),
    )

    args = parser.parse_args()

    if not 0.0 <= args.test_holdout_fraction < 1.0:
        parser.error("--test-holdout-fraction must be in [0.0, 1.0)")
    if args.evaluation_horizon is not None and args.evaluation_horizon < 1:
        parser.error("--evaluation-horizon must be at least 1")
    if not 0.0 <= args.final_test_holdout_fraction < 1.0:
        parser.error("--final-test-holdout-fraction must be in [0.0, 1.0)")
    if args.test_holdout_fraction + args.final_test_holdout_fraction >= 1.0:
        parser.error("validation and final-test holdout fractions must sum to less than 1.0")

    # ── Merge mode: combine existing CSVs and exit ───────────────────────────
    if getattr(args, "doctor", False):
        from benchmark.cli.commands.doctor_command import run_doctor
        run_doctor(verbose=True, apply=getattr(args, "apply", False))
        return

    if args.merge:
        _run_merge(args)
        return

    project_root = _PROJECT_ROOT  # set at module top: scripts/../ = repo root
    if project_root not in sys.path:
        sys.path.insert(0, project_root)

    # Load .env if present
    _load_dotenv(project_root)

    # ── Load study config YAML (model lists, benchmark settings) ────────────────
    _study_cfg: dict[str, Any] = {}
    _study_config_path = getattr(args, "study_config", "configs/study_defaults.yaml") or ""
    if _study_config_path:
        import yaml as _yaml
        _cfg_file = Path(project_root) / _study_config_path
        if _cfg_file.exists():
            with open(_cfg_file) as _f:
                _study_cfg = _yaml.safe_load(_f) or {}
        else:
            print(f"  [warn] --study-config not found: {_cfg_file}  (using code defaults)")

    # Attach YAML-driven model lists to args so run_study_for_dataset can read them.
    # CLI flags (--skip-models, --only-models) always override YAML.
    _embed_cfg = _study_cfg.get("embedding", {})
    args._yaml_local_models = _embed_cfg.get("local_models", None)
    args._yaml_api_models   = _embed_cfg.get("api_models", [])
    args._yaml_skip_models  = _embed_cfg.get("skip", [])
    args._yaml_rerankers    = _study_cfg.get("rerankers", None)
    _bench_cfg = _study_cfg.get("benchmark", {})
    if _bench_cfg.get("seed") and args.seed == 42:
        args.seed = int(_bench_cfg["seed"])

    # ── Apply env-var overrides from .env (written by `doctor --apply`) ────────
    # BENCHMARK_WORKERS and BENCHMARK_SKIP_MODELS are written by the doctor
    # command and take effect here, before any CLI flag defaults are applied.
    # CLI flags always win over env vars — explicit > auto-configured.
    if args.workers is None:
        _env_workers = os.environ.get("BENCHMARK_WORKERS", "").strip()
        if _env_workers and _env_workers.isdigit():
            args.workers = int(_env_workers)

    _env_skip = os.environ.get("BENCHMARK_SKIP_MODELS", "").strip()
    if _env_skip and not getattr(args, "skip_models", []):
        # Parse space-separated model names from env var
        args.skip_models = [m.strip() for m in _env_skip.split() if m.strip()]
        print(f"  [env] BENCHMARK_SKIP_MODELS={_env_skip}")

    _configure_study_judge(args, _study_cfg)

    # ── Resolve dataset list ─────────────────────────────────────────────────
    data_dir = Path(project_root) / "data"

    if args.gold_dataset:
        # Specific dataset(s) requested — auto-download/convert any missing ones
        gold_paths = [Path(p) for p in args.gold_dataset]
        missing = [p for p in gold_paths if not p.exists()]
        if missing:
            _ensure_requested_datasets(missing, project_root)
        still_missing = [p for p in gold_paths if not p.exists()]
        if still_missing:
            for p in still_missing:
                print(f"ERROR: Dataset not found: {p}", file=sys.stderr)
                canonical = data_dir / "input" / p.name
                if canonical.exists() and canonical != p.resolve():
                    print(f"       (prepared at {canonical} — pass that path instead)", file=sys.stderr)
            print("       Known datasets are prepared automatically; see scripts/prepare_datasets.py "
                  "and scripts/prepare_extended_datasets.py for sources.", file=sys.stderr)
            sys.exit(1)
    else:
        # No dataset specified — auto-download missing ones, then run all available
        print("\nNo dataset specified — auto-discovering and downloading all available datasets...")
        _ensure_all_datasets(data_dir, project_root)

        input_dir = data_dir / "input"
        search_dirs = [input_dir, data_dir] if input_dir.is_dir() else [data_dir]
        gold_paths = sorted(
            p for d in search_dirs
            for p in list(d.glob("locomo*.json")) + list(d.glob("*_gold.json"))
        )
        if not gold_paths:
            print("ERROR: No datasets available under data/ even after download attempt.", file=sys.stderr)
            sys.exit(1)
        print(f"  Found {len(gold_paths)} dataset(s): {[p.name for p in gold_paths]}\n")

    from benchmark.workload.profile import get_profile

    # Resolve phases
    mode_phases = {
        "quick": [1],
        "default": [1, 2, 3],
        "full": [1, 2, 3, 4, 5],
        "custom": args.phases or [1],
    }
    phases = args.phases or mode_phases[args.mode]

    # ── Multi-dataset: run each, then auto-merge ─────────────────────────────
    if len(gold_paths) > 1:
        _run_multi_dataset(args, gold_paths, phases, project_root)
        return

    gold_path = gold_paths[0]

    profile = get_profile(args.workload or "medium_qpd")
    evaluation_horizon = args.evaluation_horizon or profile.evaluation_horizon

    run_id = uuid.uuid4().hex[:12]
    output_dir = Path(args.output_dir) / f"study_{run_id}"
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── Hardware / dependency diagnostics ────────────────────────────────────
    from benchmark.resources.hw_probe import DEVICE as _HW_DEVICE
    from benchmark.resources.hw_probe import GPU_VRAM_MB as _HW_VRAM
    try:
        import torch as _t
        _torch_threads = str(_t.get_num_threads())
    except Exception:
        _torch_threads = "n/a"

    _gpu_line = _describe_gpu(_HW_DEVICE, _HW_VRAM)

    # Check which optional dependencies are present
    _st_ok      = _check_import("sentence_transformers", "sentence-transformers")
    _rank_ok    = _check_import("rank_bm25",             "rank-bm25")
    _httpx_ok   = _check_import("httpx",                 "httpx")

    print("\nMemTuner — Comprehensive Study Runner")
    print(f"{'=' * 60}")
    print(f"  Run ID:         {run_id}")
    print(f"  Mode:           {args.mode}")
    print(f"  Phases:         {phases}")
    print(f"  Gold dataset:   {gold_path} ({gold_path.stat().st_size / 1024 / 1024:.1f} MB)")
    print(f"  Workload:       {profile.label}")
    print(f"  Evaluation horizon: {evaluation_horizon}")
    print(f"  Memory types:   {args.memory_types}")
    print(f"  Ollama URL:     {args.ollama_url or '(not configured — Ollama judge skipped)'}")
    print(f"  Output dir:     {output_dir}")
    print(f"  Live progress:  {output_dir}/progress_{run_id}.csv")
    print(f"  GPU:            {_gpu_line}")
    _cpu_count = os.cpu_count() or 4
    _max_safe = max(1, _cpu_count - 1)
    _requested_workers = args.workers or _max_safe
    _effective_workers = min(_requested_workers, _max_safe)
    _workers_note = f"  (capped from {_requested_workers})" if _requested_workers > _max_safe else ""
    print(f"  CPU workers:    {_effective_workers} / {_cpu_count} cores{_workers_note}  (OMP/MKL threads capped at {_thread_cap})")
    print(f"  Dependencies:   rank-bm25={'✓' if _rank_ok else '✗ missing (pip install rank-bm25)'}  "
          f"sentence-transformers={'✓' if _st_ok else '⚠ not installed (Phase 2-4 will use CPU fallback)'}  "
          f"httpx={'✓' if _httpx_ok else '⚠ not installed (Ollama judge disabled)'}")

    # Warn before spending time on cells that will immediately fail
    if 2 in phases and not _st_ok:
        print("  [warn] Phase 2-4 (embedding/reranker) skipped — sentence-transformers not installed.")
        print("         Install: pip install \"sentence-transformers>=5.6.0\"")
        phases = [p for p in phases if p == 1 or p == 5]
    print()

    # Single-dataset path — pass the run_id and output_dir generated above so
    # the banner and the actual output files use the same identifier.
    _run_single_dataset(args, gold_path, phases, project_root,
                        run_id=run_id, output_dir=output_dir)


def _print_phase_desc(desc: dict[str, object]) -> None:
    if desc.get("embedding_models"):
        print(f"  Embedding models:   {desc['embedding_models']}")
    if desc.get("embedding_backends"):
        print(f"  Embedding backends: {desc['embedding_backends']}")
    if desc.get("bm25_weights"):
        print(f"  BM25 weights:       {desc['bm25_weights']}")
    if desc.get("reranker_models"):
        print(f"  Reranker models:    {desc['reranker_models']}")


def _dataset_label_from_csv(csv_path: Path) -> str:
    """Derive a short dataset label from a grid CSV path.

    The CSV lives at: data/output/study_<run_id>/study_<ts>_<run_id>_grid.csv
    We reconstruct the dataset name from the gold path stored in the CSV or fall
    back to the parent folder name.
    """
    try:
        import csv as _csv
        with open(csv_path, newline="", encoding="utf-8") as f:
            reader = _csv.DictReader(f)
            for row in reader:
                # Look for a dataset name in any column
                for col in ("dataset_name", "dataset", "gold_dataset"):
                    if row.get(col):
                        import re
                        name = row[col].lower()
                        name = re.sub(r".*[/\\]", "", name)
                        name = re.sub(r"(_gold|_oracle|_dev.*)?\.json$", "", name)
                        name = re.sub(r"\d+$", "", name).rstrip("_-")
                        return name or csv_path.parent.name
                break
    except Exception:
        pass
    # Fall back to folder name
    return csv_path.parent.name


def _print_narrative_summary(per_dataset_summaries: dict[str, dict[str, Any]]) -> None:
    """Print a concise winner-per-dataset table to stdout."""
    print()
    print(f"    {'Dataset':<22}  {'Best strategy':<18}  {'Recall@K':>8}  Why it wins")
    print("    " + "─" * 78)
    from benchmark.gold.dataset_profiles import get_profile
    for ds_name, summary in sorted(per_dataset_summaries.items()):
        recs = summary.get("recommendations", {})
        best_strat = recs.get("best_retrieval_strategy", "—")
        strat_ranks = summary.get("retrieval_strategy_ranking", [])
        recall = strat_ranks[0]["avg_recall"] if strat_ranks else 0.0
        profile = get_profile(ds_name)
        why = profile.character if profile else "—"
        print(f"    {ds_name:<22}  {best_strat:<18}  {recall:>8.4f}  {why}")
    print()


def _describe_gpu(device: str, vram_mb: int) -> str:
    """Return a human-readable GPU description for the startup banner."""
    if device == "cuda":
        try:
            import torch as _t
            name = _t.cuda.get_device_name(0)
            return f"✓ CUDA — {name} ({vram_mb} MB VRAM)"
        except Exception:
            return f"✓ CUDA ({vram_mb} MB VRAM)"
    elif device == "mps":
        return f"✓ MPS — Apple Silicon (~{vram_mb} MB shared)"
    else:
        return "○ CPU only — embeddings run on CPU (~10–50× slower than GPU)"


def _check_import(module: str, pip_name: str) -> bool:
    """Return True if a Python module can be imported."""
    import importlib
    try:
        importlib.import_module(module)
        return True
    except ImportError:
        return False


def _rename_csv_descriptively(csv_path: Path) -> Path:
    """Rename a grid CSV to a human-readable name that encodes dataset + phases.

    Before: study_20260818_032941_b4853b73731c_grid.csv
    After:  squad_11873q_p1-baselines_p2-embeddings_p3-bm25_p4-decay_20260818_b4853b73_grid.csv

    Phase abbreviations and dataset names come from configs/benchmark_config.yaml.
    """
    import csv as _csv
    from datetime import datetime as _dt
    try:
        import sys as _sys
        from pathlib import Path as _PathCls
        _sys.path.insert(0, str(_PathCls(__file__).parent / "scripts"))
        from config import cfg as _cfg
        _PHASE_SHORT = _cfg.phase_abbreviations
        _DS_NAMES    = {k: v.lower().replace(" ", "_") for k, v in _cfg.datasets.query_count_to_name.items()}
        _max_tokens  = _cfg.reporting.max_phase_tokens_in_filename
    except Exception:
        # Fallback if config isn't loadable
        _PHASE_SHORT = {
            "phase1_baselines": "p1-baselines", "phase2_embedding_comparison": "p2-embeddings",
            "phase3_hybrid_broad": "p3-bm25-broad", "phase4_decay_broad": "p4-decay-broad",
            "phase5_reranker_comparison": "p5-reranker",
        }
        _DS_NAMES   = {11873: "squad", 7983: "coqa", 1977: "locomo", 470: "longmemeval", 200: "synthetic"}
        _max_tokens = 4

    try:
        rows: list[dict[str, str | None]] = []
        with open(csv_path, newline="", encoding="utf-8") as f:
            rows = list(_csv.DictReader(f))
        if not rows:
            return csv_path

        nq      = int(rows[0].get("total_queries") or 0)
        ds      = _DS_NAMES.get(nq, f"ds{nq}")
        phases  = sorted({phase for r in rows if (phase := r.get("study_phase"))})
        p_short = [_PHASE_SHORT.get(p, p.replace("phase", "p")) for p in phases]
        phase_str = "_".join(p_short[:_max_tokens])
        if len(p_short) > _max_tokens:
            phase_str += f"_p{len(p_short)}total"

        date_str  = _dt.now().strftime("%Y%m%d")
        short_id  = csv_path.parent.name.replace("study_", "")[:8]  # first 8 chars of run_id

        new_name = f"{ds}_{nq}q_{phase_str}_{date_str}_{short_id}_grid.csv"
        new_path = csv_path.parent / new_name
        csv_path.rename(new_path)
        return new_path
    except Exception:
        return csv_path  # leave original name on any error


def _trigger_report_generation(project_root: str) -> None:
    """Regenerate master CSV, formula doc, and reports_data.js in a daemon thread.

    Runs in the background so it does not block the study output banner. For many
    accumulated past runs (50+) generate_reports.py scans every study_* directory,
    which can take several seconds on a spinning disk or NFS mount — blocking the
    main thread would delay the final summary printed to the user.
    """
    import threading as _threading

    def _run() -> None:
        try:
            import importlib.util
            script = Path(project_root) / "scripts" / "generate_reports.py"
            if not script.exists():
                return
            spec = importlib.util.spec_from_file_location("generate_reports", script)
            mod  = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
            spec.loader.exec_module(mod)  # type: ignore[union-attr]
            mod.generate(Path(project_root))
        except Exception as _e:
            print(f"  [warn] Report generation skipped: {_e}")

    _t = _threading.Thread(target=_run, daemon=True, name="report-gen")
    _t.start()


def _write_leaderboards_json(
    agg: StudyAggregator, dataset_label: str, run_id: str
) -> Path | None:
    """Write benchmark_results/leaderboards.json from study_aggregator output.

    This is the canonical output file — always reflects the most recent real run.
    Unlike benchmark/memory/leaderboards.py (which uses score-estimated metrics),
    all values here are gold-grounded: recall, MRR, and nDCG are computed against
    the gold memory IDs from the dataset via ScenarioRunner / GoldOracle.

    Input
    -----
    agg : StudyAggregator
        Populated from real ScenarioRunner gold-grounded results, typically via
        StudyAggregator(all_results) or StudyAggregator.from_csv().

    Output
    ------
    benchmark_results/leaderboards.json  (created if the directory is missing).
    Returns the Path on success, or None if writing fails.

    Schema — top-level keys
    -----------------------
    run_metadata : dict
        run_id        (str)  — hex run identifier
        dataset       (str)  — dataset stem / label
        timestamp     (str)  — ISO-8601 timestamp of write
        gold_grounded (bool) — always True for this writer
        ci_method     (str)  — "bootstrap_percentile_1000"
        ci_level      (float)— 0.95
        note          (str)  — plain-English provenance note

    accuracy_leaderboard : dict
        title   (str)
        metric  (str)
        entries (list) — one dict per retrieval strategy, sorted by avg_recall desc:
            rank               (int)   — 1-based
            retrieval_strategy (str)
            avg_recall_at_k    (float) — from rank_by_retrieval_strategy() key "avg_recall"
            avg_mrr            (float) — from key "avg_mrr"
            avg_ndcg           (float) — from key "avg_ndcg"
            avg_precision      (float) — from key "avg_precision"
            recall_ci_low      (float|None) — lower bound of 95% bootstrap CI
                                              from bootstrap_ci(metric="recall_at_k")
            recall_ci_high     (float|None) — upper bound of 95% bootstrap CI
            mrr_ci_low         (float|None) — lower bound of 95% bootstrap CI for MRR
            mrr_ci_high        (float|None) — upper bound of 95% bootstrap CI for MRR
            sig_vs_next        (bool)  — True when this strategy's recall_ci_low
                                         exceeds the next-lower strategy's recall_ci_high,
                                         i.e. the difference is statistically significant
                                         (from significance_table(), p < 0.05 approx.)
            runs               (int)   — number of seed runs contributing, from key "runs"

    efficiency_leaderboard : dict
        title   (str)
        metric  (str)
        entries (list) — one dict per strategy, sorted by avg_latency_p50_ms asc:
            rank               (int)
            retrieval_strategy (str)
            avg_latency_p50_ms (float) — from rank_by_retrieval_strategy() key "avg_latency_p50_ms"
            recall_per_ms      (float) — avg_recall / max(avg_latency_p50_ms, 0.001);
                                         from key "recall_per_ms" (higher = better tradeoff)

    embedding_model_leaderboard : dict
        title   (str)
        metric  (str)
        entries (list) — one dict per embedding model, sorted by avg_recall desc:
            rank               (int)
            embedding_model    (str)
            embedding_backend  (str|None)
            avg_recall         (float) — from rank_by_embedding_model() key "avg_recall"
            avg_mrr            (float)
            avg_ndcg           (float)
            recall_ci_low      (float|None) — from bootstrap_ci(metric="recall_at_k",
                                              group_by="embedding_model")
            recall_ci_high     (float|None)
            avg_latency_ms     (float) — from rank_by_embedding_model() key "avg_latency_ms"
            recall_per_ms      (float)
            runs               (int)

    reranker_leaderboard : dict
        Raw output of StudyAggregator.rank_by_reranker() — a list of dicts
        with at minimum: reranker_model, avg_recall, recall_lift_vs_none.

    per_dataset_breakdown : dict
        Raw output of StudyAggregator.study_summary()["per_dataset"] — keyed
        by dataset name, each value contains best_strategy, best_embedding,
        best_strategy_recall, and recommendations.

    cost_vs_quality : dict
        title   (str)
        entries (list) — strategies sorted by recall_per_ms desc:
            retrieval_strategy (str)
            avg_recall         (float)
            avg_latency_p50_ms (float)
            recall_per_ms      (float)

    top_recommendations : dict
        Raw output of StudyAggregator.study_summary()["top_ranked"] — contains
        top_retrieval_strategy, top_embedding_model, top_embedding_backend,
        top_bm25_weight, top_reranker.

    Key names from rank_by_retrieval_strategy()
    --------------------------------------------
    The function consumes the following keys from each row dict returned by
    StudyAggregator.rank_by_retrieval_strategy():
      avg_recall          — mean Recall@K across all runs for this strategy
      avg_mrr             — mean MRR
      avg_ndcg            — mean nDCG
      avg_latency_p50_ms  — mean p50 query latency in milliseconds
      recall_per_ms       — avg_recall / max(avg_latency_p50_ms, 0.001)
      avg_precision       — mean precision
      runs                — number of seed runs aggregated
      sig_vs_next         — bool from significance_table(); True when
                            ci_low of this strategy > ci_high of next-lower strategy

    CI key names (from bootstrap_ci())
    ------------------------------------
    bootstrap_ci(metric="recall_at_k", group_by="retrieval_strategy") returns a
    dict keyed by strategy name; each value has:
      recall_ci_low   — 2.5th percentile of the bootstrap distribution
      recall_ci_high  — 97.5th percentile of the bootstrap distribution
    (These are also referred to as ci_low / ci_high inside significance_table().)
    """
    import json as _json
    from datetime import datetime as _dt
    from pathlib import Path as _Path

    summary = agg.study_summary()
    strat_ranks = agg.rank_by_retrieval_strategy()
    embed_ranks = agg.rank_by_embedding_model()
    reranker_ranks = agg.rank_by_reranker()
    per_dataset = summary.get("per_dataset", {})

    # Bootstrap CIs across strategies and embedding models
    ci_strategy = agg.bootstrap_ci(metric="recall_at_k", group_by="retrieval_strategy")
    ci_mrr      = agg.bootstrap_ci(metric="mrr",         group_by="retrieval_strategy")
    ci_embed    = agg.bootstrap_ci(metric="recall_at_k", group_by="embedding_model")

    # Accuracy leaderboard — retrieval strategies ranked by recall@K
    accuracy_entries = []
    for rank_i, row in enumerate(strat_ranks, 1):
        strategy = row["retrieval_strategy"]
        ci = ci_strategy.get(strategy, {})
        ci_m = ci_mrr.get(strategy, {})
        accuracy_entries.append({
            "rank": rank_i,
            "retrieval_strategy": strategy,
            "avg_recall_at_k": row["avg_recall"],
            "avg_mrr": row.get("avg_mrr", 0.0),
            "avg_ndcg": row.get("avg_ndcg", 0.0),
            "avg_precision": row.get("avg_precision", 0.0),
            "recall_ci_low":  ci.get("ci_low"),
            "recall_ci_high": ci.get("ci_high"),
            "mrr_ci_low":     ci_m.get("ci_low"),
            "mrr_ci_high":    ci_m.get("ci_high"),
            "sig_vs_next":    row.get("sig_vs_next", False),
            "runs": row.get("runs", 0),
        })

    # Efficiency leaderboard — strategies by latency.
    # rank_by_retrieval_strategy() emits "avg_latency_p50_ms" and "recall_per_ms".
    efficiency_entries = []
    for rank_i, row in enumerate(
        sorted(strat_ranks, key=lambda x: x.get("avg_latency_p50_ms", 9999)), 1
    ):
        lat = row.get("avg_latency_p50_ms", 0.0)
        recall = row.get("avg_recall", 0.0)
        efficiency_entries.append({
            "rank": rank_i,
            "retrieval_strategy": row["retrieval_strategy"],
            "avg_latency_p50_ms": lat,
            "recall_per_ms": recall / max(lat, 0.001),
        })

    # Embedding model leaderboard
    embed_entries = []
    for rank_i, row in enumerate(embed_ranks, 1):
        ci_e = ci_embed.get(row["embedding_model"], {})
        embed_entries.append({
            "rank": rank_i,
            "embedding_model": row["embedding_model"],
            "embedding_backend": row.get("embedding_backend"),
            "avg_recall": row["avg_recall"],
            "avg_mrr": row.get("avg_mrr", 0.0),
            "avg_ndcg": row.get("avg_ndcg", 0.0),
            "recall_ci_low":  ci_e.get("ci_low"),
            "recall_ci_high": ci_e.get("ci_high"),
            # rank_by_embedding_model() emits "avg_latency_ms"; rank_by_retrieval_strategy()
            # emits "avg_latency_p50_ms". Use the correct key here to avoid always-zero latency.
            "avg_latency_ms": row.get("avg_latency_ms", 0.0),
            "recall_per_ms": (
                row.get("avg_recall", 0.0) / max(row.get("avg_latency_ms", 0.001), 0.001)
            ),
            "runs": row.get("runs", 0),
        })

    # Cost-vs-quality: recall / latency tradeoff per strategy
    cost_entries = [
        {
            "retrieval_strategy": r["retrieval_strategy"],
            "avg_recall": r["avg_recall"],
            "avg_latency_p50_ms": r.get("avg_latency_p50_ms", 0.0),
            "recall_per_ms": (
                r.get("avg_recall", 0.0) / max(r.get("avg_latency_p50_ms", 0.001), 0.001)
            ),
        }
        for r in sorted(
            strat_ranks,
            key=lambda x: x.get("avg_recall", 0.0) / max(x.get("avg_latency_p50_ms", 0.001), 0.001),
            reverse=True,
        )
    ]

    leaderboard = {
        "run_metadata": {
            "run_id": run_id,
            "dataset": dataset_label,
            "timestamp": _dt.now().isoformat(timespec="seconds"),
            "gold_grounded": True,
            "ci_method": "bootstrap_percentile_1000",
            "ci_level": 0.95,
            "note": (
                "Recall, MRR, nDCG computed against gold memory IDs from the dataset. "
                "CIs are non-parametric 95% bootstrap percentile intervals (Sakai 2006). "
                "Non-overlapping CIs indicate statistically significant differences."
            ),
        },
        "accuracy_leaderboard": {
            "title": "Retrieval Strategy Ranking",
            "metric": "Recall@K + MRR + nDCG (gold-grounded)",
            "entries": accuracy_entries,
        },
        "efficiency_leaderboard": {
            "title": "Latency Ranking (lower = faster)",
            "metric": "Mean query latency (ms)",
            "entries": efficiency_entries,
        },
        "embedding_model_leaderboard": {
            "title": "Embedding Model Ranking",
            "metric": "Recall@K (gold-grounded, with 95% CI)",
            "entries": embed_entries,
        },
        "reranker_leaderboard": {
            "title": "Reranker Ranking",
            "metric": "Recall@K lift vs no-reranking",
            "entries": reranker_ranks,
        },
        "per_dataset_breakdown": per_dataset,
        "cost_vs_quality": {
            "title": "Cost-vs-Quality (recall per ms)",
            "entries": cost_entries,
        },
        "top_recommendations": summary.get("top_ranked", {}),
    }

    out_dir = _Path("benchmark_results")
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / "leaderboards.json"
    # Atomic write: write to a temp file then os.replace() to avoid partial reads
    # when multiple dataset threads write concurrently (parallel multi-dataset mode).
    import os as _os
    _tmp = out_path.with_suffix(".tmp")
    with open(_tmp, "w", encoding="utf-8") as _f:
        _json.dump(leaderboard, _f, indent=2, default=str)
    _os.replace(_tmp, out_path)  # atomic on POSIX; near-atomic on Windows
    print(f"\n  benchmark_results/leaderboards.json updated (gold-grounded, run_id={run_id})")
    return out_path


def _print_summary(agg: StudyAggregator) -> None:
    import os as _os
    _k = int(_os.environ.get("BENCHMARK_RECALL_K", "10"))
    print()
    print(f"  STRATEGY RANKING  (Recall@{_k}, macro-avg across memory types):")
    strat_rows = agg.rank_by_retrieval_strategy()
    for i, row in enumerate(strat_rows, 1):
        print(f"    {i}. {row['retrieval_strategy']:20s}  "
              f"recall@{_k}={row['avg_recall']:.4f}  composite={row['avg_composite']:.4f}")

    # Per-memory-type breakdown — shows why the macro-avg can look low
    # (e.g. episodic=0.68 + preference=0.08 → macro-avg=0.38)
    if hasattr(agg, "_study_results") and agg._study_results:
        mem_types = sorted({getattr(r, "memory_type", "") for r in agg._study_results if r.success and r.memory_type})
        if len(mem_types) > 1:
            print(f"  NOTE: mean recall is averaged over {len(mem_types)} memory types: {', '.join(mem_types)}")
            print(f"        Per-memory-type recall for the top strategy ({strat_rows[0]['retrieval_strategy'] if strat_rows else '—'}):")
            top_strat = strat_rows[0]["retrieval_strategy"] if strat_rows else None
            if top_strat:
                from collections import defaultdict as _dd
                by_type = _dd(list)
                _decay_tags = {"phase4_decay_broad","phase4_decay_fine","phase4_decay_sweep","phase4b_archival_floor"}
                for r in agg._study_results:
                    if (r.success and r.retrieval_strategy == top_strat
                            and getattr(r, "study_phase", "general") not in _decay_tags):
                        by_type[r.memory_type].append(r.recall_at_k)
                import statistics as _st
                for mt, vals in sorted(by_type.items()):
                    print(f"          {mt:<20s}  recall={_st.mean(vals):.4f}  (N={len(vals)})")

    print()
    print("  EMBEDDING MODEL RANKING:")
    for i, row in enumerate(agg.rank_by_embedding_model(), 1):
        print(f"    {i}. {row['embedding_model']:35s}  "
              f"recall={row['avg_recall']:.4f}  lat={row['avg_latency_ms']:.1f}ms")

    bw = agg.rank_by_bm25_weight()
    if bw:
        print()
        print("  HYBRID BM25 WEIGHT:")
        for i, row in enumerate(bw, 1):
            print(f"    {i}. bm25_weight={row['bm25_weight']:.2f}  "
                  f"recall={row['avg_recall']:.4f}  mrr={row['avg_mrr']:.4f}")

    rr = agg.rank_by_reranker()
    if rr:
        print()
        print("  RERANKER RANKING:")
        for i, row in enumerate(rr, 1):
            print(f"    {i}. {row['reranker_model']:40s}  "
                  f"recall={row['avg_recall']:.4f}  lift={row['recall_lift_vs_none']:+.4f}")

    summary = agg.study_summary()
    top = summary.get("top_ranked", {})
    print()
    print(f"  TOP-RANKED  (each axis ranked independently from its own phase, Recall@{_k}):")
    print(f"    Retrieval strategy:  {top.get('top_retrieval_strategy', '—')}")
    print(f"    Embedding model:     {top.get('top_embedding_model', '—')}")
    print(f"    Embedding backend:   {top.get('top_embedding_backend', '—')}")
    print(f"    BM25 weight:         {top.get('top_bm25_weight', '—')}")
    print(f"    Reranker:            {top.get('top_reranker', '—')}")

    per_ds = summary.get("per_dataset", {})
    if per_ds:
        print()
        print("  PER-DATASET TOP-RANKED CONFIGURATION:")
        for ds_name, info in sorted(per_ds.items()):
            strat  = info.get("best_strategy") or "—"
            embed  = (info.get("best_embedding") or "—").split("/")[-1]
            recall = info.get("best_strategy_recall", 0.0)
            print(f"    {ds_name:<35s}  strategy={strat:<18s}  "
                  f"embed={embed:<25s}  recall={recall:.4f}")

    # Statistical significance table — only shown when multiple seeds were used.
    # Reports 95% bootstrap CI for Recall@K per strategy.
    n_results = len(agg._study_results) if hasattr(agg, "_study_results") else 0
    n_strategies = len({r.retrieval_strategy for r in agg._study_results}) if hasattr(agg, "_study_results") else 0
    if n_strategies > 1 and n_results >= n_strategies * 2:
        print()
        print("  STATISTICAL SIGNIFICANCE (95% Bootstrap CI, Recall@K):")
        print(f"    {'Strategy':<22s}  {'Mean':>6s}  {'95% CI':>17s}  {'Std':>6s}  {'N':>4s}  Sig")
        print("    " + "-" * 68)
        sig_table = agg.significance_table(metric="recall_at_k", n_bootstrap=1000)
        has_unreliable = any(not row.get("ci_reliable", True) for row in sig_table)
        for row in sig_table:
            sig_marker = "★" if row["sig_vs_next"] else " "
            reliable = row.get("ci_reliable", True)
            ci_note = "  ⚠ N<10" if not reliable else ""
            print(
                f"    {row['group']:<22s}  {row['mean']:>6.4f}  "
                f"[{row['ci_low']:.4f}, {row['ci_high']:.4f}]  "
                f"{row['std']:>6.4f}  {row['n']:>4d}  {sig_marker}{ci_note}"
            )
        print("    ★ = CI does not overlap with next-lower group (p < 0.05 approx.)")
        if has_unreliable:
            print("    ⚠ = N < 10: bootstrap CI unreliable (too few observations).")
            print("       Meaningful CIs need N ≥ 30 (use --seeds with ≥10 seeds).")


def _detect_memory_types(gold_path: Path, requested: list[str]) -> list[str]:
    """Return only the memory types that actually have data in this dataset.

    Benchmarking semantic_store against a dataset whose memories are all episodic
    produces recall=0 by construction — not a retrieval failure, just an empty store.
    This function checks the gold dataset and filters to only non-empty types.
    Falls back to the full requested list if detection fails.
    """
    try:
        from benchmark.gold.oracle import GoldOracle
        oracle = GoldOracle()
        ds = oracle.load_dataset(gold_path, scenario_name="type_detect")
        type_counts: dict[str, int] = {}
        for day in ds.events:
            for event in day.memory_events:
                t = event.type.value if hasattr(event.type, "value") else str(event.type)
                type_counts[t] = type_counts.get(t, 0) + 1

        present = {t for t, n in type_counts.items() if n > 0}
        filtered = [t for t in requested if t in present]

        if not filtered:
            # Dataset has memories but none match requested types — fall back
            return requested

        if set(filtered) != set(requested):
            skipped = [t for t in requested if t not in filtered]
            print(f"  [auto] Skipping {skipped} — no memories of those types in {gold_path.name}")
            print(f"  [auto] Memory type counts: {type_counts}")
            print(f"  [auto] Benchmarking types: {filtered}")
        return filtered
    except Exception:
        return requested


# Extended datasets prepared by scripts/prepare_extended_datasets.py:
# gold filename → preparer name
_EXTENDED_DATASETS = {
    "fever_gold.json": "fever",
    "msmarco_gold.json": "msmarco",
    "multiwoz_gold.json": "multiwoz",
    "narrativeqa_gold.json": "narrativeqa",
    "naturalquestions_gold.json": "nq",
    "webquestions_gold.json": "webquestions",
    "wizard_gold.json": "wizard",
}


def _ensure_requested_datasets(missing_paths: list[Path], project_root: str) -> None:
    """Auto-download and convert specific missing gold datasets before a run.

    Recognises the gold filenames produced by scripts/prepare_datasets.py
    (core datasets) and scripts/prepare_extended_datasets.py (extended
    datasets). Unrecognised filenames are left alone — the caller re-checks
    existence and reports what is still missing.
    """
    import sys as _sys
    scripts_dir = Path(project_root) / "scripts"
    _sys.path.insert(0, str(scripts_dir))

    import prepare_extended_datasets as _ped
    _ped.load_env()  # HF_TOKEN for HuggingFace sources

    import prepare_datasets as _pd

    def _prepare_one(path: Path) -> None:
        """Download + convert a single missing dataset (runs in a thread)."""
        name = path.name
        print(f"\n  Dataset missing — preparing {name} ...")
        try:
            if name in _EXTENDED_DATASETS:
                _ped.PREPARERS[_EXTENDED_DATASETS[name]]()
                return
            # Core datasets: download raw source (if needed), then convert.
            for dest, url, desc in _pd.DOWNLOADS:
                if dest.name == name:
                    _pd._download_file(url, dest, desc)
            for _conv_name, src, converter_fn, out in _pd.CONVERSIONS:
                if out.name != name:
                    continue
                if src is not None and not src.exists():
                    for dest, url, desc in _pd.DOWNLOADS:
                        if dest == src:
                            _pd._download_file(url, dest, desc)
                if src is None or src.exists():
                    converter_fn()
                    print(f"  ✓ converted: {out.name}")
        except Exception as e:
            print(f"  ✗ could not prepare {name}: {e}", file=_sys.stderr)

    # ── Parallelism: download multiple missing datasets concurrently ─────────
    # Downloads are I/O-bound (network + disk write). Threads are the right tool:
    #   - GIL is released during urllib socket I/O → true parallelism
    #   - No spawn overhead (unlike multiprocessing)
    #   - Safe: each dataset writes to a different output path, no shared state
    # Cap at 4 workers: HuggingFace CDN throttles concurrent downloads from one IP.
    # ────────────────────────────────────────────────────────────────────────
    if len(missing_paths) == 1:
        _prepare_one(missing_paths[0])
    else:
        from concurrent.futures import ThreadPoolExecutor as _DlTE
        from concurrent.futures import as_completed as _dlac
        print(f"  Preparing {len(missing_paths)} datasets in parallel (I/O-bound, ThreadPool)...")
        with _DlTE(max_workers=min(4, len(missing_paths))) as _ex:
            futs = {_ex.submit(_prepare_one, p): p for p in missing_paths}
            for fut in _dlac(futs):
                try:
                    fut.result()
                except Exception as e:
                    print(f"  ✗ {futs[fut].name}: {e}", file=_sys.stderr)


def _ensure_all_datasets(data_dir: Path, project_root: str) -> None:
    """Download and convert any missing auto-downloadable datasets, then generate synthetic."""
    import sys as _sys
    _sys.path.insert(0, str(project_root))

    # Reuse prepare_datasets logic
    scripts_dir = Path(project_root) / "scripts"
    _sys.path.insert(0, str(scripts_dir))
    try:
        import prepare_datasets as _pd
        # Patch DATA_DIR to this project root's data/input dir. prepare_datasets
        # resolves every source/output as DATA_DIR / <subdir> / <file> where
        # DATA_DIR is the *input* dir — patching it to data/ (without /input)
        # made converters look in data/squad/... while downloads landed in
        # data/input/squad/..., so every conversion failed with FileNotFoundError.
        _pd.DATA_DIR = data_dir / "input"
        for dest, url, desc in _pd.DOWNLOADS:
            dest = data_dir / dest.relative_to(_pd.project_root / "data")
            if dest.exists():
                print(f"  ✓ Already present: {dest.name}")
                continue
            print(f"  Downloading {desc}...")
            dest.parent.mkdir(parents=True, exist_ok=True)
            _pd._download_file(url, dest, desc)

        for name, src_rel, converter_fn, out_rel in _pd.CONVERSIONS:
            out = data_dir / out_rel.relative_to(_pd.project_root / "data")
            if out.exists():
                print(f"  ✓ Already converted: {out.name}")
                continue
            if src_rel is not None:
                src = data_dir / src_rel.relative_to(_pd.project_root / "data")
                if not src.exists():
                    print(f"  ✗ {name}: source not downloaded, skipping")
                    continue
            print(f"  Converting {name}...")
            try:
                # DATA_DIR already patched to data/input above — converters
                # resolve src/out paths correctly from module state.
                result = converter_fn()
                print(f"  ✓ {name}: {Path(result).name}")
            except Exception as e:
                print(f"  ✗ {name}: {e}")
    except Exception as e:
        print(f"  [warn] Auto-download failed: {e}")
        print("  Run manually: python scripts/prepare_datasets.py --download --convert")


def _run_multi_dataset(
    args: argparse.Namespace,
    gold_paths: list[Path],
    phases: list[int],
    project_root: str,
) -> None:
    """Run benchmark on multiple datasets sequentially, then auto-merge into one report."""
    from datetime import datetime

    from benchmark.workload.study_aggregator import StudyAggregator, StudyReporter

    t0 = time.monotonic()
    n = len(gold_paths)
    written_csvs: list[Path] = []

    print("\nMemTuner — Multi-Dataset Run")
    print(f"{'=' * 60}")
    print(f"  Datasets ({n}):")
    for i, p in enumerate(gold_paths, 1):
        print(f"    {i}. {p.name}  ({p.stat().st_size / 1024 / 1024:.1f} MB)")
    print(f"  Mode:    {args.mode}  |  Phases: {phases}")
    from benchmark.resources.hw_probe import DEVICE as _HW_DEVICE
    from benchmark.resources.hw_probe import GPU_VRAM_MB as _HW_VRAM
    print(f"  GPU:     {_describe_gpu(_HW_DEVICE, _HW_VRAM)}")
    _st_ok   = _check_import("sentence_transformers", "sentence-transformers")
    _rank_ok = _check_import("rank_bm25", "rank-bm25")
    print(f"  Deps:    rank-bm25={'✓' if _rank_ok else '✗'}  "
          f"sentence-transformers={'✓' if _st_ok else '⚠ not installed — Phases 2-4 skipped'}")
    _judge_info = f"{args.judge_model} @ {args.ollama_url}" if getattr(args, "judge_model", "") and args.ollama_url else "disabled"
    print(f"  Judge:   {_judge_info}")
    print()

    # ── Parallelism decision for multi-dataset runs ──────────────────────────
    # Phase 1 only (BM25 + recency, no GPU): datasets are fully independent.
    # Run them concurrently with ThreadPoolExecutor — threads are correct here
    # because: (a) rank_bm25 and numpy release the GIL during scoring, (b) no
    # shared mutable state between dataset runs, (c) thread spawn is cheap vs
    # the 30s+ per dataset that Phase 1 takes.
    #
    # Phases 2+ (embeddings, GPU): CUDA/MPS context is per-process-per-thread;
    # running two embedding cells on the same GPU simultaneously corrupts outputs.
    # These must stay sequential.
    #
    # Mixed (phases include both 1 and 2+): sequential — Phase 2 dominates anyway.
    # ────────────────────────────────────────────────────────────────────────
    _gpu_phases = {2, 3, 4, 5}
    _can_parallel = n > 1 and not any(p in _gpu_phases for p in phases)

    if _can_parallel:
        print(f"  [parallel] Phase-1-only run on {n} datasets — running concurrently with ThreadPool")
        print("  [parallel] Threading chosen over multiprocessing: GIL released during BM25/numpy,")
        print("  [parallel]   no spawn overhead, shared memory for gold cache.\n")

        import copy
        import threading as _threading
        _lock = _threading.Lock()

        def _run_one(gold_path: Path, ds_idx: int) -> Path | None:
            # Each thread gets its own copy of args to avoid concurrent mutation
            _args = copy.copy(args)
            _args.gold_dataset = [str(gold_path)]
            sep = "─" * 60
            with _lock:
                print(f"\n{sep}")
                print(f"  DATASET {ds_idx}/{n}: {gold_path.name} [starting]")
                print(sep)
            csv = _run_single_dataset(_args, gold_path, phases, project_root)
            elapsed = time.monotonic() - t0
            with _lock:
                print(f"  [{ds_idx}/{n}] {gold_path.name} done in {elapsed:.0f}s total")
            return csv

        from concurrent.futures import ThreadPoolExecutor as _DsTpe
        from concurrent.futures import as_completed as _ac
        with _DsTpe(max_workers=min(n, (args.workers or 4))) as _ex:
            _futs = {
                _ex.submit(_run_one, gp, i): gp
                for i, gp in enumerate(gold_paths, 1)
            }
            for fut in _ac(_futs):
                csv_path = fut.result()
                if csv_path:
                    written_csvs.append(csv_path)
    else:
        for ds_idx, gold_path in enumerate(gold_paths, 1):
            sep = "─" * 60
            print(f"\n{sep}")
            print(f"  DATASET {ds_idx}/{n}: {gold_path.name}")
            print(sep)

            args.gold_dataset = [str(gold_path)]
            csv_path = _run_single_dataset(args, gold_path, phases, project_root)
            if csv_path:
                written_csvs.append(csv_path)

            elapsed = time.monotonic() - t0
            remaining_est = (elapsed / ds_idx) * (n - ds_idx)
            print(f"\n  [{ds_idx}/{n} done | elapsed {elapsed:.0f}s | ETA ~{remaining_est:.0f}s remaining]")

    if len(written_csvs) > 1:
        print(f"\n{'=' * 60}")
        print(f"  Auto-merging {len(written_csvs)} dataset runs into unified report...")
        from datetime import datetime
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = Path(args.output_dir) / f"merged_{ts}"
        output_dir.mkdir(parents=True, exist_ok=True)

        all_results = []
        per_dataset_summaries: dict[str, dict[str, Any]] = {}
        for csv_path in written_csvs:
            src_id = csv_path.parent.name
            agg = StudyAggregator.from_csv(csv_path, source_run_id=src_id)
            all_results.extend(agg._results)
            # Derive dataset name from folder name (study_<run_id>)
            ds_label = _dataset_label_from_csv(csv_path)
            per_dataset_summaries[ds_label] = agg.study_summary()

        merged_agg = StudyAggregator(all_results)
        reporter = StudyReporter(output_dir)
        paths = reporter.write_all(
            merged_agg, f"merged_{ts}",
            skip_plots=args.no_plots,
            all_results=all_results,
        )

        # ── Cross-dataset heatmap ──────────────────────────────────────────
        if not args.no_plots and len(per_dataset_summaries) > 1:
            try:
                from benchmark.reporting.study_visualizer import StudyVisualizer
                heatmap_path = output_dir / "cross_dataset_heatmap.png"
                StudyVisualizer.plot_cross_dataset_heatmap(
                    per_dataset_summaries, heatmap_path
                )
                paths["cross_dataset_heatmap"] = str(heatmap_path)
            except Exception as _e:
                paths["viz_error"] = str(_e)

        # ── Narrative report ───────────────────────────────────────────────
        try:
            from benchmark.reporting.narrative_report import NarrativeReportGenerator
            narrative_path = output_dir / "narrative_report.txt"
            NarrativeReportGenerator().generate(per_dataset_summaries, narrative_path)
            paths["narrative_report"] = str(narrative_path)
            print("\n  NARRATIVE REPORT — cross-dataset story:")
            # Print a condensed version of the winner matrix
            _print_narrative_summary(per_dataset_summaries)
        except Exception as _e:
            print(f"  [warn] Narrative report: {_e}")

        total_elapsed = time.monotonic() - t0
        print(f"\n  UNIFIED REPORT — {len(all_results)} cells across {len(written_csvs)} datasets")
        print(f"  Total time: {total_elapsed:.1f}s")
        _print_summary(merged_agg)
        print(f"\n  Reports written to: {output_dir}")
        for name, path in sorted(paths.items()):
            if path and name != "viz_error":
                print(f"    {name:20s}: {path}")
        if "viz_error" in paths:
            print(f"  [warn] Visualization: {paths['viz_error']}")
        _trigger_report_generation(project_root)


class _FinalTestScheduler(Protocol):
    def run(
        self,
        cells: list[StudyCell],
        gold_dataset_path: str,
        evaluation_horizon: int,
    ) -> list[StudyRunResult]: ...


def _run_final_test_protocol(
    *,
    selection: ConfigurationSelection | None,
    scheduler: _FinalTestScheduler,
    configured_seeds: list[int],
    holdout_fraction: float,
    gold_dataset_path: str,
    evaluation_horizon: int,
    ollama_base_url: str,
) -> dict[str, object]:
    metadata: dict[str, object] = {
        "status": "not_requested" if holdout_fraction == 0.0 else "not_run",
        "holdout_fraction": holdout_fraction,
    }
    if holdout_fraction == 0.0:
        return metadata
    if selection is None:
        metadata["reason"] = "No successful validation cell was available."
        return metadata

    from benchmark.workload.study_aggregator import aggregate_final_test_results
    from benchmark.workload.study_matrix import build_final_test_cells

    selected = selection.result
    final_cells = build_final_test_cells(
        selected,
        seeds=configured_seeds,
        holdout_fraction=holdout_fraction,
        ollama_base_url=ollama_base_url,
    )
    print(
        f"\n  Final test: evaluating the validation winner on the untouched tail "
        f"for {len(final_cells)} configured seeds..."
    )
    final_results = scheduler.run(
        cells=final_cells,
        gold_dataset_path=gold_dataset_path,
        evaluation_horizon=evaluation_horizon,
    )
    metadata.update({
        "selected_validation_cell_id": selected.cell_id,
        "selected_validation_cell_ids": list(selection.validation_cell_ids),
        "validation_mean_composite_score": selection.mean_composite_score,
        "validation_successful_runs": selection.validation_runs,
        "validation_seeds": list(selection.validation_seeds),
    })
    metadata.update(aggregate_final_test_results(final_results, configured_seeds=configured_seeds))
    return metadata


def _build_study_evaluation_scope(
    dataset: GoldDataset,
    evaluation_horizon: int,
    holdout_fraction: float,
    query_window: tuple[float, float],
) -> tuple[list[GoldQuery], dict[str, str], list[str], dict[str, str | None]]:
    """Return the validation queries and memories available to retrieve them."""
    from benchmark.scenario.loader import GoldDatasetScenario

    scenario = GoldDatasetScenario(
        dataset,
        evaluation_horizon=evaluation_horizon,
        test_frac=holdout_fraction,
        query_start_fraction=query_window[0],
        query_end_fraction=query_window[1],
    )
    scored_queries: list[GoldQuery] = []
    injected_memories: dict[str, str] = {}
    query_user_ids: list[str] = []
    memory_user_ids: dict[str, str | None] = {}
    for day in scenario.active_days():
        if day >= scenario.total_days():
            continue
        day_queries = scenario.get_queries_for_day(day)
        scored_queries.extend(day_queries)
        query_user_ids.extend(query.user_id for query in day_queries)
        day_events = scenario.get_events_for_day(day)
        if day_events is not None:
            injected_memories.update(
                {event.id: event.content for event in day_events.memory_events}
            )
            memory_user_ids.update(
                {event.id: event.user_id for event in day_events.memory_events}
            )
    return scored_queries, injected_memories, query_user_ids, memory_user_ids


def _run_single_dataset(
    args: argparse.Namespace,
    gold_path: Path,
    phases: list[int],
    project_root: str,
    run_id: str | None = None,
    output_dir: Path | None = None,
) -> Path | None:
    """Run benchmark on one dataset and return path to the written grid CSV."""
    from benchmark.workload.profile import get_profile
    from benchmark.workload.study_aggregator import StudyAggregator, StudyReporter
    from benchmark.workload.study_matrix import DEFAULT_EMBEDDING_MODEL, StudyExpander
    from benchmark.workload.study_scheduler import StudyScheduler

    profile = get_profile(args.workload or "medium_qpd")
    evaluation_horizon = args.evaluation_horizon or profile.evaluation_horizon

    # Warn when --workload flag is non-default — different workloads evaluate
    # different day-ranges, producing incomparable recall/MRR numbers.
    if args.workload and args.workload != "medium_qpd":
        print(
            f"  [workload] Using '{args.workload}' (horizon={evaluation_horizon}d). "
            f"Results are NOT comparable to runs with a different --workload: "
            f"changing the horizon evaluates a different query subset."
        )

    # Use caller-provided run_id/output_dir when available so the banner and
    # the actual output files share the same identifier. Generate fresh values
    # only when called directly (e.g. from _run_multi_dataset).
    if run_id is None:
        run_id = uuid.uuid4().hex[:12]
    if output_dir is None:
        output_dir = Path(args.output_dir) / f"study_{run_id}"
        output_dir.mkdir(parents=True, exist_ok=True)

    scheduler = StudyScheduler(max_workers=args.workers, output_dir=str(output_dir), run_id=run_id)

    # Validate that the dataset is parseable before spending time on cell setup.
    # Empty or malformed files (e.g. squad_gold.json at 0 bytes) cause every cell
    # to fail with GoldDatasetError — catch this once and skip the whole dataset.
    try:
        from benchmark.gold.oracle import GoldOracle as _GoldOracle
        _preflight_ds = _GoldOracle().load_dataset(gold_path, scenario_name="preflight")
    except Exception as _e:
        print(f"\n  [skip] {gold_path.name}: cannot load dataset — {_e}")
        print(f"  [skip] Delete {gold_path} and re-run to regenerate it.")
        return None

    # ── Evaluation horizon: natural by default; explicit values are strict caps ─
    if args.evaluation_horizon is None and args.workload is None:
        natural_span = max(
            max((query.day for query in _preflight_ds.queries), default=0),
            max((events.day for events in _preflight_ds.events), default=0),
        ) + 1
        if natural_span != evaluation_horizon:
            print(
                f"  [horizon] using dataset natural span: {natural_span}d "
                f"(profile default {evaluation_horizon}d; pin with "
                "--evaluation-horizon or --workload to override)"
            )
        evaluation_horizon = natural_span

    # ── Evaluation horizon vs dataset coverage ───────────────────────────────
    total_query_count = len(_preflight_ds.queries)
    skipped_horizon_queries = sum(
        1 for query in _preflight_ds.queries if query.day >= evaluation_horizon
    )
    if skipped_horizon_queries:
        print(
            f"  [horizon] {skipped_horizon_queries}/{total_query_count} dataset queries "
            f"are outside the strict {evaluation_horizon}-day cap; they will not be scored."
        )

    validation_fraction = args.test_holdout_fraction
    final_test_fraction = args.final_test_holdout_fraction
    tuning_holdout_fraction = validation_fraction + final_test_fraction
    validation_start_fraction = (
        0.0 if tuning_holdout_fraction == 0.0 else 1.0 - tuning_holdout_fraction
    )
    validation_end_fraction = 1.0 - final_test_fraction
    (
        scored_queries,
        injected_memories,
        query_user_ids,
        memory_user_ids,
    ) = _build_study_evaluation_scope(
        _preflight_ds,
        evaluation_horizon,
        tuning_holdout_fraction,
        (validation_start_fraction, validation_end_fraction),
    )
    scored_query_count = len(scored_queries)
    if scored_query_count == 0:
        print(
            "  [skip] The selected horizon and validation window contain no scored queries.",
            file=sys.stderr,
        )
        return None

    allow_small_sample = getattr(args, "allow_small_sample", False)
    if scored_query_count < MIN_SCORED_QUERIES and not allow_small_sample:
        print(
            f"  [skip] only {scored_query_count} scored validation queries; at least "
            f"{MIN_SCORED_QUERIES} are required. Use --allow-small-sample only for a "
            "smoke run.",
            file=sys.stderr,
        )
        return None
    if scored_query_count < MIN_SCORED_QUERIES:
        sample_adequacy = "smoke_override"
        print(
            f"  [size] SMOKE OVERRIDE: {scored_query_count} scored validation queries "
            f"(<{MIN_SCORED_QUERIES}); results are not statistically meaningful."
        )
    else:
        sample_adequacy = "adequate"
        print(f"  [size] {scored_query_count} scored validation queries.")

    # ── Leakage check ────────────────────────────────────────────────────────
    from benchmark.evaluation.leakage_checker import LeakageChecker

    leakage = LeakageChecker(min_overlap_chars=15).check(
        [query.query for query in scored_queries],
        injected_memories,
        query_user_ids=query_user_ids,
        memory_user_ids=memory_user_ids,
    )
    leakage_metadata = {
        "status": "clean" if leakage.is_clean else "detected",
        "policy": args.leakage_policy,
        "leaked_queries": leakage.leaked_count,
        "total_queries": leakage.total_queries,
        "total_memories": len(injected_memories),
        "leakage_rate": leakage.leakage_rate,
    }
    leakage_symbol = "CLEAN" if leakage.is_clean else "WARNING"
    leakage_percent = leakage.leakage_rate * 100
    print(
        f"  [leakage] {leakage_symbol}: {leakage.leaked_count}/"
        f"{leakage.total_queries} scored queries overlap "
        f"{len(injected_memories)} injected memories ({leakage_percent:.1f}%)"
    )
    if not leakage.is_clean:
        print(
            f"\n  OVERLAP NOTE: {leakage_percent:.1f}% of scored queries overlap the "
            "injected memory corpus. This favors lexical strategies and is expected "
            "in retrieval benchmarks; weigh strategy gaps accordingly.\n",
            file=sys.stderr,
        )
        if args.leakage_policy == "fail":
            print(
                "  [skip] --leakage-policy fail: refusing dataset with query/corpus "
                "overlap (default policy: warn).",
                file=sys.stderr,
            )
            return None

    judge_model = (
        getattr(args, "judge_model", "")
        or os.environ.get("BENCHMARK_JUDGE_MODEL", "")
        or os.environ.get("BENCHMARK_LLM_MODEL", "")
    )
    judge_endpoint = args.ollama_url or ""
    judge_configured = bool(judge_model and judge_endpoint)
    gold_answer_query_count = sum(bool(query.gold_answer) for query in scored_queries)
    if not judge_configured:
        judge_status = "not_configured"
    elif gold_answer_query_count == 0:
        judge_status = "no_gold_answers"
    elif gold_answer_query_count < scored_query_count:
        judge_status = "partial_coverage"
    else:
        judge_status = "complete_coverage"
    judge_coverage = {
        "configured": judge_configured,
        "scored_queries": scored_query_count,
        "queries_with_gold_answer": gold_answer_query_count,
        "coverage": gold_answer_query_count / scored_query_count,
        "status": judge_status,
    }
    if judge_configured and gold_answer_query_count == 0:
        print(
            f"  [judge] configured, but 0/{scored_query_count} scored queries have "
            "gold answers; no judge scores will be produced."
        )
    elif judge_configured:
        print(
            f"  [judge] gold-answer coverage: {gold_answer_query_count}/"
            f"{scored_query_count} scored queries ({judge_coverage['coverage']:.1%})"
        )
    else:
        print("  [judge] not configured; answer-quality scores will be skipped.")

    requested_horizon = (
        args.evaluation_horizon
        if args.evaluation_horizon is not None
        else evaluation_horizon if args.workload else None
    )
    evaluation_metadata = {
        "requested_horizon": requested_horizon,
        "effective_horizon": evaluation_horizon,
        "scored_query_count": scored_query_count,
        "minimum_scored_queries": MIN_SCORED_QUERIES,
        "sample_adequacy": sample_adequacy,
        "judge_coverage": judge_coverage,
    }

    # Auto-detect which memory types actually exist in this dataset.
    # Running semantic_store/preference_store cells against a dataset that has zero
    # semantic/preference memories produces 0 recall — correct but misleading.
    # Only benchmark the types the dataset actually populated.
    effective_memory_types = _detect_memory_types(gold_path, args.memory_types)

    # ── Model filtering: --skip-models / --only-models / --skip-rerankers ────
    # All model lists come from YAML (configs/study_defaults.yaml).
    # Code has no hardcoded fallback lists — edit the YAML to change models.
    _base_local_models = getattr(args, "_yaml_local_models", None) or []
    _base_api_models   = getattr(args, "_yaml_api_models",   None) or []
    _base_rerankers    = getattr(args, "_yaml_rerankers",    None) or []

    if not _base_local_models and not _base_api_models:
        print(
            "  [warn] No embedding models configured. "
            "Add models to configs/study_defaults.yaml under embedding.local_models "
            "or use --study-config to point at your config file."
        )

    # YAML skip list is pre-merged into the effective skip set (CLI --skip-models appends)
    _yaml_skip  = [m.lower() for m in getattr(args, "_yaml_skip_models", [])]
    _skip_models = list({m.lower() for m in getattr(args, "skip_models", [])} | set(_yaml_skip))
    _only_models    = [m.lower() for m in getattr(args, "only_models", [])]
    _skip_rerankers = [r.lower() for r in getattr(args, "skip_rerankers", [])]

    def _filter_models(models: list[str]) -> list[str]:
        """Apply --skip-models and --only-models filters."""
        if _only_models:
            return [m for m in models if m.lower() in _only_models
                    or m.split("/")[-1].lower() in _only_models]
        if _skip_models:
            return [m for m in models if m.lower() not in _skip_models
                    and m.split("/")[-1].lower() not in _skip_models]
        return models

    def _filter_rerankers(rerankers: list[str]) -> list[str]:
        if _skip_rerankers:
            return [r for r in rerankers if r.lower() not in _skip_rerankers
                    and r.split("/")[-1].lower() not in _skip_rerankers]
        return rerankers

    effective_local_models  = _filter_models(_base_local_models)

    # api_models require BENCHMARK_OPENAI_BASE_URL — skip early with a clear message rather
    # than letting each cell fail individually with a RuntimeError.
    _api_base_url = os.environ.get("BENCHMARK_OPENAI_BASE_URL", "").strip()
    _raw_api_models = _filter_models(_base_api_models)
    if _raw_api_models and not _api_base_url:
        print(
            f"  [skip] api_models ({_raw_api_models}) skipped — "
            "BENCHMARK_OPENAI_BASE_URL not set in .env. "
            "Set it to https://api.openai.com/v1 or http://localhost:11434/v1 to enable."
        )
        effective_api_models = []
    else:
        effective_api_models = _raw_api_models

    effective_ollama_models: list[str] = []   # Ollama connects via api_models + BENCHMARK_OPENAI_BASE_URL
    effective_rerankers     = _filter_rerankers(_base_rerankers)

    # CrossEncoder reranking requires CUDA — MPS and CPU hang on macOS ARM.
    # Auto-remove neural rerankers when CUDA is unavailable; keep "none" baseline.
    try:
        from benchmark.memory.strategies.llm_rerank_strategy import _CE_AVAILABLE as _CE_OK
        from benchmark.resources.hw_probe import DEVICE as _CE_DEVICE
    except Exception:
        _CE_OK, _CE_DEVICE = False, "unknown"
    if not _CE_OK:
        _neural = [r for r in effective_rerankers if r.lower() != "none"]
        if _neural:
            print(f"  [skip] CrossEncoder rerankers {_neural} require CUDA — not available on {_CE_DEVICE}.")
            print("         Phase 5 will run the 'none' baseline only.")
            effective_rerankers = [r for r in effective_rerankers if r.lower() == "none"]

    all_effective = effective_local_models + effective_api_models
    if all_effective != _base_local_models + _base_api_models:
        print(f"  [filter] Embedding models: {all_effective}")
    if effective_rerankers != _base_rerankers:
        print(f"  [filter] Reranker models:  {effective_rerankers}")

    # ── Multi-seed support ───────────────────────────────────────────────────
    seeds = getattr(args, "seeds", None) or [getattr(args, "seed", 42)]
    if len(seeds) > 1:
        print(f"  Statistical mode: {len(seeds)} seeds → {len(seeds)}x cells per phase")
        print(f"  Seeds: {seeds}")

    # Shared expander used for phase headers (seed doesn't affect phase structure)
    expander = StudyExpander(
        memory_types=effective_memory_types,
        ollama_base_url=args.ollama_url or "",
        workload_profile=args.workload or "medium_qpd",
        test_holdout_fraction=tuning_holdout_fraction,
        query_start_fraction=validation_start_fraction,
        query_end_fraction=validation_end_fraction,
        seed=getattr(args, "seed", 42),
    )

    all_results = []
    # Phase seeds: updated after each phase from actual results.
    # strategy and embedding_model+backend always come from the same row —
    # never mixed from separate rankings.
    from benchmark.workload.study_matrix import DEFAULT_EMBEDDING_BACKEND
    best_embedding_model: str = DEFAULT_EMBEDDING_MODEL
    best_embedding_backend: str = DEFAULT_EMBEDDING_BACKEND
    best_bm25_weight: float | None = None   # unknown until Phase 3 runs
    best_strategy: str = "bm25"             # valid: Phase 1 sweeps bm25
    t_total = time.monotonic()

    for phase_num in phases:
        _print_phase_header(phase_num, expander, best_embedding_model, best_embedding_backend, best_strategy)

        phase_results = []
        for seed_i, seed_val in enumerate(seeds):
            seed_expander = StudyExpander(
                memory_types=effective_memory_types,
                ollama_base_url=args.ollama_url or "",
                workload_profile=args.workload or "medium_qpd",
                test_holdout_fraction=tuning_holdout_fraction,
                query_start_fraction=validation_start_fraction,
                query_end_fraction=validation_end_fraction,
                seed=seed_val,
            )

            if phase_num == 3:
                # Phase 3: broad hybrid weight sweep → find best region → fine zoom
                if len(seeds) > 1:
                    print(f"  Seed {seed_val} ({seed_i+1}/{len(seeds)})")
                seed_results = _run_phase3_two_stage(
                    seed_expander, scheduler,
                    best_embedding_model, best_embedding_backend,
                    gold_path, evaluation_horizon,
                    test_holdout_fraction=tuning_holdout_fraction,
                    query_start_fraction=validation_start_fraction,
                    query_end_fraction=validation_end_fraction,
                )
                phase_results.extend(seed_results)
                continue

            if phase_num == 4:
                # Phase 4: broad λ sweep → show response curve → fine zoom around optimum
                if len(seeds) > 1:
                    print(f"  Seed {seed_val} ({seed_i+1}/{len(seeds)})")
                if best_bm25_weight is not None:
                    print(f"  Seeding Phase 4 with bm25_weight={best_bm25_weight:.2f} from Phase 3")
                seed_results = _run_phase4_two_stage(
                    seed_expander, scheduler, best_strategy,
                    best_embedding_model, best_embedding_backend,
                    gold_path, evaluation_horizon,
                    best_bm25_weight=best_bm25_weight,
                    patience=getattr(args, "early_stop_patience", 3),
                )
                phase_results.extend(seed_results)
                continue

            cells = _get_phase_cells(
                phase_num, seed_expander,
                best_embedding_model, best_embedding_backend,
                best_bm25_weight, best_strategy,
                local_models=effective_local_models,
                ollama_models=effective_ollama_models,
                api_models=effective_api_models,
                reranker_models=effective_rerankers,
            )
            if not cells:
                print(f"  [skip] No cells generated for phase {phase_num}.")
                continue

            # Phase 5 fast path: BM25 rankings for the same corpus snapshot,
            # user, and query are identical across reranker cells. Pre-compute them
            # once and cache them — each CrossEncoder cell reuses the same candidates
            # without re-running BM25. Saves (N_rerankers - 1) × BM25_time ≈ 40s.
            if phase_num == 5:
                _inject_bm25_candidate_cache(cells, str(gold_path), evaluation_horizon)

            if len(seeds) > 1:
                desc = seed_expander.describe(cells)
                print(f"  Seed {seed_val} ({seed_i+1}/{len(seeds)}): {desc['total_cells']} cells")
            else:
                desc = seed_expander.describe(cells)
                print(f"  Cells: {desc['total_cells']}")
                _print_phase_desc(desc)

            seed_results = scheduler.run(
                cells=cells,
                gold_dataset_path=str(gold_path),
                evaluation_horizon=evaluation_horizon,
            )
            phase_results.extend(seed_results)

        if not phase_results:
            continue
        elapsed = time.monotonic() - t_total
        ok = sum(1 for r in phase_results if r.success)

        try:
            from benchmark.memory.strategies.bm25_strategy import _BM25_CORPUS_CACHE
            from benchmark.memory.strategies.embeddings_strategy import (
                _INDEX_CACHE,
                _INDEX_CACHE_MAX_BYTES,
                _index_cache_bytes,
                index_cache_stats,
            )
            _stats = index_cache_stats()
            cache_info = (f"  embed-cache={len(_INDEX_CACHE)} entries "
                          f"{_index_cache_bytes() / 1048576:.0f}/"
                          f"{_INDEX_CACHE_MAX_BYTES / 1048576:.0f} MB "
                          f"(hits={_stats['hits']} misses={_stats['misses']} "
                          f"evictions={_stats['evictions']})  "
                          f"bm25-cache={len(_BM25_CORPUS_CACHE)} entries")
        except Exception:
            cache_info = ""

        print(f"\n  Phase {phase_num} done: {ok}/{len(phase_results)} success in {elapsed:.1f}s{cache_info}")

        all_results.extend(phase_results)
        phase_agg = StudyAggregator(all_results, dataset_name=gold_path.stem)
        recs = phase_agg.study_summary().get("recommendations", {})
        _bw = recs.get("best_bm25_weight")
        if _bw is not None:
            best_bm25_weight = _bw

        # Runtime seeds must be a compatible tuple from one successful row;
        # report recommendations rank each dimension independently.
        seed_selection = StudyAggregator(
            phase_results, dataset_name=gold_path.stem
        ).best_configuration_by_mean()
        if seed_selection is not None:
            selected = seed_selection.result
            if selected.retrieval_strategy:
                best_strategy = selected.retrieval_strategy
            if selected.embedding_model:
                best_embedding_model = selected.embedding_model
            if selected.embedding_backend:
                best_embedding_backend = selected.embedding_backend

        _bw_str = f"{best_bm25_weight:.2f}" if best_bm25_weight is not None else "—"
        _em_str = best_embedding_model.split('/')[-1] if best_embedding_model else "—"
        _eb_str = best_embedding_backend[:2] if best_embedding_backend else "—"
        print(f"  → Next phase seed: strategy={best_strategy}  "
              f"embed={_em_str}({_eb_str})  "
              f"bm25w={_bw_str}")

    total_elapsed = time.monotonic() - t_total
    print(f"\n{'=' * 60}")
    print(f"  {gold_path.name}: {len(all_results)} cells in {total_elapsed:.1f}s  "
          f"(success: {sum(1 for r in all_results if r.success)})")

    agg = StudyAggregator(all_results, dataset_name=gold_path.stem)
    reporter = StudyReporter(output_dir)
    selection = agg.best_configuration_by_mean() if final_test_fraction > 0.0 else None
    final_test_metadata = _run_final_test_protocol(
        selection=selection,
        scheduler=scheduler,
        configured_seeds=seeds,
        holdout_fraction=final_test_fraction,
        gold_dataset_path=str(gold_path),
        evaluation_horizon=evaluation_horizon,
        ollama_base_url=args.ollama_url or "",
    )
    judge_coverage["observed_judge_query_evaluations"] = sum(
        getattr(result, "llm_judge_queries", 0) for result in all_results
    )
    evaluation_metadata["study_cell_count"] = len(all_results)
    run_metadata = {
        "dataset_path": str(gold_path.resolve()),
        "dataset_fingerprint": sha256(gold_path.read_bytes()).hexdigest()[:16],
        "leakage": leakage_metadata,
        "evaluation": evaluation_metadata,
        "validation_holdout_fraction": validation_fraction,
        "final_test": final_test_metadata,
    }
    paths = reporter.write_all(
        agg,
        run_id,
        skip_plots=args.no_plots,
        all_results=all_results,
        run_metadata=run_metadata,
    )
    _print_summary(agg)

    # ── Export benchmark_results/leaderboards.json ────────────────────────────
    # Converts study_aggregator output into the canonical leaderboard format so
    # benchmark_results/ always reflects the most recent real run.
    try:
        _lb_path = _write_leaderboards_json(agg, gold_path.stem, run_id)
        if _lb_path:
            paths["leaderboards_json"] = str(_lb_path)
    except Exception as _lb_err:
        print(f"  [warn] leaderboards.json export failed: {_lb_err}")

    csv_path = paths.get("grid_csv")
    if csv_path:
        csv_path = str(_rename_csv_descriptively(Path(csv_path)))
        paths["grid_csv"] = csv_path

    print(f"\n  Reports written to: {output_dir}")
    for name, path in sorted(paths.items()):
        if path and name != "viz_error":
            print(f"    {name:20s}: {path}")
    if "viz_error" in paths:
        print(f"  [warn] Visualization failed: {paths['viz_error']}")

    _trigger_report_generation(project_root)
    return Path(csv_path) if csv_path else None


def _print_phase_header(
    phase_num: int,
    expander: StudyExpander,
    best_embed: str,
    best_backend: str,
    best_strategy: str,
) -> None:
    sep = "─" * 60
    _em = (best_embed or "—").split('/')[-1]
    _eb = (best_backend or "—")[:2]
    short = f"{_em}({_eb})"
    labels = {
        1: "PHASE 1 — BM25 + Recency Baselines",
        2: "PHASE 2 — Semantic Embedding-Model Comparison",
        3: f"PHASE 3 — Hybrid Weight Sweep  (model: {short})",
        4: f"PHASE 4 — Temporal/Decay Sweep  (strategy: {best_strategy}, model: {short})",
        5: f"PHASE 5 — Reranker Comparison  (model: {short})",
    }
    print(f"\n{sep}")
    print(f"  {labels.get(phase_num, f'PHASE {phase_num}')}")
    print(sep)


def _get_phase_cells(
    phase_num: int,
    expander: StudyExpander,
    best_embed: str,
    best_backend: str,
    best_bm25w: float | None,
    best_strategy: str,
    local_models: list[str] | None = None,
    ollama_models: list[str] | None = None,
    api_models: list[str] | None = None,
    reranker_models: list[str] | None = None,
) -> list[StudyCell]:
    if phase_num == 1:
        return expander.phase_bm25_baseline()
    elif phase_num == 2:
        return expander.phase_embedding_model_comparison(
            local_models=local_models,
            ollama_models=ollama_models,
            api_models=api_models,
        )
    elif phase_num == 3:
        return expander.phase_hybrid_weight_sweep(
            best_embedding_model=best_embed,
            best_embedding_backend=best_backend,
        )
    elif phase_num == 4:
        return expander.phase_decay_lambda_sweep(
            best_strategy=best_strategy,
            best_embedding_model=best_embed,
            best_embedding_backend=best_backend,
            bm25_weight=best_bm25w,
        )
    elif phase_num == 5:
        return expander.phase_reranker_comparison(
            best_embedding_model=best_embed,
            best_embedding_backend=best_backend,
            reranker_models=reranker_models,
        )
    return []


def _response_curve(
    label: str,
    param_name: str,
    points: Sequence[tuple[float | None, float]],
    per_type: Mapping[str, Sequence[tuple[float | None, float]]] | None = None,
) -> None:
    """Print an ASCII response curve for a parameter sweep.

    points:   list of (param_value, mean_recall_across_types) — the aggregate curve.
    per_type: optional dict of memory_type → [(param_value, recall)] for per-type breakdown.
    """
    if not points:
        return
    recalls = [r for _, r in points]
    lo, hi = min(recalls), max(recalls)
    span = hi - lo or 1e-9
    height = 5
    width = len(points)

    print(f"\n  {label} — response curve ({param_name})  [mean recall across all memory types]")
    # Print rows top→bottom
    for row in range(height, -1, -1):
        threshold = lo + (row / height) * span
        if row == height:
            print(f"  {hi:.4f} |", end="")
        elif row == 0:
            print(f"  {lo:.4f} |", end="")
        else:
            print("         |", end="")
        for _, recall in points:
            dot = "●" if recall >= threshold - span / height / 2 else " "
            print(f" {dot}", end="")
        print()
    print("         +" + "──" * width)
    # x-axis labels (every other point to avoid crowding)
    print("          ", end="")
    for i, (pv, _) in enumerate(points):
        if i % 2 == 0:
            print("none" if pv is None else f"{pv:<4.4g}", end=" ")
        else:
            print("     ", end="")
    print()

    best_pv, best_mean = max(points, key=lambda x: x[1])
    best_label = "none" if best_pv is None else str(best_pv)
    print(f"  Best: {param_name}={best_label}  mean_recall={best_mean:.4f}  (averaged across memory types)")

    # Per-type breakdown at the best param value — shows the real per-type numbers
    if per_type:
        print(f"  Per-type recall at {param_name}={best_pv}:")
        for mem_type, type_points in sorted(per_type.items()):
            at_best = {None if pv is None else round(pv, 4): r for pv, r in type_points}
            best_key = None if best_pv is None else round(best_pv, 4)
            r = at_best.get(best_key)
            if r is not None:
                print(f"    {mem_type:15s}  recall={r:.4f}")


def _best_param_from_results(results: list[StudyRunResult], param_attr: str) -> float | None:
    """Return the param value of the single highest-recall successful result."""
    ok = [r for r in results if r.success]
    if not ok:
        return None
    best = max(ok, key=lambda r: r.recall_at_k)
    return getattr(best, param_attr, None)


def _inject_bm25_candidate_cache(
    cells: list[StudyCell], gold_path: str, evaluation_horizon: int
) -> None:
    """Pre-compute full BM25 rankings for Phase 5 user/query pairs.

    Cache entries are bound to the exact ordered corpus snapshot, user, and query.
    Keeping full BM25 rankings here lets each strategy apply its configured
    reranker_top_n consistently on a cache hit.

    Cells whose retrieval_strategy != "llm_rerank" are unaffected.
    """
    from datetime import datetime as _dtnow
    from pathlib import Path as _Path

    from benchmark.gold.oracle import GoldOracle as _GoldOracle
    from benchmark.memory.strategies.bm25_strategy import BM25Strategy as _BM25Cls
    from benchmark.memory.strategies.llm_rerank_strategy import (
        _BM25_CANDIDATE_CACHE,
        _bm25_corpus_fingerprint,
    )
    from benchmark.models.memory_event import MemoryEvent as _MemEv
    from benchmark.models.memory_event import MemoryType as _MemTy

    try:
        gd = _GoldOracle().load_dataset(_Path(gold_path), scenario_name="phase5fast")
    except Exception as exc:
        print(
            "  [phase5-fast] BM25 precompute unavailable; cells will retrieve candidates "
            f"normally ({type(exc).__name__})"
        )
        return

    all_mems = [
        _MemEv(id=e.id, user_id=e.user_id, type=e.type or _MemTy.EPISODIC,
               content=e.content, timestamp=_dtnow.now(), importance=e.importance,
               task_id=e.task_id)
        for day in gd.events for e in day.memory_events
    ]

    bm25 = _BM25Cls()
    bm25.index(all_mems)

    # Keep duplicate query text separate when it belongs to different users.
    _bm25_cache: dict[tuple[str | None, str], list[tuple[str, float]]] = {}
    for q in gd.queries:
        query_key = (q.user_id, q.query)
        if query_key not in _bm25_cache:
            _bm25_cache[query_key] = bm25.retrieve(
                q.query, top_k=len(all_mems), user_id=q.user_id
            )

    _corpus_hash = _bm25_corpus_fingerprint(all_mems)
    _BM25_CANDIDATE_CACHE.clear()
    _BM25_CANDIDATE_CACHE[_corpus_hash] = _bm25_cache
    print(
        f"  [phase5-fast] BM25 candidates pre-computed for {len(_bm25_cache)} "
        f"user/query pairs → corpus snapshot {_corpus_hash[:12]}"
    )


def _run_phase3_fast_sweep(
    best_embed: str,
    gold_path: Path,
    memory_types: list[str],
    weights: list[float],
    stage: str,
    best_backend: str = "sentence-transformers",
    evaluation_horizon: int | None = None,
    test_holdout_fraction: float = 0.0,
    query_start_fraction: float = 0.0,
    query_end_fraction: float = 1.0,
) -> list[StudyRunResult]:
    """Cache per-query retrieval rankings, then vary only the RRF weight.

    Each query uses the memory snapshot available on its day. Its BM25 and
    embedding rankings are computed once and reused across the candidate
    weights, preserving the scenario runner's chronological visibility rules.
    """
    import heapq as _hq
    import statistics as _stats
    from datetime import datetime as _dt
    from pathlib import Path as _Path

    from benchmark.evaluation.precision import StandardPrecisionEvaluator as _PrecEv
    from benchmark.evaluation.ranking import MRREvaluator as _MRREv
    from benchmark.evaluation.recall import RecallEvaluator as _RecallEv
    from benchmark.gold.oracle import GoldOracle as _GoldOracle
    from benchmark.gold.schema import GoldQuery as _GoldQuery
    from benchmark.memory.interfaces.retrieval_strategy import (
        RetrievalStrategy as _RetrievalStrategy,
    )
    from benchmark.memory.long_term.episodic_store import EpisodicStore as _EpStore
    from benchmark.memory.long_term.preference_store import PreferenceStore as _PrefStore
    from benchmark.memory.long_term.semantic_store import SemanticStore as _SemStore
    from benchmark.memory.strategies.bm25_strategy import BM25Strategy as _BM25Cls
    from benchmark.memory.strategies.embeddings_strategy import (
        EmbeddingsStrategy as _LocalEmbed,
    )
    from benchmark.scenario.loader import GoldDatasetScenario as _GoldScenario
    if best_backend == "api":
        from benchmark.memory.strategies.api_embeddings_strategy import (
            ApiEmbeddingsStrategy as _Embed,
        )
    from benchmark.models.memory_event import MemoryEvent as _MemEvCls
    from benchmark.models.memory_event import MemoryType as _MemTy
    from benchmark.workload.study_matrix import DEFAULT_DECAY, StudyCell
    from benchmark.workload.study_scheduler import StudyRunResult

    _STORE_CLS = {"episodic": _EpStore, "semantic": _SemStore, "preference": _PrefStore}
    _ACCEPTED = {
        "episodic": {_MemTy.EPISODIC},
        "semantic": {_MemTy.SEMANTIC},
        "preference": {_MemTy.PREFERENCE},
    }

    try:
        gd = _GoldOracle().load_dataset(_Path(gold_path), scenario_name="phase3fast")
    except Exception as _e:
        print(f"  [phase3-fast] Failed to load dataset: {_e} — falling back to cell-based sweep")
        return []

    scenario = _GoldScenario(
        gd,
        evaluation_horizon=evaluation_horizon,
        test_frac=test_holdout_fraction,
        query_start_fraction=query_start_fraction,
        query_end_fraction=query_end_fraction,
    )
    injectable_memories_by_day: dict[int, list[_MemEvCls]] = {}
    scored_queries_by_day: dict[int, list[_GoldQuery]] = {}
    for day in scenario.active_days():
        if day >= scenario.total_days():
            continue
        day_events = scenario.get_events_for_day(day)
        if day_events is not None:
            injectable_memories_by_day[day] = [
                _MemEvCls(
                    id=event.id,
                    user_id=event.user_id,
                    type=event.type or _MemTy.EPISODIC,
                    content=event.content,
                    timestamp=_dt.now(),
                    importance=event.importance,
                    task_id=event.task_id,
                )
                for event in day_events.memory_events
            ]
        day_queries = scenario.get_queries_for_day(day)
        if day_queries:
            scored_queries_by_day[day] = day_queries

    scored_queries = [query for queries in scored_queries_by_day.values() for query in queries]
    if not scored_queries:
        return []

    # Shared strategy instances; the corpus is indexed per memory type inside
    # the loop below. Both index caches are keyed by corpus hash, so the broad
    # and fine sweep stages reuse each other's per-type indexes.
    bm25_strat = _BM25Cls()
    local_embed_strat: _LocalEmbed | None = None
    if best_backend == "api":
        embed_strat: _RetrievalStrategy = _Embed(model_name=best_embed)
    else:
        local_embed_strat = _LocalEmbed(model_name=best_embed)
        embed_strat = local_embed_strat

    if local_embed_strat is not None:
        # Pre-warm local query embeddings in one batch call.
        unique_queries = list({query.query for query in scored_queries})
        try:
            local_embed_strat.encode_batch(unique_queries)
            for q_text in unique_queries:
                import hashlib as _hl
                qh = _hl.md5(q_text.encode()).hexdigest()
                if qh not in local_embed_strat._query_embedding_cache:
                    emb = local_embed_strat._model.encode(q_text, convert_to_tensor=False, normalize_embeddings=True)
                    local_embed_strat._query_embedding_cache[qh] = emb
        except Exception:
            pass

    RRF_K = 60
    SUB_K = 40  # over-fetch before RRF

    results = []
    _recall_ev = _RecallEv(top_k=10)
    _mrr_ev = _MRREv(top_k=10)
    _prec_ev = _PrecEv(top_k=10)
    dataset_memory_types = {
        event.type or _MemTy.EPISODIC
        for day_events in gd.events
        for event in day_events.memory_events
    }

    for mem_type in memory_types:
        _accepted = _ACCEPTED.get(mem_type, {_MemTy.EPISODIC})
        if not dataset_memory_types.intersection(_accepted):
            continue

        # Rebuild the retriever view at each query day. This mirrors the scenario
        # runner: inject that day's eligible events first, then score only that
        # day's validation queries against memories available so far.
        ranked_queries: list[
            tuple[
                _GoldQuery,
                list[tuple[str, float]],
                list[tuple[str, float]],
            ]
        ] = []
        active_memories: list[_MemEvCls] = []
        for day in scenario.active_days():
            if day >= scenario.total_days():
                continue
            active_memories.extend(injectable_memories_by_day.get(day, []))
            day_queries = scored_queries_by_day.get(day, [])
            if not day_queries:
                continue

            day_type_memories = [memory for memory in active_memories if memory.type in _accepted]
            if day_type_memories:
                bm25_strat.index(day_type_memories)
                embed_strat.index(day_type_memories)

            for query in day_queries:
                if day_type_memories:
                    bm25_ranked = bm25_strat.retrieve(
                        query.query, SUB_K, user_id=query.user_id
                    )
                    embed_ranked = embed_strat.retrieve(
                        query.query, SUB_K, user_id=query.user_id
                    )
                else:
                    bm25_ranked = []
                    embed_ranked = []
                ranked_queries.append((query, bm25_ranked, embed_ranked))

        for bm25_w in weights:
            per_query_recalls, per_query_mrrs, per_query_precs = [], [], []
            per_query_p1s: list[float] = []
            rrf_latencies_ms: list[float] = []
            for query, bm25_ranked, embed_ranked in ranked_queries:
                gold_ids = set(query.expected.memory_ids)

                _t0 = time.perf_counter()
                # RRF fusion with this weight
                scores: dict[str, float] = {}
                for rank, (mid, _) in enumerate(bm25_ranked):
                    scores[mid] = scores.get(mid, 0.0) + bm25_w / (RRF_K + rank + 1)
                for rank, (mid, _) in enumerate(embed_ranked):
                    scores[mid] = scores.get(mid, 0.0) + (1 - bm25_w) / (RRF_K + rank + 1)
                top10 = [mid for mid, _ in _hq.nlargest(10, scores.items(), key=lambda x: x[1])]
                rrf_latencies_ms.append((time.perf_counter() - _t0) * 1000)

                if gold_ids:
                    per_query_recalls.append(len(set(top10) & gold_ids) / len(gold_ids))
                    mrr_val = next((1.0/(i+1) for i, mid in enumerate(top10) if mid in gold_ids), 0.0)
                    per_query_mrrs.append(mrr_val)
                    per_query_precs.append(len(set(top10) & gold_ids) / 10)
                    per_query_p1s.append(1.0 if top10 and top10[0] in gold_ids else 0.0)

            if not per_query_recalls:
                continue
            recall_k = _stats.mean(per_query_recalls)
            mrr = _stats.mean(per_query_mrrs)
            precision_k = _stats.mean(per_query_precs)
            rrf_latencies_ms.sort()
            _lat_p50 = rrf_latencies_ms[int(len(rrf_latencies_ms) * 0.50)] if rrf_latencies_ms else 0.0
            _lat_p90 = rrf_latencies_ms[int(len(rrf_latencies_ms) * 0.90)] if rrf_latencies_ms else 0.0
            _lat_p99 = rrf_latencies_ms[int(len(rrf_latencies_ms) * 0.99)] if rrf_latencies_ms else 0.0

            # Build a synthetic StudyRunResult with correct fields
            cell = StudyCell(
                memory_type=mem_type, retrieval_strategy="hybrid",
                decay=DEFAULT_DECAY, workload_profile="medium_qpd",
                embedding_model=best_embed, embedding_backend=best_backend,
                bm25_weight=bm25_w, reranker_model="none",
                study_phase="phase3_hybrid_weight",
            )
            r = StudyRunResult(
                cell_id=cell.cell_id, run_id="fast3",
                memory_type=mem_type, retrieval_strategy="hybrid",
                decay_policy="none", lambda_value=0.0, pruning_threshold=0.0,
                workload_profile="medium_qpd", seed=42,
                recall_at_k=round(recall_k, 4),
                precision_at_k=round(precision_k, 4),
                mrr=round(mrr, 4),
                ndcg=0.0,
                precision_at_1=round(_stats.mean(per_query_p1s), 4) if per_query_p1s else 0.0,
                contamination_rate=round(1 - precision_k, 4),
                # Record the queries actually evaluated; dataset attribution comes
                # from the explicit dataset_name column added by StudyAggregator.
                total_queries=len(ranked_queries),
                correct_recalls=sum(1 for rec in per_query_recalls if rec > 0),
                duration_seconds=round(sum(rrf_latencies_ms) / 1000.0, 3),
                platform=sys.platform,
                latency_p50_ms=round(_lat_p50, 3),
                latency_p90_ms=round(_lat_p90, 3),
                latency_p99_ms=round(_lat_p99, 3),
                success=True,
                study_phase="phase3_hybrid_weight",
                embedding_model=best_embed,
                embedding_backend=best_backend,
                bm25_weight=bm25_w,
            )
            results.append(r)

    return results


def _run_phase3_two_stage(
    expander: StudyExpander,
    scheduler: StudyScheduler,
    best_embed: str,
    best_backend: str,
    gold_path: Path,
    evaluation_horizon: int,
    test_holdout_fraction: float = 0.0,
    query_start_fraction: float = 0.0,
    query_end_fraction: float = 1.0,
) -> list[StudyRunResult]:
    """Phase 3: broad BM25-weight sweep (0.0…1.0 step 0.1) → fine zoom.

    Stage 1: 11-point sweep reveals the full BM25/semantic tradeoff curve.
    Stage 2: 9-point 0.05-step zoom ±0.20 around the Stage-1 optimum.
    After each stage the response curve is printed so the researcher can see
    whether the optimum is sharp or flat.
    """
    all_results = []
    _mem_types = expander._mem_types if hasattr(expander, "_mem_types") else ["episodic", "semantic", "preference"]

    # ── Fast-path: "compute once, vary weight" ───────────────────────────────
    # For each memory type and query-day snapshot, BM25 and embedding rankings
    # are shared across candidate weights; only RRF fusion changes. Retrieval
    # still observes the scenario's day-by-day memory availability.
    _broad_weights = [round(i * 0.1, 1) for i in range(11)]   # 0.0..1.0 step 0.1
    _fast_broad = _run_phase3_fast_sweep(
        best_embed,
        gold_path,
        _mem_types,
        _broad_weights,
        "broad",
        best_backend=best_backend,
        evaluation_horizon=evaluation_horizon,
        test_holdout_fraction=test_holdout_fraction,
        query_start_fraction=query_start_fraction,
        query_end_fraction=query_end_fraction,
    )
    if _fast_broad:
        all_results.extend(_fast_broad)
        import statistics as _stat
        from collections import defaultdict as _dd

        # Build response curve from fast results
        fast_by_w: dict[float, list[float]] = _dd(list)
        fast_by_w_per_type: dict[str, dict[float, list[float]]] = _dd(lambda: _dd(list))
        for r in _fast_broad:
            if r.success:
                w = round(r.bm25_weight, 2)
                fast_by_w[w].append(r.recall_at_k)
                fast_by_w_per_type[r.memory_type][w].append(r.recall_at_k)

        broad_curve = sorted([(w, _stat.mean(v)) for w, v in fast_by_w.items()])
        broad_per_type = {mt: sorted([(w, _stat.mean(v)) for w, v in wm.items()]) for mt, wm in fast_by_w_per_type.items()}
        _response_curve("Phase 3 fast-broad", "bm25_weight", broad_curve, per_type=broad_per_type)

        best_broad_w = max(broad_curve, key=lambda x: x[1])[0] if broad_curve else 0.5
        print(f"\n  Stage 2 (fine, fast): ±0.20 around bm25_weight={best_broad_w:.2f} step 0.05")

        _fine_weights = sorted(set(
            round(max(0.0, min(1.0, best_broad_w + step * 0.05)), 2)
            for step in range(-4, 5)
        ))
        _fast_fine = _run_phase3_fast_sweep(
            best_embed,
            gold_path,
            _mem_types,
            _fine_weights,
            "fine",
            best_backend=best_backend,
            evaluation_horizon=evaluation_horizon,
            test_holdout_fraction=test_holdout_fraction,
            query_start_fraction=query_start_fraction,
            query_end_fraction=query_end_fraction,
        )
        if _fast_fine:
            all_results.extend(_fast_fine)
            fast_by_w2: dict[float, list[float]] = _dd(list)
            fast_by_w2_per_type: dict[str, dict[float, list[float]]] = _dd(lambda: _dd(list))
            for r in _fast_fine:
                if r.success:
                    w = round(r.bm25_weight, 2)
                    fast_by_w2[w].append(r.recall_at_k)
                    fast_by_w2_per_type[r.memory_type][w].append(r.recall_at_k)
            fine_curve = sorted([(w, _stat.mean(v)) for w, v in fast_by_w2.items()])
            fine_per_type = {mt: sorted([(w, _stat.mean(v)) for w, v in wm.items()]) for mt, wm in fast_by_w2_per_type.items()}
            _response_curve("Phase 3 fast-fine", "bm25_weight", fine_curve, per_type=fine_per_type)
        return all_results

    # ── Fallback: original cell-based sweep (if fast sweep unavailable) ───────
    print("  Stage 1 (broad): BM25 weight 0.0…1.0 step 0.1")
    broad_cells = expander.phase_hybrid_weight_sweep(
        best_embedding_model=best_embed,
        best_embedding_backend=best_backend,
        stage="broad",
    )
    broad_results = scheduler.run(
        cells=broad_cells,
        gold_dataset_path=str(gold_path),
        evaluation_horizon=evaluation_horizon,
    )
    all_results.extend(broad_results)

    # Aggregate by bm25_weight → mean recall for the response curve
    import statistics as _stats
    from collections import defaultdict
    by_w: dict[float, list[float]] = defaultdict(list)
    by_w_per_type: dict[str, dict[float, list[float]]] = defaultdict(lambda: defaultdict(list))
    for r in broad_results:
        if r.success:
            w = round(r.bm25_weight, 2)
            by_w[w].append(r.recall_at_k)
            by_w_per_type[r.memory_type][w].append(r.recall_at_k)
    broad_curve = sorted(
        [(w, _stats.mean(recalls)) for w, recalls in by_w.items()],
        key=lambda x: x[0],
    )
    broad_per_type = {
        mt: sorted([(w, _stats.mean(rs)) for w, rs in wmap.items()])
        for mt, wmap in by_w_per_type.items()
    }
    _response_curve("Phase 3 broad", "bm25_weight", broad_curve, per_type=broad_per_type)

    best_broad_w = max(broad_curve, key=lambda x: x[1])[0] if broad_curve else 0.5

    # ── Stage 2: fine zoom ───────────────────────────────────────────────────
    print(f"\n  Stage 2 (fine): ±0.20 around bm25_weight={best_broad_w:.2f} step 0.05")
    fine_cells = expander.phase_hybrid_weight_sweep(
        best_embedding_model=best_embed,
        best_embedding_backend=best_backend,
        stage="fine",
        fine_around=best_broad_w,
    )
    fine_results = scheduler.run(
        cells=fine_cells,
        gold_dataset_path=str(gold_path),
        evaluation_horizon=evaluation_horizon,
    )
    all_results.extend(fine_results)

    by_w2: dict[float, list[float]] = defaultdict(list)
    by_w2_per_type: dict[str, dict[float, list[float]]] = defaultdict(lambda: defaultdict(list))
    for r in fine_results:
        if r.success:
            w = round(r.bm25_weight, 2)
            by_w2[w].append(r.recall_at_k)
            by_w2_per_type[r.memory_type][w].append(r.recall_at_k)
    fine_curve = sorted(
        [(w, _stats.mean(recalls)) for w, recalls in by_w2.items()],
        key=lambda x: x[0],
    )
    fine_per_type = {
        mt: sorted([(w, _stats.mean(rs)) for w, rs in wmap.items()])
        for mt, wmap in by_w2_per_type.items()
    }
    _response_curve("Phase 3 fine", "bm25_weight", fine_curve, per_type=fine_per_type)

    return all_results


def _run_phase4_two_stage(
    expander: StudyExpander,
    scheduler: StudyScheduler,
    best_strategy: str,
    best_embed: str,
    best_backend: str,
    gold_path: Path,
    evaluation_horizon: int,
    best_bm25_weight: float | None = None,
    patience: int = 3,
) -> list[StudyRunResult]:
    """Phase 4: broad λ sweep (0.0005…0.10, 8 points) → response curve → fine zoom.

    Stage 1: 8-point log-scale sweep reveals the full decay landscape.
             Includes the no-decay baseline for context.
    Stage 2: 7-point log-scale zoom ±0.25 orders of magnitude around the
             Stage-1 optimum. Skipped if Stage 1 finds that no decay helps.

    Both stages print the response curve so the researcher can see:
      - where the curve peaks (best λ)
      - how sharp/flat the optimum is (sensitivity)
      - whether adding decay helps at all vs no-decay
    """
    import statistics as _stats
    from collections import defaultdict
    all_results = []

    policies = ["exponential", "logarithmic", "linear", "tiered"]

    # ── Parallelism decision for Phase 4 ────────────────────────────────────
    # BM25-based best_strategy:  policies are independent → batch ALL broad cells
    #   into one scheduler.run() call so the ThreadPoolExecutor runs them in
    #   parallel (4 policies × 8 λ points × N memory types in parallel).
    #   Threads are correct here: rank_bm25 and numpy release the GIL during
    #   scoring, so threads achieve genuine concurrency without spawn overhead.
    #
    # GPU-based best_strategy (embeddings/hybrid): the GPU context is not
    #   thread-safe; cells must stay sequential. The existing scheduler handles
    #   this: GPU cells go through the 'direct_dicts' sequential path regardless.
    #
    # Early stopping across policies: patience counter still fires as before.
    # ────────────────────────────────────────────────────────────────────────

    _uses_gpu = best_strategy not in {"bm25", "bm25l", "recency"}

    if not _uses_gpu:
        # PARALLEL PATH: generate all 4 policies' broad cells at once and
        # pass them to a single scheduler.run() call.
        print("\n  Stage 1 (broad): all 4 policies × λ ∈ [0.0005, 0.10] in parallel")
        all_broad_cells = []
        for policy in policies:
            all_broad_cells.extend(expander.phase_decay_lambda_sweep(
                best_strategy=best_strategy,
                best_embedding_model=best_embed,
                best_embedding_backend=best_backend,
                decay_policies=[policy],
                stage="broad",
                include_no_decay_baseline=True,
                bm25_weight=best_bm25_weight,
            ))
        all_broad_results = scheduler.run(
            cells=all_broad_cells,
            gold_dataset_path=str(gold_path),
            evaluation_horizon=evaluation_horizon,
        )
        all_results.extend(all_broad_results)
        # Split results back per-policy for response curves and fine-zoom decisions.
        # No-decay baseline cells carry decay_policy='none' (not in `policies`) —
        # share them into every policy's bucket so each response curve sees the
        # baseline, matching what the sequential path's per-policy runs produce.
        broad_results_by_policy: dict[str, list[StudyRunResult]] = {p: [] for p in policies}
        _shared_baseline: list[StudyRunResult] = []
        for r in all_broad_results:
            if not r.success:
                continue
            if r.decay_policy in broad_results_by_policy:
                broad_results_by_policy[r.decay_policy].append(r)
            else:
                _shared_baseline.append(r)
        for _p in policies:
            broad_results_by_policy[_p].extend(_shared_baseline)
    else:
        # GPU FAST-CHECK: run only the most aggressive λ (0.10) per policy first.
        # If even the strongest decay shows no recall improvement over no-decay,
        # that policy is futile for this dataset — skip its remaining 7 λ values.
        # For LoCoMo with archival_floor=0.65 and injection_day≥90, this detects
        # "no pruning ever happens" in 1 cell instead of 8, saving ~7×59s per policy.
        # Set BENCHMARK_PHASE4_FAST_CHECK=0 to disable.
        _fast_check = os.environ.get("BENCHMARK_PHASE4_FAST_CHECK", "1") != "0"
        _fast_checked_policies: set[str] = set()  # policies confirmed futile
        if _fast_check:
            print("  [phase4-fast] Quick-check: running λ=0.10 per policy before broad sweep")
            for _pol in policies:
                _check_cells = expander.phase_decay_lambda_sweep(
                    best_strategy=best_strategy,
                    best_embedding_model=best_embed,
                    best_embedding_backend=best_backend,
                    decay_policies=[_pol],
                    stage="broad",
                    include_no_decay_baseline=True,
                    bm25_weight=best_bm25_weight,
                )
                # Only take the highest-λ cell (last broad point = λ=0.10)
                _check_cells = [c for c in _check_cells if c.decay.lambda_value in (0.0, 0.1)]
                if not _check_cells:
                    continue
                _check_res = scheduler.run(cells=_check_cells, gold_dataset_path=str(gold_path),
                                           evaluation_horizon=evaluation_horizon)
                all_results.extend(_check_res)
                _no_dec = [r.recall_at_k for r in _check_res if r.success and r.lambda_value == 0.0]
                _with_dec = [r.recall_at_k for r in _check_res if r.success and r.lambda_value > 0]
                if _no_dec and _with_dec:
                    import statistics as _st
                    _nd_mean = _st.mean(_no_dec)
                    _wd_mean = _st.mean(_with_dec)
                    # Require ≥1pp real improvement at max-λ to justify a full broad sweep.
                    # Without this margin, floating-point noise from archival_floor scoring
                    # can make λ=0.10 appear marginally better than λ=0.0 when no pruning
                    # actually occurs (e.g., LoCoMo: all memories injected after day 90,
                    # archival_floor=0.65 prevents any pruning).
                    _MIN_IMPROVE = 0.01
                    if _wd_mean <= _nd_mean + _MIN_IMPROVE:
                        print(f"  [phase4-fast] [{_pol}] λ=0.10 insufficient improvement ({_wd_mean:.4f} ≤ {_nd_mean:.4f}+{_MIN_IMPROVE}) — skipping broad sweep")
                        _fast_checked_policies.add(_pol)
                        continue
                    else:
                        print(f"  [phase4-fast] [{_pol}] λ=0.10 shows ≥1pp improvement ({_wd_mean:.4f} > {_nd_mean + _MIN_IMPROVE:.4f}) — running full broad sweep")

        # SEQUENTIAL PATH: GPU cells must run one policy at a time
        all_broad_results = []
        broad_results_by_policy = {p: [] for p in policies}

    # Early stopping across policies: if N consecutive policies show no recall
    # improvement over the no-decay baseline, remaining policies are skipped.
    _no_improve_count = 0
    _best_with_decay: float = 0.0

    for policy in policies:
        if patience > 0 and _no_improve_count >= patience:
            print(f"\n  [early-stop] {patience} consecutive policies showed no decay benefit "
                  f"— skipping remaining policies.")
            break

        if _uses_gpu and policy in _fast_checked_policies:
            # Fast-check already ran this policy and found no improvement — skip broad
            continue

        if _uses_gpu:
            # Sequential: generate and run broad cells per policy
            print(f"\n  [{policy}] Stage 1 (broad): λ ∈ [0.0005, 0.10]")
            broad_cells = expander.phase_decay_lambda_sweep(
                best_strategy=best_strategy,
                best_embedding_model=best_embed,
                best_embedding_backend=best_backend,
                decay_policies=[policy],
                stage="broad",
                include_no_decay_baseline=True,
                bm25_weight=best_bm25_weight,
            )
            broad_results = scheduler.run(
                cells=broad_cells,
                gold_dataset_path=str(gold_path),
                evaluation_horizon=evaluation_horizon,
            )
            all_results.extend(broad_results)
            broad_results_by_policy[policy] = [r for r in broad_results if r.success]
        else:
            # Parallel path already ran — results are in broad_results_by_policy
            if not _no_improve_count and policy == policies[0]:
                print("  Parallel broad sweep complete — processing per-policy curves")

        # Response curve: λ → mean recall across memory types.
        # For the parallel path, read from the per-policy split; for the sequential
        # path, broad_results is already set above from the scheduler call.
        _broad_for_curve = broad_results_by_policy.get(policy, []) if not _uses_gpu else (
            [r for r in broad_results if r.success]
        )
        by_lam: dict[float, list[float]] = defaultdict(list)
        by_lam_per_type: dict[str, dict[float, list[float]]] = defaultdict(lambda: defaultdict(list))
        no_decay_recalls: list[float] = []
        no_decay_per_type: dict[str, list[float]] = defaultdict(list)
        for r in _broad_for_curve:
            lam = r.lambda_value
            if lam == 0.0:
                no_decay_recalls.append(r.recall_at_k)
                no_decay_per_type[r.memory_type].append(r.recall_at_k)
            else:
                by_lam[lam].append(r.recall_at_k)
                by_lam_per_type[r.memory_type][lam].append(r.recall_at_k)

        broad_curve = sorted(
            [(lam, _stats.mean(recalls)) for lam, recalls in by_lam.items()],
            key=lambda x: x[0],
        )
        broad_per_type = {
            mt: sorted([(lam, _stats.mean(rs)) for lam, rs in lmap.items()])
            for mt, lmap in by_lam_per_type.items()
        }
        _response_curve(f"Phase 4 [{policy}] broad", "lambda", broad_curve, per_type=broad_per_type)

        if no_decay_recalls:
            no_decay_mean = _stats.mean(no_decay_recalls)
            per_type_str = "  ".join(
                f"{mt}={_stats.mean(rs):.4f}" for mt, rs in sorted(no_decay_per_type.items())
            )
            print(f"  No-decay baseline — mean={no_decay_mean:.4f}  [{per_type_str}]")

        if not broad_curve:
            print(f"  [skip] No successful broad results for {policy}")
            continue

        best_broad_lam = max(broad_curve, key=lambda x: x[1])[0]
        best_broad_recall = max(broad_curve, key=lambda x: x[1])[1]

        # Skip fine zoom if decay provides no benefit over no-decay baseline.
        # Also update the patience counter: if N consecutive policies show no
        # benefit, the outer loop will break early (early-stop-patience).
        if no_decay_recalls and best_broad_recall <= _stats.mean(no_decay_recalls):
            print(f"  [{policy}] Decay does not improve over no-decay — skipping fine zoom.")
            _no_improve_count += 1
            continue

        _no_improve_count = 0  # reset on improvement
        _best_with_decay = max(_best_with_decay, best_broad_recall)

        print(f"\n  [{policy}] Stage 2 (fine): log-zoom around λ={best_broad_lam:.4f}")
        fine_cells = expander.phase_decay_lambda_sweep(
            best_strategy=best_strategy,
            best_embedding_model=best_embed,
            best_embedding_backend=best_backend,
            decay_policies=[policy],
            stage="fine",
            fine_around=best_broad_lam,
            include_no_decay_baseline=False,
            bm25_weight=best_bm25_weight,
        )
        fine_results = scheduler.run(
            cells=fine_cells,
            gold_dataset_path=str(gold_path),
            evaluation_horizon=evaluation_horizon,
        )
        all_results.extend(fine_results)

        by_lam2: dict[float, list[float]] = defaultdict(list)
        by_lam2_per_type: dict[str, dict[float, list[float]]] = defaultdict(lambda: defaultdict(list))
        for r in fine_results:
            if r.success and r.lambda_value > 0:
                by_lam2[r.lambda_value].append(r.recall_at_k)
                by_lam2_per_type[r.memory_type][r.lambda_value].append(r.recall_at_k)
        fine_curve = sorted(
            [(lam, _stats.mean(recalls)) for lam, recalls in by_lam2.items()],
            key=lambda x: x[0],
        )
        fine_per_type = {
            mt: sorted([(lam, _stats.mean(rs)) for lam, rs in lmap.items()])
            for mt, lmap in by_lam2_per_type.items()
        }
        _response_curve(f"Phase 4 [{policy}] fine", "lambda", fine_curve, per_type=fine_per_type)

    # ── Phase 4b: Archival floor sweep ───────────────────────────────────────
    # Uses the best policy + best λ from the broad sweep above.
    # Varies archival_floor across [0.0, 0.25, 0.50, 0.65, 0.75, 0.90] to test
    # whether the 0.65 default distorts comparisons of old-memory retrieval.
    #
    # Guard: the archival floor only activates for memories older than
    # archival_day_threshold (default: 90 days). If evaluation_horizon < 90,
    # no memory ever crosses that threshold so all floor values give identical
    # results — 12 cells would run and produce a flat line, wasting ~20 minutes.
    _archival_day_threshold = 90  # must match base_store.py default
    ok_results = [r for r in all_results if r.success and r.lambda_value > 0]
    if evaluation_horizon < _archival_day_threshold and ok_results:
        print(f"\n  [skip] Phase 4b archival floor sweep — evaluation_horizon ({evaluation_horizon}d) "
              f"< archival_day_threshold ({_archival_day_threshold}d). "
              f"The floor never activates; all values would give identical results.")
        print(f"         Re-run with --evaluation-horizon {_archival_day_threshold} or more to test archival floors.")
    elif ok_results:
        best_4b = max(ok_results, key=lambda r: r.recall_at_k)
        best_policy_4b = best_4b.decay_policy
        best_lam_4b = best_4b.lambda_value
        print(f"\n  Phase 4b (archival floor): policy={best_policy_4b} λ={best_lam_4b:.4f}")
        print("  Floors: [0.0, 0.25, 0.50, 0.65, 0.75, 0.90]")

        floor_cells = expander.phase_archival_floor_sweep(
            best_strategy=best_strategy,
            best_embedding_model=best_embed,
            best_embedding_backend=best_backend,
            best_policy=best_policy_4b,
            best_lambda=best_lam_4b,
            bm25_weight=best_bm25_weight,
        )
        floor_results = scheduler.run(
            cells=floor_cells,
            gold_dataset_path=str(gold_path),
            evaluation_horizon=evaluation_horizon,
        )
        all_results.extend(floor_results)

        by_floor: dict[float | None, list[float]] = defaultdict(list)
        by_floor_per_type: dict[str, dict[float | None, list[float]]] = defaultdict(lambda: defaultdict(list))
        for r in floor_results:
            if r.success:
                fl = getattr(r, "archival_floor", 0.65)
                by_floor[fl].append(r.recall_at_k)
                by_floor_per_type[r.memory_type][fl].append(r.recall_at_k)
        floor_curve = sorted(
            [(f, _stats.mean(recalls)) for f, recalls in by_floor.items() if recalls],
            key=lambda x: (x[0] is None, x[0] or 0.0),
        )
        floor_per_type = {
            mt: sorted([(f, _stats.mean(rs)) for f, rs in fmap.items()],
                       key=lambda x: (x[0] is None, x[0] or 0.0))
            for mt, fmap in by_floor_per_type.items()
        }
        _response_curve("Phase 4b archival_floor", "archival_floor", floor_curve, per_type=floor_per_type)

    return all_results


def _run_merge(args: argparse.Namespace) -> None:
    """Merge multiple grid CSVs into one unified report."""
    import glob as _glob
    from datetime import datetime

    from benchmark.workload.study_aggregator import StudyAggregator, StudyReporter

    # Expand globs (Windows PowerShell doesn't expand them automatically)
    csv_paths: list[Path] = []
    for pattern in args.merge:
        expanded = _glob.glob(pattern)
        if expanded:
            csv_paths.extend(Path(p) for p in expanded)
        else:
            p = Path(pattern)
            if p.exists():
                csv_paths.append(p)

    if not csv_paths:
        print("ERROR: No CSV files found for merging.", file=sys.stderr)
        sys.exit(1)

    try:
        sys.path.insert(0, str(Path(__file__).parent))
        from config import cfg as _cfg
        _ds_by_nq = _cfg.datasets.query_count_to_name
    except Exception:
        _ds_by_nq = {}

    print(f"\nMerging {len(csv_paths)} CSV file(s):")
    all_results = []
    for csv_path in csv_paths:
        # Use the parent directory name as the source run ID for provenance
        source_id = csv_path.parent.name
        agg = StudyAggregator.from_csv(csv_path, source_run_id=source_id)
        n = len(agg._results)
        # Backfill dataset attribution for legacy grids without a dataset_name
        # column — query-count map first (canonical), else the CSV's label —
        # so merged narratives/leaderboards never show "(unknown)" datasets.
        _fallback = _dataset_label_from_csv(csv_path)
        for _r in agg._results:
            if not getattr(_r, "dataset_name", ""):
                try:
                    _nq = int(getattr(_r, "total_queries", 0) or 0)
                except (TypeError, ValueError):
                    _nq = 0
                import contextlib
                with contextlib.suppress(AttributeError, TypeError):
                    object.__setattr__(_r, "dataset_name", _ds_by_nq.get(_nq) or _fallback)
        print(f"  {csv_path}  ({n} rows)")
        all_results.extend(agg._results)

    if not all_results:
        print("ERROR: No results loaded from CSVs.", file=sys.stderr)
        sys.exit(1)

    merged_agg = StudyAggregator(all_results)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_base = args.output_dir if hasattr(args, "output_dir") and args.output_dir else "data/output"
    output_dir = Path(out_base) / f"merged_{ts}"
    output_dir.mkdir(parents=True, exist_ok=True)

    run_id = f"merged_{ts}"
    reporter = StudyReporter(output_dir)
    no_plots = getattr(args, "no_plots", False)
    paths = reporter.write_all(merged_agg, run_id, skip_plots=no_plots, all_results=all_results)

    # Cross-dataset narrative + heatmap — same artefacts the auto-merge path
    # produces; --merge previously skipped them entirely.
    from collections import defaultdict as _dd
    _by_ds: dict[str, list[StudyRunResult]] = _dd(list)
    for _r in all_results:
        _by_ds[getattr(_r, "dataset_name", "") or "unknown"].append(_r)
    per_dataset_summaries = {
        ds: StudyAggregator(rs, dataset_name=ds).study_summary()
        for ds, rs in sorted(_by_ds.items())
    }
    if not no_plots and len(per_dataset_summaries) > 1:
        try:
            from benchmark.reporting.study_visualizer import StudyVisualizer
            _hp = output_dir / "cross_dataset_heatmap.png"
            StudyVisualizer.plot_cross_dataset_heatmap(per_dataset_summaries, _hp)
            paths["cross_dataset_heatmap"] = str(_hp)
        except Exception as _e:
            paths["viz_error"] = str(_e)
    try:
        from benchmark.reporting.narrative_report import NarrativeReportGenerator
        _np = output_dir / "narrative_report.txt"
        NarrativeReportGenerator().generate(per_dataset_summaries, _np)
        paths["narrative_report"] = str(_np)
    except Exception as _e:
        print(f"  [warn] Narrative report: {_e}")

    total = len(all_results)
    success = sum(1 for r in all_results if r.success)
    print(f"\nMerged {total} cells ({success} successful) from {len(csv_paths)} runs")
    _print_summary(merged_agg)
    print(f"\n  Reports written to: {output_dir}")
    for name, path in sorted(paths.items()):
        if path and name != "viz_error":
            print(f"    {name:20s}: {path}")
    if "viz_error" in paths:
        print(f"  [warn] Visualization: {paths['viz_error']}")


def _load_dotenv(project_root: str) -> None:
    """Load .env using the project's standard parser and interpolation rules."""
    env_path = Path(project_root) / ".env"
    if not env_path.exists():
        return
    from dotenv import load_dotenv

    load_dotenv(dotenv_path=env_path, override=False)


def describe_evaluator_endpoints(judge_endpoint: str) -> str | None:
    """Describe a generator/judge endpoint split that the operator may not expect.

    Judging drives two roles: the answer generator (`BENCHMARK_LLM_BASE_URL`) and
    the judge (`BENCHMARK_JUDGE_BASE_URL`). `--ollama-url` forces the judge but
    deliberately leaves an already-configured generator alone, so a stale `.env`
    value silently keeps serving generation — previously surfacing only as
    per-cell "Cannot connect to LLM at <url>" failures naming an endpoint the
    operator never passed.

    Args:
        judge_endpoint: The endpoint passed on the command line, if any.

    Returns:
        A warning naming both endpoints, or None when they agree, the generator
        is unset (it inherits the judge endpoint), or no judge was requested.
    """
    if not judge_endpoint:
        return None
    generator_endpoint = os.environ.get("BENCHMARK_LLM_BASE_URL", "")
    if not generator_endpoint or generator_endpoint == judge_endpoint:
        return None
    return (
        f"  [warn] answer generation will use {generator_endpoint} "
        f"(from the environment), not the judge endpoint {judge_endpoint}.\n"
        "         Both must be reachable or every cell fails. Unset "
        "BENCHMARK_LLM_BASE_URL to route generation to the judge endpoint."
    )


def _configure_study_judge(
    args: argparse.Namespace,
    study_config: Mapping[str, Any],
) -> None:
    """Enable judge calls only when an endpoint is explicitly passed to this study."""
    judge_model = getattr(args, "judge_model", "") or str(
        study_config.get("judge", {}).get("model", "") or ""
    )
    if judge_model:
        args.judge_model = judge_model

    judge_endpoint = args.ollama_url or ""
    if judge_model and judge_endpoint:
        endpoint_note = describe_evaluator_endpoints(judge_endpoint)
        os.environ["BENCHMARK_JUDGE_MODEL"] = judge_model
        os.environ["BENCHMARK_JUDGE_BASE_URL"] = judge_endpoint
        os.environ.setdefault("BENCHMARK_LLM_BASE_URL", judge_endpoint)
        print(f"  LLM judge enabled: {judge_model} @ {judge_endpoint}")
        if endpoint_note:
            print(endpoint_note)
    else:
        os.environ.pop("BENCHMARK_JUDGE_MODEL", None)
        if judge_model:
            print(
                f"  [warn] judge model '{judge_model}' configured but no endpoint — "
                "set --ollama-url to enable judging; judge skipped."
            )

if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()  # required on Windows for ProcessPoolExecutor
    main()
