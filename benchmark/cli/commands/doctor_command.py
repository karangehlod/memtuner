"""``memtuner doctor`` — system capability check and run recommendation.

Reads actual hardware (CPU cores, RAM, GPU), checks which Python packages
are installed, then prints hardware-specific information:

  - What mode/phases this machine can run
  - Which embedding models fit in VRAM
  - Estimated wall-clock time for each mode
  - The exact command to copy-paste and run immediately

No configuration required. Run this first to know what to expect.
"""

from __future__ import annotations

import os
from importlib import import_module
from pathlib import Path
from typing import Protocol, cast


class _VirtualMemory(Protocol):
    total: int
    available: int


class _PsutilModule(Protocol):
    def virtual_memory(self) -> _VirtualMemory: ...


def _section(title: str) -> None:
    print(f"\n  {'─' * 56}")
    print(f"  {title}")
    print(f"  {'─' * 56}")


def _ok(label: str, detail: str = "") -> None:
    suffix = f"  ({detail})" if detail else ""
    print(f"  ✓  {label}{suffix}")


def _warn(label: str, detail: str = "") -> None:
    suffix = f"  ({detail})" if detail else ""
    print(f"  ⚠  {label}{suffix}")


def _info(label: str, detail: str = "") -> None:
    suffix = f"  — {detail}" if detail else ""
    print(f"     {label}{suffix}")


def _check_import(module: str) -> bool:
    import importlib
    try:
        importlib.import_module(module)
        return True
    except ImportError:
        return False


def _holdout_scorability(path: Path, test_frac: float = 0.20) -> str | None:
    """Check whether a gold dataset can be scored under the day-based holdout.

    Returns a warning string when the default holdout would score zero queries,
    or when every holdout query's gold memories sit on held-out days (so recall
    is structurally 0.0 — typical of converted QA datasets that place queries on
    the same day as their source passages). Returns None when the dataset is
    fine or isn't in the gold schema.
    """
    import json

    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict):
        return None
    events = data.get("events")
    queries = data.get("queries")
    if not isinstance(events, list) or not isinstance(queries, list) or not queries:
        return None

    try:
        mem_day = {
            mem["id"]: day_events["day"]
            for day_events in events
            for mem in day_events.get("memory_events", [])
        }
        all_days = {e["day"] for e in events} | {q["day"] for q in queries}
        span = max(all_days) + 1
        split_day = int(span * (1 - test_frac))
        scored = [q for q in queries if q["day"] >= split_day]
        if not scored:
            return (
                f"no queries in the last {int(test_frac * 100)}% of its {span}-day "
                "span — the default holdout scores nothing"
            )
        unreachable = sum(
            1
            for q in scored
            if q.get("expected", {}).get("memory_ids")
            and all(mem_day.get(m, 0) >= split_day for m in q["expected"]["memory_ids"])
        )
        if unreachable == len(scored):
            return (
                f"all {len(scored)} holdout queries reference gold memories on "
                "held-out days that are never indexed — recall will be 0.0; "
                "run with test-holdout-fraction 0 or use a query-level holdout"
            )
    except (KeyError, TypeError, ValueError):
        return None
    return None


def _write_env(config: dict[str, str], env_path: Path) -> None:
    """Write or update benchmark keys in .env without touching user-set values.

    Rules:
    - Lines for keys in `config` are replaced with new values.
    - Existing lines for other keys are preserved unchanged.
    - New keys are appended at the end under a doctor-managed block.
    - Keys set to empty string are removed (uncommented or deleted).
    """
    MANAGED_HEADER = "# --- auto-configured by memtuner doctor ---"
    MANAGED_FOOTER = "# --- end doctor config ---"

    # Read existing file
    existing_lines: list[str] = []
    if env_path.exists():
        existing_lines = env_path.read_text(encoding="utf-8").splitlines()

    # Remove previous doctor-managed block entirely
    cleaned: list[str] = []
    in_managed = False
    for line in existing_lines:
        if MANAGED_HEADER in line:
            in_managed = True
            continue
        if MANAGED_FOOTER in line:
            in_managed = False
            continue
        if not in_managed:
            cleaned.append(line)

    # Build new managed block
    managed: list[str] = []
    for key, value in config.items():
        if value:  # empty value = remove
            managed.append(f"{key}={value}")

    # Write back
    result = cleaned[:]
    # Strip trailing blank lines before appending
    while result and result[-1].strip() == "":
        result.pop()

    if managed:
        result += ["", MANAGED_HEADER]
        result += managed
        result += [MANAGED_FOOTER, ""]

    env_path.write_text("\n".join(result) + "\n", encoding="utf-8")


# Memory types a typical dataset contributes to the sweep. LoCoMo yields two
# (episodic, preference); doctor cannot know the real count without loading the
# dataset, so the printed estimate states this assumption.
_TYPICAL_MEMORY_TYPES = 2

# Seconds per cell, per phase family, measured on a verified `--mode full` run:
# LoCoMo, CUDA (RTX PRO 3000 Blackwell), 19 workers, 2 memory types, 90 cells,
# 2026-12-28 — Phase 1 23s/6 cells, P2 876s/14, P3 995s/36, P4 1261s/28,
# P5 1655s/6. MPS and CPU are scaled from the CUDA baseline, not measured.
_PER_CELL_SECONDS: dict[str, dict[str, float]] = {
    "cuda": {"bm25": 4.0, "embed": 63.0, "hybrid": 28.0, "decay": 45.0, "rerank": 276.0},
    "mps":  {"bm25": 4.0, "embed": 210.0, "hybrid": 93.0, "decay": 150.0, "rerank": 828.0},
    "cpu":  {"bm25": 4.0, "embed": 1260.0, "hybrid": 560.0, "decay": 900.0, "rerank": 5520.0},
}

# Cells each phase contributes *per memory type* (see study_matrix.py).
_BM25_CELLS = 3          # bm25, bm25l, recency
_EXTRA_EMBED_CELLS = 2   # the two additional all-MiniLM variants beyond n_models
_HYBRID_WEIGHTS = 18     # BM25/semantic weight sweep
_DECAY_CELLS = 14        # decay policy x lambda
_RERANKER_CELLS = 3      # reranker comparison


def configured_embedding_models(
    skip_models: list[str] | None = None,
    study_config: str = "configs/study_defaults.yaml",
) -> list[str]:
    """Return the embedding models a study will actually sweep.

    The model list lives in YAML (`embedding.local_models` plus `api_models`);
    `study_matrix.EMBEDDING_MODELS_LOCAL` is a deliberately empty
    backward-compat stub and must not be counted.

    Args:
        skip_models: Models excluded by `--skip-models` or the YAML skip list,
            matched on either the full name or the bare model name.
        study_config: Path to the study config, relative to the repo root.

    Returns:
        Model names, empty if the config is missing or declares none.
    """
    repo_root = Path(__file__).resolve().parents[3]
    config_path = repo_root / study_config
    if not config_path.exists():
        return []
    try:
        import yaml

        with open(config_path, encoding="utf-8") as handle:
            config = yaml.safe_load(handle) or {}
    except (OSError, ValueError):
        return []

    embedding = config.get("embedding", {}) or {}
    models: list[str] = list(embedding.get("local_models") or [])
    models += list(embedding.get("api_models") or [])

    excluded = {m.lower() for m in (skip_models or [])}
    excluded |= {m.lower() for m in (embedding.get("skip") or [])}
    return [
        model
        for model in models
        if model.lower() not in excluded
        and model.split("/")[-1].lower() not in excluded
    ]


def estimate_run_times(
    workers: int,
    backend: str,
    n_models: int,
    n_memory_types: int = _TYPICAL_MEMORY_TYPES,
) -> dict[str, int]:
    """Estimate wall-clock seconds for each study mode.

    Phases 2-5 are sweeps whose cost scales with the number of cells, and the
    cell count scales with the dataset's memory types. Treating them as fixed
    costs understated `--mode full` by more than an order of magnitude.

    Args:
        workers: Parallel workers (only Phase 1's BM25 cells parallelise; the
            embedding and hybrid phases are sequential because they own the GPU).
        backend: "cuda", "mps", or anything else (treated as CPU).
        n_models: Embedding models that will actually run.
        n_memory_types: Memory types present in the dataset.

    Returns:
        Seconds per mode, keyed "quick", "default", and "full".
    """
    cost = _PER_CELL_SECONDS.get(backend, _PER_CELL_SECONDS["cpu"])
    types = max(1, n_memory_types)

    # Phase 1: BM25 + recency per memory type, parallelised across workers.
    phase1 = max(20.0, _BM25_CELLS * types * cost["bm25"] / max(1, workers))
    # Phase 2: one cell per (model, memory type) plus the extra MiniLM variants,
    # sequential because embedding cells own the GPU.
    phase2 = (n_models + _EXTRA_EMBED_CELLS) * types * cost["embed"]
    # Phase 3: BM25/semantic weight sweep for the winning model.
    phase3 = _HYBRID_WEIGHTS * types * cost["hybrid"]
    # Phase 4: decay policy x lambda sweep.
    phase4 = _DECAY_CELLS * types * cost["decay"]
    # Phase 5: reranker comparison - few cells, but by far the costliest each.
    phase5 = _RERANKER_CELLS * types * cost["rerank"]

    return {
        "quick": int(phase1),
        "default": int(phase1 + phase2 + phase3),
        "full": int(phase1 + phase2 + phase3 + phase4 + phase5),
    }


def run_doctor(verbose: bool = False, apply: bool = False) -> None:
    """Run the full system capability check and print hardware analysis.

    If apply=True, writes the hardware-derived configuration directly to .env
    so every subsequent run automatically uses the correct settings without flags.
    """

    print()
    print("  ╔══════════════════════════════════════════════════════╗")
    print("  ║             MemTuner — Doctor                        ║")
    print("  ║     Hardware analysis + ready-to-run commands         ║")
    print("  ╚══════════════════════════════════════════════════════╝")

    # ── 1. Hardware detection ─────────────────────────────────────────────────
    _section("Hardware")

    cpu_cores = os.cpu_count() or 2
    _ok(f"CPU: {cpu_cores} logical cores")

    ram_gb = 0.0
    try:
        psutil = cast("_PsutilModule", import_module("psutil"))
        vm = psutil.virtual_memory()
        ram_gb = vm.total / 1024**3
        ram_avail_gb = vm.available / 1024**3
        _ok(f"RAM: {ram_gb:.1f} GB total  ({ram_avail_gb:.1f} GB available now)")
    except ImportError:
        _warn("RAM: cannot detect (psutil not installed)")
        ram_gb = 8.0  # conservative fallback

    from benchmark.resources.hw_probe import (
        CUDA_AVAILABLE,
        DEVICE,
        GPU_SM_COUNT,
        GPU_VRAM_MB,
        MPS_AVAILABLE,
    )

    if CUDA_AVAILABLE:
        try:
            import torch
            gpu_name = torch.cuda.get_device_name(0)
            _ok(f"GPU: NVIDIA CUDA — {gpu_name}  ({GPU_VRAM_MB} MB VRAM, {GPU_SM_COUNT} SMs)")
        except Exception:
            _ok(f"GPU: NVIDIA CUDA  ({GPU_VRAM_MB} MB VRAM)")
    elif MPS_AVAILABLE:
        _ok(f"GPU: Apple MPS (Metal)  (~{GPU_VRAM_MB} MB shared budget)")
    else:
        _warn("GPU: not detected — embeddings will run on CPU")
        _info("Install CUDA PyTorch:  pip install torch --index-url https://download.pytorch.org/whl/cu124")
        _info("Apple Silicon MPS:    pip install --upgrade torch  (MPS included in PyTorch ≥ 2.0)")

    # ── 2. Dependency check ───────────────────────────────────────────────────
    _section("Dependencies")

    has_bm25  = _check_import("rank_bm25")
    has_st    = _check_import("sentence_transformers")
    has_torch = _check_import("torch")
    _check_import("numpy")
    has_mpl   = _check_import("matplotlib")
    has_httpx = _check_import("httpx")
    _check_import("psutil")

    if has_bm25:
        _ok("rank-bm25", "Phase 1 (BM25 baseline) available")
    else:
        _warn("rank-bm25 missing", "pip install rank-bm25")

    if has_st and has_torch:
        _ok("sentence-transformers + torch", "Phases 2–4 (embedding/reranker) available")
    elif has_torch and not has_st:
        _warn("sentence-transformers missing", "pip install \"sentence-transformers>=5.6.0\"")
    elif not has_torch:
        _warn("torch missing", "see GPU section above for install command")

    if has_mpl:
        _ok("matplotlib", "chart generation enabled")
    else:
        _warn("matplotlib missing — charts disabled")
        _info("Fix: pip install matplotlib")

    if has_httpx:
        _ok("httpx", "Ollama LLM judge available")
    else:
        _info("httpx not installed — LLM judge disabled (optional)")

    _has_faiss = _check_import("faiss")
    if _has_faiss:
        try:
            _ok("faiss", "ANN index enabled (IndexFlatIP) — fast retrieval for >10K memories")
        except Exception:
            _ok("faiss", "ANN index enabled for large corpora")
    else:
        _info("faiss not installed — brute-force numpy retrieval (fast for <10K memories)")
        _info("  For large corpora (MS MARCO, NQ): pip install 'memtuner[ann]'  or  pip install faiss-cpu")

    # ── Datasets ──────────────────────────────────────────────────────────────
    # Missing datasets are downloaded/converted automatically when a study
    # requests them; this section just shows what is already on disk.
    _section("Datasets")

    from pathlib import Path as _Path
    _data_dir = _Path(__file__).resolve().parents[3] / "data" / "input"
    _core = [
        "locomo10.json", "longmemeval_oracle_gold.json", "squad_gold.json",
        "coqa_gold.json", "personachat_gold.json", "hotpotqa_gold.json",
        "synthetic_gold.json",
    ]
    _extended = [
        "fever_gold.json", "msmarco_gold.json", "multiwoz_gold.json",
        "narrativeqa_gold.json", "naturalquestions_gold.json",
        "webquestions_gold.json", "wizard_gold.json",
    ]
    _n_present = 0
    for _name in _core + _extended:
        _p = _data_dir / _name
        if _p.exists():
            _size = _p.stat().st_size
            # Existence is not validity: a 0-byte or non-JSON gold file passes
            # this check but crashes the study at load time — catch it here.
            _looks_json = False
            if _size > 0:
                try:
                    with open(_p, encoding="utf-8") as _f:
                        _looks_json = _f.read(64).lstrip()[:1] in ("{", "[")
                except OSError:
                    _looks_json = False
            if not _looks_json:
                _warn(f"{_name} — corrupt ({_size} bytes, not valid JSON). "
                      f"Delete it and re-run: python scripts/prepare_datasets.py --convert --force")
                continue
            _n_present += 1
            _holdout_note = _holdout_scorability(_p)
            if _holdout_note:
                _warn(f"{_name}  ({_size // (1024 * 1024)} MB) — {_holdout_note}")
            else:
                _ok(f"{_name}  ({_size // (1024 * 1024)} MB)")
        else:
            _info(f"{_name} — not downloaded (auto-fetched when requested)")
    if _n_present < len(_core):
        _info("Prepare core datasets now:     python scripts/prepare_datasets.py --download --convert")
    if _n_present < len(_core) + len(_extended):
        _info("Prepare extended datasets now: python scripts/prepare_extended_datasets.py")

    # ── 3. Model VRAM fit ─────────────────────────────────────────────────────
    _section("Model VRAM Fit")

    models = [
        ("all-MiniLM-L6-v2",          90,    "384-dim, fast baseline"),
        ("BAAI/bge-base-en-v1.5",      210,   "768-dim, balanced English"),
        ("BAAI/bge-m3",                1100,  "1024-dim, multilingual"),
        ("Qwen/Qwen3-Embedding-0.6B",  1200,  "1024-dim, reasoning tasks"),
        ("Qwen/Qwen3-Embedding-4B",    7600,  "2560-dim, highest quality"),
    ]
    rerankers = [
        ("ms-marco-MiniLM-L6-v2",      90,   "fast cross-encoder"),
        ("bge-reranker-base",           210,  "stronger cross-encoder"),
    ]

    gpu_effective = GPU_VRAM_MB if DEVICE != "cpu" else 0
    worst_reranker_mb = max(r[1] for r in rerankers)

    for name, size_mb, note in models:
        short = name.split("/")[-1]
        fits_alone     = gpu_effective == 0 or size_mb <= gpu_effective * 0.85
        fits_w_rerank  = gpu_effective == 0 or (size_mb + worst_reranker_mb) <= gpu_effective * 0.90

        if DEVICE == "cpu":
            _info(f"{short:<35s} {size_mb:5d} MB  — runs on CPU (slow)", note)
        elif fits_w_rerank:
            _ok(f"{short:<35s} {size_mb:5d} MB  fits + reranker", note)
        elif fits_alone:
            _warn(f"{short:<35s} {size_mb:5d} MB  fits alone (no reranker)", note)
        else:
            _warn(f"{short:<35s} {size_mb:5d} MB  exceeds VRAM — skip or use CPU",
                  f"use --skip-models {short}")

    # ── 4. Capability matrix ──────────────────────────────────────────────────
    _section("What This Machine Can Run")

    phases_available = []
    has_gpu = DEVICE != "cpu"

    if has_bm25:
        phases_available.append(1)
        _ok("Phase 1 — BM25 + Recency baseline", "no GPU needed")

    if has_st and has_torch:
        phases_available += [2, 3, 4]
        if has_gpu:
            _ok("Phase 2 — Embedding model sweep", "GPU accelerated")
            _ok("Phase 3 — Hybrid weight sweep",   "GPU accelerated")
            _ok("Phase 4 — Decay × lambda sweep",  "GPU accelerated")
            # Phase 5 (CrossEncoder reranker) only runs on CUDA — MPS/CPU hang
            if CUDA_AVAILABLE:
                phases_available.append(5)
                _ok("Phase 5 — Reranker comparison", "CUDA required — CrossEncoder runs on NVIDIA GPU")
            else:
                _warn(
                    "Phase 5 — Reranker comparison",
                    "CUDA required — CrossEncoder predict() hangs on MPS/CPU. "
                    "Only 'none' baseline will run. Use a machine with an NVIDIA GPU for full reranker results."
                )
        else:
            _warn("Phase 2–4 — Embedding/decay", "CPU only — ~10× slower, expect long runtimes")
            _warn("Phase 5 — Reranker", "CUDA required — skipped on CPU")

    if has_bm25 and 5 not in phases_available:
        # Decay sweep (Phase 4) runs without GPU; already added above if has_st
        pass

    if not has_bm25:
        _warn("Phase 1 skipped — rank-bm25 not installed")
    if not (has_st and has_torch):
        _warn("Phases 2–4 skipped — sentence-transformers not installed")

    # ── 5. Time estimates ─────────────────────────────────────────────────────
    # ── Build hardware-derived config (needed for time estimates too) ──────────
    workers = max(1, cpu_cores - 1)  # use all cores except 1 for OS

    # Determine which models exceed VRAM and must be skipped
    skip_models: list[str] = []
    if GPU_VRAM_MB > 0 and GPU_VRAM_MB < 10000:
        skip_models.append("Qwen/Qwen3-Embedding-4B")

    _section("Estimated Run Times (LoCoMo dataset, 1,977 queries)")

    # Count only models that will actually run (skip_models excluded).
    # Read from the study YAML — study_matrix.EMBEDDING_MODELS_LOCAL is an
    # empty backward-compat stub and would always collapse this to one model.
    n_local_models = max(1, len(configured_embedding_models(skip_models=skip_models)))

    backend = "cuda" if CUDA_AVAILABLE else "mps" if MPS_AVAILABLE else "cpu"
    estimates = estimate_run_times(
        workers=workers,
        backend=backend,
        n_models=n_local_models,
        n_memory_types=_TYPICAL_MEMORY_TYPES,
    )
    times = {
        "quick  (Phase 1 only, BM25 + Recency)":          estimates["quick"],
        "default (Phases 1–3, adds embeddings + hybrid)":  estimates["default"],
        "full   (all 5 phases)":                           estimates["full"],
    }
    for label, secs in times.items():
        mins = secs // 60
        if mins < 2:
            t_str = f"~{secs}s"
        elif mins < 60:
            t_str = f"~{mins} min"
        else:
            t_str = f"~{mins // 60}h {mins % 60}m"
        _info(f"--mode {label}", t_str)

    print()
    _model_word = "model" if n_local_models == 1 else "models"
    print(f"  Assumes {_TYPICAL_MEMORY_TYPES} memory types and "
          f"{n_local_models} embedding {_model_word}; cost scales with both.")
    if backend == "cuda":
        print("  Calibrated on a measured 90-cell LoCoMo run (2026-12-28).")
    else:
        print(f"  {backend.upper()} figures are scaled from the CUDA baseline, not measured.")

    # env var config derived from hardware (no editorial judgment — pure measurement)
    env_config: dict[str, str] = {
        "BENCHMARK_WORKERS":     str(workers),
        "BENCHMARK_SKIP_MODELS": " ".join(skip_models) if skip_models else "",
    }

    # ── 6. Commands / Apply ───────────────────────────────────────────────────
    if not has_bm25:
        print()
        print("  ⚠  Install required packages first, then re-run doctor:")
        print("     pip install rank-bm25")
        if not has_st:
            print("     pip install \"sentence-transformers>=5.6.0\"")
        return

    if apply:
        # Write config to .env and tell the user what changed
        env_path = Path(__file__).resolve().parents[3] / ".env"
        _write_env(env_config, env_path)

        _section("Configuration written to .env")
        _ok(f".env updated: {env_path}")
        print()

        for key, value in env_config.items():
            if value:
                print(f"  {key}={value}")
            else:
                print(f"  {key}  (removed — no restriction for this hardware)")

        print()
        print("  These settings take effect on every subsequent run automatically.")
        print("  You no longer need to pass --workers or --skip-models flags.")
        print()
        print("  Run the benchmark now (settings from .env apply automatically):")
        if has_st and has_torch:
            print("    python scripts/study_runner.py --mode full")
        else:
            print("    python scripts/study_runner.py --mode full --phases 1 5")

    else:
        _section("Commands for This Machine — Copy & Run")
        print()
        print("  These commands are tailored to your hardware.")
        print("  To apply this config automatically to every run:")
        print("    python scripts/study_runner.py --doctor --apply")
        print("    memtuner doctor --apply")
        print()

        def _cmd(label: str, cmd: str) -> None:
            print(f"  # {label}")
            print(f"  {cmd}")
            print()

        ds_arg = "--gold-dataset data/input/locomo10.json"

        # Always available
        _cmd("Sanity check — BM25 + Recency only, ~45s, no GPU needed",
             f"python scripts/study_runner.py {ds_arg} --mode quick --workers {workers}")

        if has_st and has_torch:
            skip_arg = f"--skip-models {' '.join(skip_models)}" if skip_models else ""
            full_cmd = f"python scripts/study_runner.py {ds_arg} --mode full --workers {workers} {skip_arg}".strip()
            _cmd("Full study — all phases", full_cmd)
            _cmd("Statistical run — 3 seeds for 95% bootstrap CIs (3× longer)",
                 f"python scripts/study_runner.py {ds_arg} --mode full --seeds 42 123 456 --workers {workers} {skip_arg}".strip())
        else:
            _cmd("Full study — BM25 + decay only (no embedding models)",
                 f"python scripts/study_runner.py {ds_arg} --mode full --phases 1 5 --workers {workers}")
        print()

    print(f"  {'─' * 56}")
    print("  Run with --apply to write this config to .env automatically.")
    print(f"  {'─' * 56}")
    print()
