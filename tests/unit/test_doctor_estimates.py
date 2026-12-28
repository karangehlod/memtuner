"""Runtime estimates must scale with the sweep, not be flat constants.

A verified `--mode full` run on LoCoMo (CUDA, 19 workers, 2 memory types,
90 cells) took ~80 minutes on 2026-12-28, while doctor advertised "~5 min".
Phases 3-5 are cell-count-driven sweeps; modelling them as fixed costs
understated them by 10-28x and made the estimate useless for planning.
"""

from __future__ import annotations

import pytest

from benchmark.cli.commands.doctor_command import estimate_run_times


@pytest.mark.unit
def test_full_mode_estimate_scales_with_memory_types() -> None:
    """Every embedding/hybrid/decay phase multiplies out by memory type."""
    one = estimate_run_times(workers=19, backend="cuda", n_models=5, n_memory_types=1)
    two = estimate_run_times(workers=19, backend="cuda", n_models=5, n_memory_types=2)

    assert two["full"] > one["full"]


@pytest.mark.unit
def test_full_mode_estimate_exceeds_default_which_exceeds_quick() -> None:
    times = estimate_run_times(workers=19, backend="cuda", n_models=5, n_memory_types=2)

    assert times["quick"] < times["default"] < times["full"]


@pytest.mark.unit
def test_cuda_full_estimate_is_in_the_measured_range() -> None:
    """Anchored on the 2026-12-28 verification run: 90 cells, ~80 min."""
    times = estimate_run_times(workers=19, backend="cuda", n_models=5, n_memory_types=2)

    assert 40 * 60 <= times["full"] <= 150 * 60, (
        f"full-mode estimate {times['full'] / 60:.0f} min is nowhere near the "
        "~80 min actually measured on this hardware"
    )


@pytest.mark.unit
def test_slower_backends_estimate_longer_than_cuda() -> None:
    cuda = estimate_run_times(workers=19, backend="cuda", n_models=5, n_memory_types=2)
    mps = estimate_run_times(workers=19, backend="mps", n_models=5, n_memory_types=2)
    cpu = estimate_run_times(workers=19, backend="cpu", n_models=5, n_memory_types=2)

    assert cuda["full"] < mps["full"] < cpu["full"]


@pytest.mark.unit
def test_doctor_reads_the_real_model_list_from_yaml() -> None:
    """`EMBEDDING_MODELS_LOCAL` is a deliberately empty backward-compat stub.

    Doctor used to count it and always collapse to one model, so the estimate
    ignored four of the five models the study actually sweeps.
    """
    from benchmark.cli.commands.doctor_command import configured_embedding_models

    models = configured_embedding_models()

    assert len(models) >= 4, f"expected the YAML model list, got {models}"
    assert any("bge-base" in m for m in models)


@pytest.mark.unit
def test_configured_models_respects_skip_list() -> None:
    from benchmark.cli.commands.doctor_command import configured_embedding_models

    everything = configured_embedding_models()
    skipped = configured_embedding_models(skip_models=["BAAI/bge-m3"])

    assert len(skipped) == len(everything) - 1
    assert not any("bge-m3" in m for m in skipped)
