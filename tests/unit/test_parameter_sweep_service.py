"""Unit tests for the parameter sweep service."""

import pytest

from benchmark.services.parameter_sweep_service import ParameterSweepService


def test_uses_one_worker_when_cpu_count_is_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "benchmark.services.parameter_sweep_service.os.cpu_count",
        lambda: None,
    )

    service = ParameterSweepService()

    assert service.max_workers == 1
