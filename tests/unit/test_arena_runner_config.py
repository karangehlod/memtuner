from __future__ import annotations

import os
import sys

import pytest

import scripts.arena_runner as arena_runner


def test_arena_runner_defaults_generator_to_judge_model(monkeypatch) -> None:
    for variable in (
        "BENCHMARK_JUDGE_MODEL",
        "BENCHMARK_JUDGE_BASE_URL",
        "BENCHMARK_LLM_BASE_URL",
        "BENCHMARK_LLM_MODEL",
    ):
        monkeypatch.delenv(variable, raising=False)

    arena_runner._configure_judge_environment(
        "local-judge",
        "http://127.0.0.1:18777/v1",
    )

    assert os.environ["BENCHMARK_JUDGE_MODEL"] == "local-judge"
    assert os.environ["BENCHMARK_LLM_MODEL"] == "local-judge"
    assert os.environ["BENCHMARK_JUDGE_BASE_URL"] == "http://127.0.0.1:18777/v1"
    assert os.environ["BENCHMARK_LLM_BASE_URL"] == "http://127.0.0.1:18777/v1"


def test_arena_runner_preserves_separate_generator_model(monkeypatch) -> None:
    monkeypatch.setenv("BENCHMARK_LLM_MODEL", "separate-generator")

    arena_runner._configure_judge_environment(
        "local-judge",
        "http://127.0.0.1:18777/v1",
    )

    assert os.environ["BENCHMARK_LLM_MODEL"] == "separate-generator"


def test_arena_runner_exposes_opt_in_query_audit(capsys, monkeypatch) -> None:
    monkeypatch.setattr(sys, "argv", ["arena_runner.py", "--help"])

    with pytest.raises(SystemExit) as exit_info:
        arena_runner.main()

    assert exit_info.value.code == 0
    assert "--query-audit" in capsys.readouterr().out
