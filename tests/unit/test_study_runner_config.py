from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import scripts.study_runner as study_runner


def test_study_runner_dotenv_resolves_secret_references(
    tmp_path: Path,
    monkeypatch,
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "BENCHMARK_JUDGE_API_KEY=synthetic-key\n"
        "BENCHMARK_LLM_API_KEY=${BENCHMARK_JUDGE_API_KEY}\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("BENCHMARK_JUDGE_API_KEY", raising=False)
    monkeypatch.delenv("BENCHMARK_LLM_API_KEY", raising=False)

    study_runner._load_dotenv(str(tmp_path))

    assert os.environ["BENCHMARK_LLM_API_KEY"] == "synthetic-key"


def test_environment_endpoint_does_not_enable_stage_a_judge(
    monkeypatch,
    capsys,
) -> None:
    monkeypatch.setenv("BENCHMARK_JUDGE_MODEL", "stale-env-model")
    monkeypatch.setenv("BENCHMARK_JUDGE_BASE_URL", "http://127.0.0.1:18180/v1")
    args = SimpleNamespace(judge_model="", ollama_url="")

    study_runner._configure_study_judge(
        args,
        {"judge": {"model": "pinned-model"}},
    )

    assert args.judge_model == "pinned-model"
    assert "BENCHMARK_JUDGE_MODEL" not in os.environ
    assert "LLM judge enabled" not in capsys.readouterr().out


def test_explicit_endpoint_enables_configured_study_judge(
    monkeypatch,
) -> None:
    monkeypatch.delenv("BENCHMARK_JUDGE_MODEL", raising=False)
    monkeypatch.setenv("BENCHMARK_JUDGE_BASE_URL", "http://127.0.0.1:18180/v1")
    args = SimpleNamespace(judge_model="", ollama_url="http://judge.local/v1")

    study_runner._configure_study_judge(
        args,
        {"judge": {"model": "pinned-model"}},
    )

    assert args.judge_model == "pinned-model"
    assert os.environ["BENCHMARK_JUDGE_MODEL"] == "pinned-model"
    assert os.environ["BENCHMARK_JUDGE_BASE_URL"] == "http://judge.local/v1"
