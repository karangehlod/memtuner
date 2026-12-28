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


def test_query_audit_help_does_not_overclaim_exclusion(capsys, monkeypatch) -> None:
    """The trace omits those *fields*, but model text may still quote them."""
    monkeypatch.setattr(sys, "argv", ["arena_runner.py", "--help"])

    with pytest.raises(SystemExit):
        arena_runner.main()

    help_text = " ".join(capsys.readouterr().out.split())

    assert "may quote" in help_text
    assert "raw query, gold answer, and retrieved context are excluded" not in help_text


def test_query_audit_warns_when_output_dir_is_not_git_ignored(tmp_path) -> None:
    """A tracked output directory would stage dataset-derived text into a repo."""
    import subprocess

    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    (tmp_path / ".gitignore").write_text("ignored_out/\n", encoding="utf-8")

    ignored = tmp_path / "ignored_out" / "study_x"
    tracked = tmp_path / "tracked_out" / "study_x"
    ignored.mkdir(parents=True)
    tracked.mkdir(parents=True)

    assert arena_runner._query_audit_location_warning(ignored) is None

    warning = arena_runner._query_audit_location_warning(tracked)
    assert warning is not None
    assert str(tracked) in warning


def test_query_audit_location_warning_is_silent_outside_a_repo(tmp_path) -> None:
    """Outside a git checkout the runner cannot decide, so it must not cry wolf."""
    assert arena_runner._query_audit_location_warning(tmp_path) is None


def test_explicit_judge_url_overrides_an_env_file_value(monkeypatch) -> None:
    """`--judge-url` must beat a stale `.env` value — CLI wins over env files.

    `_load_repo_env()` populates BENCHMARK_JUDGE_BASE_URL from `.env` before
    argument handling, so `setdefault` made the flag a no-op: a run would report
    "LLM judge: model @ <flag url>" while actually calling the `.env` endpoint.
    """
    monkeypatch.setenv("BENCHMARK_JUDGE_BASE_URL", "http://127.0.0.1:18180/v1")
    monkeypatch.delenv("BENCHMARK_LLM_MODEL", raising=False)

    arena_runner._configure_judge_environment(
        "local-judge",
        "http://127.0.0.1:18921/v1",
    )

    assert os.environ["BENCHMARK_JUDGE_BASE_URL"] == "http://127.0.0.1:18921/v1"


def test_explicit_judge_url_also_redirects_an_unset_generator(monkeypatch) -> None:
    monkeypatch.delenv("BENCHMARK_LLM_BASE_URL", raising=False)
    monkeypatch.delenv("BENCHMARK_LLM_MODEL", raising=False)

    arena_runner._configure_judge_environment("j", "http://127.0.0.1:18921/v1")

    assert os.environ["BENCHMARK_LLM_BASE_URL"] == "http://127.0.0.1:18921/v1"


def test_separately_configured_generator_endpoint_is_preserved(monkeypatch) -> None:
    """A deliberate split generator/judge deployment must keep working."""
    monkeypatch.setenv("BENCHMARK_LLM_BASE_URL", "http://127.0.0.1:19999/v1")
    monkeypatch.delenv("BENCHMARK_LLM_MODEL", raising=False)

    arena_runner._configure_judge_environment("j", "http://127.0.0.1:18921/v1")

    assert os.environ["BENCHMARK_LLM_BASE_URL"] == "http://127.0.0.1:19999/v1"
    assert os.environ["BENCHMARK_JUDGE_BASE_URL"] == "http://127.0.0.1:18921/v1"
