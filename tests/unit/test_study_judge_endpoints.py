"""`--ollama-url` enables the judge but must not leave the generator stranded.

The judge pipeline uses two LLM roles: an answer generator
(`BENCHMARK_LLM_BASE_URL`) and a judge (`BENCHMARK_JUDGE_BASE_URL`). Passing
`--ollama-url` forces the judge endpoint but only `setdefault`s the generator,
so a stale `.env` generator URL survives. A verified run then failed all six
cells with `Cannot connect to LLM at http://127.0.0.1:18180/v1` — an endpoint
the user never typed.
"""

from __future__ import annotations

import pytest

from scripts.study_runner import describe_evaluator_endpoints


@pytest.mark.unit
def test_mismatch_is_reported_naming_both_endpoints(monkeypatch) -> None:
    monkeypatch.setenv("BENCHMARK_LLM_BASE_URL", "http://127.0.0.1:18180/v1")

    note = describe_evaluator_endpoints("http://127.0.0.1:18921/v1")

    assert note is not None
    assert "18180" in note, "must name the generator endpoint actually in use"
    assert "18921" in note, "must name the judge endpoint that was requested"


@pytest.mark.unit
def test_matching_endpoints_produce_no_note(monkeypatch) -> None:
    monkeypatch.setenv("BENCHMARK_LLM_BASE_URL", "http://127.0.0.1:18921/v1")

    assert describe_evaluator_endpoints("http://127.0.0.1:18921/v1") is None


@pytest.mark.unit
def test_unset_generator_produces_no_note(monkeypatch) -> None:
    """An unset generator inherits the judge endpoint, so there is nothing to warn about."""
    monkeypatch.delenv("BENCHMARK_LLM_BASE_URL", raising=False)

    assert describe_evaluator_endpoints("http://127.0.0.1:18921/v1") is None


@pytest.mark.unit
def test_no_judge_endpoint_produces_no_note(monkeypatch) -> None:
    monkeypatch.setenv("BENCHMARK_LLM_BASE_URL", "http://127.0.0.1:18180/v1")

    assert describe_evaluator_endpoints("") is None
