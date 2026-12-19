import httpx
import pytest

from benchmark.judge.llm_client import (
    LLMClient,
    LLMConfig,
    get_judge_config,
    get_llm_config,
)


def test_generate_rejects_non_string_response_content(monkeypatch) -> None:
    client = LLMClient(LLMConfig("https://example.test/v1", "key", "model"))
    response = httpx.Response(
        200,
        json={"choices": [{"message": {"content": 42}}]},
        request=httpx.Request("POST", "https://example.test/v1/chat/completions"),
    )
    monkeypatch.setattr(client._client, "post", lambda *_args, **_kwargs: response)

    try:
        with pytest.raises(RuntimeError, match="LLM response content must be a string"):
            client.generate("prompt")
    finally:
        client.close()


def test_llm_config_uses_generation_token_limit_from_environment(monkeypatch) -> None:
    monkeypatch.setenv("BENCHMARK_LLM_MAX_TOKENS", "128")
    monkeypatch.delenv("BENCHMARK_JUDGE_MAX_TOKENS", raising=False)

    assert get_llm_config().max_tokens == 128


def test_judge_config_uses_judge_token_limit_and_inherits_generation_limit(
    monkeypatch,
) -> None:
    monkeypatch.setenv("BENCHMARK_LLM_MAX_TOKENS", "128")
    monkeypatch.setenv("BENCHMARK_JUDGE_MAX_TOKENS", "16")

    assert get_llm_config().max_tokens == 128
    assert get_judge_config().max_tokens == 16

    monkeypatch.delenv("BENCHMARK_JUDGE_MAX_TOKENS")
    assert get_judge_config().max_tokens == 128


@pytest.mark.parametrize(
    "variable,value",
    [
        ("BENCHMARK_LLM_MAX_TOKENS", "not-a-number"),
        ("BENCHMARK_LLM_MAX_TOKENS", "0"),
        ("BENCHMARK_JUDGE_MAX_TOKENS", "-1"),
    ],
)
def test_token_limits_reject_invalid_environment_values(
    monkeypatch,
    variable: str,
    value: str,
) -> None:
    monkeypatch.setenv(variable, value)

    with pytest.raises(ValueError, match=variable):
        get_judge_config() if variable.startswith("BENCHMARK_JUDGE") else get_llm_config()


def test_llm_config_keeps_legacy_token_limit_when_unset(monkeypatch) -> None:
    monkeypatch.delenv("BENCHMARK_LLM_MAX_TOKENS", raising=False)
    monkeypatch.delenv("BENCHMARK_JUDGE_MAX_TOKENS", raising=False)

    assert LLMConfig("https://example.test/v1", "key", "model").max_tokens == 500
    assert get_llm_config().max_tokens == 500
    assert get_judge_config().max_tokens == 500
