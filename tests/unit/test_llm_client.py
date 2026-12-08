import httpx
import pytest

from benchmark.judge.llm_client import LLMClient, LLMConfig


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
