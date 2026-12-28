"""End-to-end judge pipeline against a real local OpenAI-compatible server.

The retrieve -> generate -> judge path had no automated coverage: existing tests
either mock `httpx` or inject a fake client, so nothing exercised `LLMClient`'s
actual HTTP request, URL joining, response parsing, or score extraction. A full
`--mode full` study run cannot cover it either, because it silently skips
judging when no endpoint is configured.

This spins up a stdlib HTTP server on an ephemeral port, points the benchmark's
environment variables at it, and drives the real `EndToEndEvaluator`. No model
weights, no GPU, no network beyond loopback.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from benchmark.judge.evaluator import EndToEndEvaluator
from benchmark.judge.llm_client import LLMClient, get_judge_config, get_llm_config

# The judge system prompt opens with this; used to tell the two roles apart.
_JUDGE_MARKER = "You are an evaluation judge"

GENERATED_ANSWER = "The user prefers Postgres over Pinecone for vector storage."
JUDGE_SCORE_TEXT = "4"


class _FakeOpenAIHandler(BaseHTTPRequestHandler):
    """Minimal OpenAI-compatible endpoint: /v1/models and /v1/chat/completions."""

    # Collected across requests so tests can assert on what was actually sent.
    received: list[dict] = []

    def log_message(self, *args: object) -> None:
        return

    def _send_json(self, payload: dict, status: int = 200) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path.endswith("/models"):
            self._send_json({"data": [{"id": "fake-judge-model"}]})
        else:
            self._send_json({"error": "not found"}, status=404)

    def do_POST(self) -> None:
        if not self.path.endswith("/chat/completions"):
            self._send_json({"error": "not found"}, status=404)
            return

        length = int(self.headers.get("Content-Length", "0"))
        request = json.loads(self.rfile.read(length) or b"{}")
        type(self).received.append(request)

        system = next(
            (m["content"] for m in request.get("messages", []) if m["role"] == "system"),
            "",
        )
        content = JUDGE_SCORE_TEXT if _JUDGE_MARKER in system else GENERATED_ANSWER
        self._send_json({"choices": [{"message": {"role": "assistant", "content": content}}]})


@pytest.fixture
def fake_llm_endpoint(monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    """Run the fake server and point every benchmark LLM variable at it."""
    _FakeOpenAIHandler.received = []
    server = HTTPServer(("127.0.0.1", 0), _FakeOpenAIHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{server.server_port}/v1"

    for variable in (
        "BENCHMARK_LLM_BASE_URL",
        "BENCHMARK_JUDGE_BASE_URL",
        "BENCHMARK_OPENAI_BASE_URL",
    ):
        monkeypatch.setenv(variable, base_url)
    for variable in ("BENCHMARK_LLM_MODEL", "BENCHMARK_JUDGE_MODEL"):
        monkeypatch.setenv(variable, "fake-judge-model")
    for variable in ("BENCHMARK_LLM_API_KEY", "BENCHMARK_JUDGE_API_KEY"):
        monkeypatch.setenv(variable, "not-needed")

    try:
        yield base_url
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


@pytest.mark.integration
def test_llm_client_reaches_a_real_endpoint(fake_llm_endpoint: str) -> None:
    """Covers real URL joining — base_url ends in /v1, the client asks for /models."""
    client = LLMClient(get_judge_config())
    try:
        assert client.is_available() is True
        assert client.generate(prompt="hello", system="plain") == GENERATED_ANSWER
    finally:
        client.close()


@pytest.mark.integration
def test_end_to_end_judge_scores_over_real_http(fake_llm_endpoint: str) -> None:
    """The full retrieve -> generate -> judge path, including score parsing."""
    result = EndToEndEvaluator(judge_method="llm_judge").evaluate_query(
        query="Which database does the user prefer for vectors?",
        gold_answer="Postgres.",
        retrieved_memory_contents=[
            "The user prefers Postgres over Pinecone for vector storage",
            "The user dislikes managing extra infrastructure",
        ],
        retrieval_recall=1.0,
        include_audit_evidence=True,
    )

    assert result.judge_method == "llm_judge"
    # "4" out of 5 must normalise to 0.8, not stay on the 1-5 scale.
    assert result.judge_raw_score == 4
    assert result.judge_score == pytest.approx(0.8)
    assert result.generated_answer == GENERATED_ANSWER
    assert result.audit_generated_answer == GENERATED_ANSWER
    assert result.judge_raw_response == JUDGE_SCORE_TEXT
    assert result.memories_used_count == 2


@pytest.mark.integration
def test_generator_and_judge_are_two_distinct_calls(fake_llm_endpoint: str) -> None:
    """Guards the pipeline shape: one generation request, then one judging request."""
    EndToEndEvaluator(judge_method="llm_judge").evaluate_query(
        query="Which database does the user prefer for vectors?",
        gold_answer="Postgres.",
        retrieved_memory_contents=["The user prefers Postgres over Pinecone"],
        retrieval_recall=1.0,
    )

    requests = _FakeOpenAIHandler.received
    assert len(requests) == 2, f"expected generate + judge, got {len(requests)}"

    systems = [
        next(m["content"] for m in r["messages"] if m["role"] == "system") for r in requests
    ]
    assert _JUDGE_MARKER not in systems[0], "first call should be answer generation"
    assert _JUDGE_MARKER in systems[1], "second call should be judging"

    # The judge prompt carries the gold answer — the basis for the audit-trace
    # caveat in docs/ARENA_METHODOLOGY.md.
    judge_user = next(m["content"] for m in requests[1]["messages"] if m["role"] == "user")
    assert "Postgres." in judge_user


@pytest.mark.integration
def test_token_f1_path_makes_no_http_calls(fake_llm_endpoint: str) -> None:
    """token_f1 must stay offline even when an endpoint is configured."""
    result = EndToEndEvaluator(judge_method="token_f1").evaluate_query(
        query="Which database does the user prefer for vectors?",
        gold_answer="Postgres",
        retrieved_memory_contents=["The user prefers Postgres over Pinecone"],
        retrieval_recall=1.0,
    )

    assert result.judge_method == "token_f1"
    assert _FakeOpenAIHandler.received == []


@pytest.mark.integration
def test_is_llm_available_is_false_when_nothing_is_listening(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The no-endpoint path must report unavailable, never fabricate a score."""
    # Port 1 is reserved and never served.
    for variable in ("BENCHMARK_LLM_BASE_URL", "BENCHMARK_JUDGE_BASE_URL"):
        monkeypatch.setenv(variable, "http://127.0.0.1:1/v1")
    monkeypatch.setenv("BENCHMARK_LLM_MODEL", "unreachable")

    assert LLMClient(get_llm_config()).is_available() is False
    assert EndToEndEvaluator(judge_method="llm_judge").is_llm_available() is False
