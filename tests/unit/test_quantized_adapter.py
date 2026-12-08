"""Regression tests for quantized dense retrieval arithmetic."""

import sys
from types import ModuleType

import numpy as np

from benchmark.retrieval.strategies.quantized_adapter import QuantizedAdapter


def _install_sentence_transformer_stub(monkeypatch, embedding: np.ndarray) -> None:
    module = ModuleType("sentence_transformers")

    class StubSentenceTransformer:
        def __init__(self, model_name: str) -> None:
            self.model_name = model_name

        def encode(self, texts: list[str], show_progress_bar: bool = False) -> np.ndarray:
            del show_progress_bar
            return np.repeat(embedding[np.newaxis, :], len(texts), axis=0)

    module.SentenceTransformer = StubSentenceTransformer  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)


def test_initialize_saturates_embeddings_to_int8_range(monkeypatch) -> None:
    _install_sentence_transformer_stub(monkeypatch, np.array([1.5, 0.0], dtype=np.float32))
    adapter = QuantizedAdapter()

    adapter.initialize([{"id": "doc", "content": "document"}])

    assert adapter.embeddings["doc"] == [127, 0]


def test_search_avoids_int8_overflow_when_computing_distances(monkeypatch) -> None:
    _install_sentence_transformer_stub(monkeypatch, np.array([1.27, 0.0], dtype=np.float32))
    adapter = QuantizedAdapter()
    adapter.documents = {"far": "far", "near": "near"}
    adapter.embeddings = {"far": [-128, 0], "near": [126, 0]}

    results = adapter.search("query", top_k=2)

    assert [result["doc_id"] for result in results] == ["near", "far"]
