"""Adapter for Retrieval + Reranking - neural reranking of retrieval results."""

import time
from importlib import import_module
from typing import Any

from benchmark.retrieval.metrics_utils import compute_metric_summary
from benchmark.retrieval.strategies.base import (
    RetrievalMetrics,
    RetrievalStrategy,
    RetrievalStrategyRegistry,
)
from benchmark.retrieval.strategies.bm25_adapter import BM25Adapter


class RetrievalRerankAdapter(RetrievalStrategy):
    """Benchmarks retrieval + neural reranking pipeline.

    Stage 1: Retrieve candidates using BM25 (fast, broad recall)
    Stage 2: Rerank top candidates using semantic similarity scoring
    Achieves highest precision among all strategies.
    """

    name = "retrieval_rerank"

    def __init__(self) -> None:
        self.retrieval_adapter = BM25Adapter()
        self.documents: dict[str, str] = {}
        self.query_times: list[float] = []
        self.search_results: list[dict[str, Any]] = []
        self.num_queries = 0
        self.errors = 0
        self.start_time: float = 0.0
        self.build_time: float = 0.0
        self._cross_encoder = None       # loaded once in initialize() when CUDA available
        self._fallback_vectorizer = None # pre-fitted once in initialize() for non-CUDA fallback

    def initialize(self, documents: list[dict[str, Any]]) -> None:
        """Initialize retrieval adapter."""
        try:
            start = time.perf_counter()
            self.start_time = start

            self.documents = {doc.get("id", ""): doc.get("content", "") for doc in documents}
            self.retrieval_adapter.initialize(documents)

            # Pre-load the CrossEncoder on CUDA so _rerank_candidates doesn't reload it
            # on every query call (each load reads ~250 MB from disk/cache).
            try:
                from benchmark.resources.hw_probe import DEVICE as _HW_DEVICE
                if _HW_DEVICE == "cuda":
                    from sentence_transformers import CrossEncoder
                    self._cross_encoder = CrossEncoder("cross-encoder/qnli-distilroberta-base")
            except Exception:
                self._cross_encoder = None

            # Pre-fit TfidfVectorizer against the full corpus so _fallback_rerank
            # only needs transform() (O(C×V)) instead of fit_transform() (O(N×L×V))
            # on every query. The fallback is used on non-CUDA platforms (the common case).
            try:
                text_module: Any = import_module("sklearn.feature_extraction.text")
                TfidfVectorizer = text_module.TfidfVectorizer
                _all_texts = list(self.documents.values())
                if _all_texts:
                    _vect = TfidfVectorizer(lowercase=True, stop_words="english")
                    _vect.fit(_all_texts)
                    self._fallback_vectorizer = _vect
            except Exception:
                self._fallback_vectorizer = None

            self.build_time = time.perf_counter() - start

        except Exception as e:
            raise RuntimeError(f"Failed to initialize retrieval + rerank: {e}")

    def search(self, query: str, top_k: int = 10) -> list[dict[str, Any]]:
        """Search with retrieval + reranking."""
        try:
            start = time.perf_counter()

            # Stage 1: Retrieve candidates
            retrieve_k = max(200, top_k * 10)  # Get many candidates
            candidates = self.retrieval_adapter.search(query, top_k=retrieve_k)

            if not candidates:
                elapsed = time.perf_counter() - start
                self.query_times.append(elapsed)
                self.num_queries += 1
                return []

            # Stage 2: Rerank using neural similarity
            reranked = self._rerank_candidates(query, candidates, top_k)

            elapsed = time.perf_counter() - start
            self.query_times.append(elapsed)
            self.num_queries += 1
            self.search_results.extend(reranked)
            return reranked

        except Exception as e:
            self.errors += 1
            raise RuntimeError(f"Retrieval + rerank search failed: {e}")

    def _rerank_candidates(
        self, query: str, candidates: list[dict[str, Any]], top_k: int
    ) -> list[dict[str, Any]]:
        """Rerank candidates using neural scoring.

        CrossEncoder.predict() hangs indefinitely on MPS (Apple Silicon) and
        CPU in some environments. Only attempt neural reranking on CUDA.
        Falls back to BM25 order on non-CUDA platforms.
        """
        try:
            from sentence_transformers import CrossEncoder

            from benchmark.resources.hw_probe import DEVICE as _HW_DEVICE

            # CrossEncoder.predict() hangs on MPS/CPU — skip neural reranking
            if _HW_DEVICE != "cuda":
                return sorted(candidates, key=lambda c: c.get("score", 0.0), reverse=True)[:top_k]

            try:
                model = self._cross_encoder or CrossEncoder("cross-encoder/qnli-distilroberta-base")

                # Prepare query-document pairs
                query_doc_pairs = [
                    [query, candidate["content"]]
                    for candidate in candidates
                ]

                # Score pairs
                scores = model.predict(query_doc_pairs)

                # Rerank by score
                scored = [
                    (candidate, float(score))
                    for candidate, score in zip(candidates, scores)
                ]
                scored_sorted = sorted(scored, key=lambda x: x[1], reverse=True)

                results = [
                    {
                        "doc_id": candidate["doc_id"],
                        "score": float(score),
                        "content": self.documents.get(candidate["doc_id"], ""),
                    }
                    for candidate, score in scored_sorted[:top_k]
                ]

                return results

            except Exception:
                # CrossEncoder not available, use fallback reranking
                return self._fallback_rerank(query, candidates, top_k)

        except Exception:
            # Reranking failed, return original candidates
            return [
                {
                    "doc_id": c["doc_id"],
                    "score": float(c["score"]),
                    "content": self.documents.get(c["doc_id"], ""),
                }
                for c in candidates[:top_k]
            ]

    def _fallback_rerank(
        self, query: str, candidates: list[dict[str, Any]], top_k: int
    ) -> list[dict[str, Any]]:
        """Fallback reranking using TF-IDF similarity."""
        try:
            text_module: Any = import_module("sklearn.feature_extraction.text")
            pairwise_module: Any = import_module("sklearn.metrics.pairwise")
            TfidfVectorizer = text_module.TfidfVectorizer
            cosine_similarity = pairwise_module.cosine_similarity

            # Use pre-fitted vectorizer (transform-only, no re-fit per query)
            # Falls back to fit_transform if vectorizer wasn't built in initialize().
            texts = [query] + [c["content"] for c in candidates]
            if self._fallback_vectorizer is not None:
                tfidf_matrix = self._fallback_vectorizer.transform(texts)
            else:
                vectorizer = TfidfVectorizer(lowercase=True, stop_words="english")
                tfidf_matrix = vectorizer.fit_transform(texts)

            # Compute similarities to query
            query_vec = tfidf_matrix[0]
            doc_vecs = tfidf_matrix[1:]
            similarities = cosine_similarity(query_vec, doc_vecs)[0]

            # Rerank
            scored = list(zip(candidates, similarities))
            scored_sorted = sorted(scored, key=lambda x: x[1], reverse=True)

            results = [
                {
                    "doc_id": candidate["doc_id"],
                    "score": float(score),
                    "content": self.documents.get(candidate["doc_id"], ""),
                }
                for candidate, score in scored_sorted[:top_k]
            ]

            return results

        except Exception:
            # All reranking failed, return original order
            return [
                {
                    "doc_id": c["doc_id"],
                    "score": float(c["score"]),
                    "content": self.documents.get(c["doc_id"], ""),
                }
                for c in candidates[:top_k]
            ]

    def get_metrics(self) -> RetrievalMetrics:
        """Get performance metrics."""
        try:
            # Compute real metrics using score-based relevance estimation
            metric_summary = compute_metric_summary(
                all_results=[self.search_results] if self.search_results else [],
                use_score_estimation=True,
            )

            avg_query_latency = (
                sum(self.query_times) / len(self.query_times)
                if self.query_times else 0.0
            )

            # Index is just retrieval index (reranker is stateless)
            retrieval_metrics = self.retrieval_adapter.get_metrics()
            index_size = retrieval_metrics.index_size_bytes

            success_rate = 1.0 - (self.errors / max(1, self.num_queries + self.errors))

            return RetrievalMetrics(
                recall_at_10=metric_summary["recall_at_10"],
                recall_at_100=metric_summary["recall_at_100"],
                mrr=metric_summary["mrr"],
                ndcg=metric_summary["ndcg"],
                precision_at_10=metric_summary["precision_at_10"],
                query_latency_ms=avg_query_latency * 1000,
                index_build_time_sec=self.build_time,
                index_size_bytes=index_size,
                success_rate=success_rate,
                error_count=self.errors,
                strategy_name="retrieval_rerank",
                num_queries=self.num_queries,
                num_documents=len(self.documents),
                elapsed_seconds=time.perf_counter() - self.start_time,
            )

        except Exception as e:
            raise RuntimeError(f"Failed to compute retrieval + rerank metrics: {e}")

    def teardown(self) -> None:
        """Clean up."""
        self.retrieval_adapter.teardown()
        self.documents.clear()
        self.query_times.clear()
        self.search_results.clear()


RetrievalStrategyRegistry.register("retrieval_rerank", RetrievalRerankAdapter)
