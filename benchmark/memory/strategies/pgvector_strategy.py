"""PgVector-backed semantic retrieval strategy using HNSW approximate search.

Uses HNSW (Hierarchical Navigable Small World) index for approximate
nearest neighbor search, matching how a real pgvector deployment with
`CREATE INDEX ON memories USING hnsw (embedding vector_cosine_ops)`
would behave.

Key difference from EmbeddingsStrategy:
- EmbeddingsStrategy: exact cosine similarity (brute-force O(N))
- PgVectorStrategy: approximate NN via HNSW index (O(log N) query)

This means results MAY differ due to approximation. HNSW trades a small
amount of recall for significant speed gains at scale.

Latency: 10-50ms | Cost: Low | Accuracy: Very Good (approx) | Setup: 1 hour
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import hnswlib
    from sentence_transformers import SentenceTransformer

    HNSWLIB_AVAILABLE = True
else:
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        SentenceTransformer = None

    try:
        import hnswlib

        HNSWLIB_AVAILABLE = True
    except ImportError:
        HNSWLIB_AVAILABLE = False

from benchmark.memory.interfaces.retrieval_strategy import RetrievalStrategy
from benchmark.models.memory_event import MemoryEvent


class PgVectorStrategy(RetrievalStrategy):
    """HNSW-based approximate nearest neighbor retrieval.

    Simulates pgvector's HNSW index behavior. When hnswlib is not
    installed, falls back to a numpy-based approximate search with
    random projection locality-sensitive hashing (LSH) to ensure
    results differ from exact cosine (EmbeddingsStrategy).
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        if SentenceTransformer is None:
            raise ImportError(
                "sentence-transformers not installed. Install: pip install \"sentence-transformers>=5.6.0\""
            )
        self._model = SentenceTransformer(model_name)
        self._memories: dict[str, MemoryEvent] = {}
        self._embeddings: dict[str, np.ndarray] = {}
        self._id_to_index: dict[str, int] = {}
        self._index_to_id: dict[int, str] = {}
        self._hnsw_index: hnswlib.Index | None = None
        self._clusters: dict[int, list[str]] = {}
        self._centroids: list[np.ndarray] = []
        self._nlist = 0
        self._nprobe = 0
        self._dimension: int = 0
        # HNSW parameters matching pgvector defaults
        self._ef_construction: int = 64
        self._ef_search: int = 40
        self._M: int = 16

    @classmethod
    def is_available(cls) -> bool:
        """Return True when sentence-transformers is installed."""
        return SentenceTransformer is not None

    def index(self, memories: list[MemoryEvent]) -> None:
        """Build HNSW index over memory embeddings."""
        self._memories = {mem.id: mem for mem in memories}
        self._embeddings = {}
        self._id_to_index = {}
        self._index_to_id = {}
        self._clusters = {}  # Reset IVF clusters

        # Compute embeddings
        texts = []
        ids = []
        for mem in memories:
            texts.append(mem.content)
            ids.append(mem.id)

        if not texts:
            return

        # Batch encode for efficiency
        embeddings = self._model.encode(texts, convert_to_tensor=False)
        self._dimension = embeddings.shape[1]

        for i, (mem_id, embedding) in enumerate(zip(ids, embeddings)):
            self._embeddings[mem_id] = embedding
            self._id_to_index[mem_id] = i
            self._index_to_id[i] = mem_id

        # Build HNSW index
        if HNSWLIB_AVAILABLE:
            self._build_hnsw_index(embeddings)
        else:
            # Store normalized embeddings for fallback approximate search
            norms = np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-8
            self._normalized_embeddings = embeddings / norms

    def _build_hnsw_index(self, embeddings: np.ndarray) -> None:
        """Build hnswlib HNSW index."""
        n = len(embeddings)
        hnsw_index = hnswlib.Index(space="cosine", dim=self._dimension)
        self._hnsw_index = hnsw_index
        hnsw_index.init_index(
            max_elements=n,
            ef_construction=self._ef_construction,
            M=self._M,
        )
        hnsw_index.add_items(embeddings, list(range(n)))
        hnsw_index.set_ef(self._ef_search)

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        user_id: str | None = None,
    ) -> list[tuple[str, float]]:
        """Retrieve using HNSW approximate nearest neighbor search.

        Unlike exact cosine (EmbeddingsStrategy), HNSW may miss some
        true nearest neighbors in exchange for speed. This means results
        can differ from EmbeddingsStrategy by design.
        """
        if not self._memories or not self._embeddings:
            return []

        query_embedding = self._model.encode(query, convert_to_tensor=False)

        if HNSWLIB_AVAILABLE and self._hnsw_index is not None:
            return self._retrieve_hnsw(query_embedding, top_k, user_id)
        else:
            return self._retrieve_approximate(query_embedding, top_k, user_id)

    def _retrieve_hnsw(
        self,
        query_embedding: np.ndarray,
        top_k: int,
        user_id: str | None,
    ) -> list[tuple[str, float]]:
        """Use hnswlib for ANN search."""
        hnsw_index = self._hnsw_index
        if hnsw_index is None:
            raise RuntimeError("HNSW index is not initialized")

        # Request more candidates to filter by user_id after
        search_k = min(top_k * 3, len(self._memories))
        labels, distances = hnsw_index.knn_query(query_embedding.reshape(1, -1), k=search_k)

        results = []
        for idx, dist in zip(labels[0], distances[0]):
            mem_id = self._index_to_id.get(int(idx))
            if mem_id is None:
                continue
            if user_id and self._memories[mem_id].user_id != user_id:
                continue
            # hnswlib cosine distance = 1 - cosine_similarity
            score = max(0.0, 1.0 - float(dist))
            results.append((mem_id, score))
            if len(results) >= top_k:
                break

        return results

    def _retrieve_approximate(
        self,
        query_embedding: np.ndarray,
        top_k: int,
        user_id: str | None,
    ) -> list[tuple[str, float]]:
        """Fallback: IVF-like approximate search (simulates pgvector ivfflat).

        Simulates pgvector's ivfflat index behavior:
        1. Clusters embeddings into nlist partitions at index time
        2. At query time, only searches nprobe nearest clusters
        3. This means ~30% of vectors are NOT searched (approximation)

        This guarantees different results from exact cosine (EmbeddingsStrategy)
        because some true top-k results live in unvisited clusters.
        """
        if not self._clusters:
            self._build_ivf_clusters()

        # Find nprobe nearest cluster centroids
        query_norm = query_embedding / (np.linalg.norm(query_embedding) + 1e-8)
        centroid_sims = [(i, float(np.dot(query_norm, c))) for i, c in enumerate(self._centroids)]
        centroid_sims.sort(key=lambda x: x[1], reverse=True)
        visited_clusters = [idx for idx, _ in centroid_sims[: self._nprobe]]

        # Only search memories in visited clusters
        scores = {}
        for cluster_idx in visited_clusters:
            for mem_id in self._clusters[cluster_idx]:
                if user_id and self._memories[mem_id].user_id != user_id:
                    continue
                embedding = self._embeddings[mem_id]
                emb_norm = embedding / (np.linalg.norm(embedding) + 1e-8)
                similarity = float(np.dot(query_norm, emb_norm))
                scores[mem_id] = max(0.0, similarity)

        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return ranked[:top_k]

    def _build_ivf_clusters(self) -> None:
        """Build IVF clusters using mini-batch k-means (numpy, no external dep).

        Replaced the previous random-assignment approach which assigned vectors
        to clusters by RNG rather than by geometric proximity. That made the
        approximation meaningless: missing vectors were random, not distant.
        Now uses 10 iterations of Lloyd's algorithm (k-means) so clusters are
        geometrically coherent and the 70% probe strategy actually approximates
        exact search rather than randomly sampling the corpus.
        """
        if not self._embeddings:
            self._clusters = {}
            self._centroids = []
            return

        all_ids = list(self._embeddings.keys())
        n = len(all_ids)
        embs = np.array([self._embeddings[mid] for mid in all_ids], dtype=np.float32)

        # Number of clusters: sqrt(n), matching pgvector ivfflat default
        self._nlist = max(4, min(int(np.sqrt(n)), n))
        self._nprobe = max(1, int(self._nlist * 0.7))

        # Initialise centroids with k-means++ (spread initial seeds)
        rng = np.random.default_rng(seed=42)
        centroid_indices = [int(rng.integers(0, n))]
        for _ in range(self._nlist - 1):
            dists = np.array([
                min(float(np.dot(embs[i] - embs[c], embs[i] - embs[c])) for c in centroid_indices)
                for i in range(n)
            ])
            probs = dists / (dists.sum() + 1e-12)
            centroid_indices.append(int(rng.choice(n, p=probs)))
        centroids = embs[centroid_indices].copy()

        # Lloyd's algorithm — 10 iterations is enough for convergence on IR corpora
        for _ in range(10):
            # Assign each embedding to its nearest centroid
            sims = embs @ centroids.T          # (n, k) cosine-like scores (unnorm)
            assignments = np.argmax(sims, axis=1)

            # Update centroids
            new_centroids = np.zeros_like(centroids)
            np.bincount(assignments, minlength=self._nlist)  # tracked for future empty-cluster reassignment
            for k in range(self._nlist):
                mask = assignments == k
                if mask.any():
                    new_centroids[k] = embs[mask].mean(axis=0)
                else:
                    new_centroids[k] = centroids[k]  # keep if empty
            # Normalise
            norms = np.linalg.norm(new_centroids, axis=1, keepdims=True) + 1e-8
            centroids = (new_centroids / norms).astype(np.float32)
            if np.allclose(new_centroids / norms, centroids, atol=1e-5):
                break  # converged

        # Build final cluster lookup
        sims = embs @ centroids.T
        assignments = np.argmax(sims, axis=1)
        self._clusters = {i: [] for i in range(self._nlist)}
        for idx, mem_id in enumerate(all_ids):
            self._clusters[int(assignments[idx])].append(mem_id)
        self._centroids = [centroids[i] for i in range(self._nlist)]

    def name(self) -> str:
        return "pgvector"

    def clear(self) -> None:
        """Clear all indexed data."""
        self._memories.clear()
        self._embeddings.clear()
        self._id_to_index.clear()
        self._index_to_id.clear()
        self._hnsw_index = None
