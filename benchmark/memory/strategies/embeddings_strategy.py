"""Embedding-based semantic retrieval strategy.

Uses SentenceTransformers for semantic similarity matching.
Understands synonyms, paraphrasing, and semantic relevance.

OPTIMIZATIONS:
- Query embedding cache: Reuse embeddings for repeated queries (20-30% faster if queries repeat)
- Batch encoding: Memories indexed in batches (already implemented)
- Vectorized similarity: Matrix operations for fast retrieval

Latency: 50-200ms | Cost: Low | Accuracy: Excellent | Setup: 1 hour
"""

from __future__ import annotations

import contextlib
import hashlib
import os
from collections import deque
from typing import TYPE_CHECKING, Protocol, TypedDict, cast

import numpy as np

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer
else:
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        SentenceTransformer = None


class _SentenceTransformerKwargs(TypedDict, total=False):
    device: str
    cache_folder: str
    trust_remote_code: bool


from benchmark.resources.hw_probe import (
    CPU_CORES as _CPU_CORES,
)
from benchmark.resources.hw_probe import (
    CUDA_AVAILABLE as _CUDA_AVAILABLE,
)
from benchmark.resources.hw_probe import (
    DEVICE as _EMBEDDING_DEVICE,
)
from benchmark.resources.hw_probe import (
    MLX_AVAILABLE as _MLX_AVAILABLE,
)
from benchmark.resources.hw_probe import (
    MPS_AVAILABLE as _MPS_AVAILABLE,
)
from benchmark.resources.hw_probe import (
    embed_batch_size as _hw_embed_batch_size,
)
from benchmark.resources.mlx_embedder import MLXEmbedder as _MLXEmbedder

# Cap PyTorch intra-op threads to half of logical cores when a GPU is active,
# so the CPU doesn't compete with CUDA/MPS kernels and the OS scheduler.
try:
    import torch as _torch
    if _CUDA_AVAILABLE or _MPS_AVAILABLE:
        _cpu_cap = max(1, _CPU_CORES // 2)
        with contextlib.suppress(RuntimeError):  # already started — OMP_NUM_THREADS handles it
            _torch.set_num_threads(_cpu_cap)
except ImportError:
    pass

# Model singleton cache — avoids reloading 90-450 MB weights for every cell.
# Key: "<model_name>:<device>" so different devices stay separate.
# Max 2 models resident at once — evicts the oldest when full to free VRAM.
_MODEL_CACHE: dict[str, SentenceTransformer | _MLXEmbedder] = {}
_MODEL_CACHE_ORDER: deque[str] = deque()  # insertion-order LRU tracking; popleft() is O(1)
_MODEL_CACHE_MAX = 2                       # keep at most 2 models in VRAM at once


def _evict_model_cache_if_needed() -> None:
    """Evict the oldest cached model when the cache is at capacity."""
    while len(_MODEL_CACHE) >= _MODEL_CACHE_MAX:
        oldest_key = _MODEL_CACHE_ORDER.popleft()
        evicted = _MODEL_CACHE.pop(oldest_key, None)
        if evicted is not None:
            if not isinstance(evicted, _MLXEmbedder):
                # Move weights off GPU before deleting so VRAM is freed immediately.
                with contextlib.suppress(Exception):
                    evicted.to("cpu")
            del evicted
            with contextlib.suppress(Exception):
                if _CUDA_AVAILABLE:
                    _torch.cuda.empty_cache()
                elif _MPS_AVAILABLE:
                    _torch.mps.empty_cache()

# ANN threshold: use faiss for corpora larger than this to avoid O(N×D) brute-force
# per query. Below this size the numpy dot-product is faster (no index build overhead).
_ANN_THRESHOLD = 10_000  # docs; brute-force is fine below this


class _FaissIndex(Protocol):
    def add(self, vectors: np.ndarray) -> None: ...

    def search(self, vectors: np.ndarray, top_k: int) -> tuple[np.ndarray, np.ndarray]: ...


try:
    import faiss as _faiss_mod  # type: ignore[import-not-found]
    _FAISS_AVAILABLE = True
except ImportError:
    _faiss_mod = None
    _FAISS_AVAILABLE = False

# Query embedding cache — shared across all strategy instances that use the same model.
# Prewarm in cell 2 (same model, different memory_type) finds its queries already cached
# from cell 1, saving ~3s per non-first cell × ~10 cells per Phase 2 run = ~30s.
# Key: "model_name:device:query_md5"  Value: normalised query embedding
_QUERY_EMB_CACHE: dict[str, np.ndarray] = {}

# Index cache — stores the encoded matrix so identical corpus+model combos skip .encode()
# Key: "model_name:device:corpus_hash"  Value: (matrix, ids, norms, faiss_index_or_None)
_INDEX_CACHE: dict[str, tuple[np.ndarray, list[str], np.ndarray, _FaissIndex | None]] = {}
_INDEX_CACHE_ORDER: deque[str] = deque()  # popleft() is O(1) vs list.pop(0) O(N)
# Capacity is a memory budget, not an entry count: one cached matrix on the
# 5,879-memory LoCoMo corpus is 8.6 MB at 384-dim but 57.4 MB at 2560-dim, so a
# flat ceiling of 16 spanned 138 MB to 919 MB. The budget is pinned to that
# previous worst case (16 × 57.4 MB), so large-model runs keep the footprint they
# already had while small-model runs stop evicting entries they could have kept.
_INDEX_CACHE_MAX_BYTES = 1024 * 1024 * 1024  # 1 GiB
# Hard entry cap, so a pathologically tiny corpus cannot grow the dict unbounded.
_INDEX_CACHE_MAX = 128


# Effectiveness counters. Entry count alone cannot distinguish "cache is full
# and working" from "cache is thrashing", which matters because a miss costs a
# full corpus re-encode. Reported per phase by study_runner.
_INDEX_CACHE_STATS: dict[str, int] = {"hits": 0, "misses": 0, "evictions": 0}


def index_cache_stats() -> dict[str, int]:
    """Return a copy of the index-cache hit/miss/eviction counters."""
    return dict(_INDEX_CACHE_STATS)


def reset_index_cache_stats() -> None:
    """Zero the index-cache counters (per-run or per-test isolation)."""
    for key in _INDEX_CACHE_STATS:
        _INDEX_CACHE_STATS[key] = 0


def record_index_cache_hit() -> None:
    """Count a corpus whose encoded matrix was reused."""
    _INDEX_CACHE_STATS["hits"] += 1


def record_index_cache_miss() -> None:
    """Count a corpus that had to be encoded from scratch."""
    _INDEX_CACHE_STATS["misses"] += 1


def index_cache_capacity_for(bytes_per_entry: int) -> int:
    """Return how many matrices of this size fit the cache budget.

    Args:
        bytes_per_entry: Size of one encoded corpus matrix.

    Returns:
        Admissible entry count, at least 1 and at most the hard entry cap.
    """
    if bytes_per_entry <= 0:
        return _INDEX_CACHE_MAX
    return max(1, min(_INDEX_CACHE_MAX, _INDEX_CACHE_MAX_BYTES // bytes_per_entry))


def _index_cache_bytes() -> int:
    """Total bytes held by cached embedding matrices."""
    return sum(int(entry[0].nbytes) for entry in _INDEX_CACHE.values())


def _evict_index_cache_if_needed(incoming_bytes: int = 0) -> None:
    """Evict least-recently-used entries until `incoming_bytes` fits the budget.

    Args:
        incoming_bytes: Size of the matrix about to be inserted. Zero keeps the
            previous entry-count-only behaviour for callers that cannot size it.
    """
    import logging as _logging
    _log = _logging.getLogger(__name__)
    while _INDEX_CACHE_ORDER and (
        len(_INDEX_CACHE) >= _INDEX_CACHE_MAX
        or _index_cache_bytes() + incoming_bytes > _INDEX_CACHE_MAX_BYTES
    ):
        evicted_key = _INDEX_CACHE_ORDER.popleft()
        _INDEX_CACHE.pop(evicted_key, None)
        _INDEX_CACHE_STATS["evictions"] += 1
        _log.debug(
            "[INDEX_CACHE] Evicted %r (%d entries, %.0f MB remain)",
            evicted_key, len(_INDEX_CACHE), _index_cache_bytes() / 1048576,
        )


from benchmark.memory.interfaces.retrieval_strategy import RetrievalStrategy
from benchmark.models.memory_event import MemoryEvent


class EmbeddingsStrategy(RetrievalStrategy):
    """Embedding-based (semantic similarity) retrieval strategy."""

    _MODEL_SIZE_MB = {
        "all-MiniLM-L6-v2": 90,
        "sentence-transformers/all-MiniLM-L6-v2": 90,
        "BAAI/bge-base-en-v1.5": 210,
        "BAAI/bge-large-en-v1.5": 1300,
        "BAAI/bge-m3": 1100,                   # multilingual, 1024-dim
        "Qwen/Qwen3-Embedding-0.6B": 1200,     # 0.6B, 1024-dim
        "Qwen/Qwen3-Embedding-4B": 7600,       # 4B, 2560-dim — fits alone on 16GB A4000
        "nvidia/NV-Embed-v2": 16000,
    }

    # Embedding models ranked by quality (MTEB retrieval scores, approximate):
    #   all-MiniLM-L6-v2:           ~56 (22M params,   384-dim, fast baseline)
    #   BAAI/bge-base-en-v1.5:      ~64 (110M params,  768-dim, balanced English)
    #   BAAI/bge-large-en-v1.5:     ~66 (335M params, 1024-dim, high quality English)
    #   BAAI/bge-m3:                ~71 (567M params, 1024-dim, multilingual)
    #   Qwen/Qwen3-Embedding-0.6B:  ~68 (596M params, 1024-dim, strong on reasoning)
    #   Qwen/Qwen3-Embedding-4B:    ~74 (4B params,  2560-dim, best quality, needs 8GB VRAM alone)
    #   nvidia/NV-Embed-v2:         ~72 (7B params,  4096-dim, SOTA but 16GB alone)

    DEFAULT_MODEL = "all-MiniLM-L6-v2"

    def __init__(
        self,
        model_name: str | None = None,
        cache_dir: str | None = None,
        comparison_models: str | None = None,
    ) -> None:
        """Initialize embeddings strategy.

        Args:
            model_name: HuggingFace model for embeddings. If None, uses the default
                all-MiniLM-L6-v2.
        """
        if SentenceTransformer is None:
            raise ImportError(
                "sentence-transformers not installed. Install: pip install \"sentence-transformers>=5.6.0\""
            )

        resolved_model = model_name or self.DEFAULT_MODEL
        self._cache_dir = cache_dir
        self._comparison_models = comparison_models

        # Models that require trust_remote_code=True (custom modeling classes).
        _TRUST_REMOTE_CODE_MODELS = frozenset({
            "Qwen/Qwen3-Embedding-0.6B",
            "Qwen/Qwen3-Embedding-1.7B",
            "Qwen/Qwen3-Embedding-4B",
        })

        # MLX backend: opt-in only via BENCHMARK_EMBEDDING_BACKEND=mlx.
        # Do NOT auto-select MLX — it uses 4-bit quantized models which change
        # embedding quality and make results non-reproducible across platforms.
        # The VRAM fix in hw_probe.py already gives 8× larger batch sizes on MPS.
        _use_mlx = (
            _MPS_AVAILABLE
            and _MLX_AVAILABLE
            and os.environ.get("BENCHMARK_EMBEDDING_BACKEND", "").lower() == "mlx"
        )
        _backend_tag = "mlx" if _use_mlx else _EMBEDDING_DEVICE

        try:
            _cache_key = f"{resolved_model}:{_backend_tag}"
            if _cache_key not in _MODEL_CACHE:
                _evict_model_cache_if_needed()
                if _use_mlx:
                    _MODEL_CACHE[_cache_key] = _MLXEmbedder(resolved_model, cache_dir=cache_dir)
                else:
                    if SentenceTransformer is None:
                        raise ImportError(
                            "sentence-transformers not installed. "
                            "Install: pip install \"sentence-transformers>=5.6.0\""
                        )
                    init_kwargs: _SentenceTransformerKwargs = {"device": _EMBEDDING_DEVICE}
                    if cache_dir:
                        init_kwargs["cache_folder"] = cache_dir
                    if resolved_model in _TRUST_REMOTE_CODE_MODELS:
                        init_kwargs["trust_remote_code"] = True
                    _MODEL_CACHE[_cache_key] = SentenceTransformer(resolved_model, **init_kwargs)
                _MODEL_CACHE_ORDER.append(_cache_key)
            else:
                # Promote to most-recently-used
                if _cache_key in _MODEL_CACHE_ORDER:
                    _MODEL_CACHE_ORDER.remove(_cache_key)
                _MODEL_CACHE_ORDER.append(_cache_key)
            self._model = _MODEL_CACHE[_cache_key]
        except Exception as e:
            if _use_mlx:
                # MLX failed — fall back to sentence-transformers automatically
                _backend_tag = _EMBEDDING_DEVICE
                _cache_key = f"{resolved_model}:{_backend_tag}"
                if _cache_key not in _MODEL_CACHE:
                    _evict_model_cache_if_needed()
                    if SentenceTransformer is None:
                        raise ImportError(
                            "sentence-transformers not installed. "
                            "Install: pip install \"sentence-transformers>=5.6.0\""
                        ) from e
                    init_kwargs = _SentenceTransformerKwargs(device=_EMBEDDING_DEVICE)
                    if cache_dir:
                        init_kwargs["cache_folder"] = cache_dir
                    if resolved_model in _TRUST_REMOTE_CODE_MODELS:
                        init_kwargs["trust_remote_code"] = True
                    _MODEL_CACHE[_cache_key] = SentenceTransformer(resolved_model, **init_kwargs)
                    _MODEL_CACHE_ORDER.append(_cache_key)
                else:
                    if _cache_key in _MODEL_CACHE_ORDER:
                        _MODEL_CACHE_ORDER.remove(_cache_key)
                    _MODEL_CACHE_ORDER.append(_cache_key)
                self._model = _MODEL_CACHE[_cache_key]
            else:
                raise RuntimeError(
                    f"Failed to load embedding model {resolved_model}. "
                    f"Install: pip install \"sentence-transformers>=5.6.0\"\n{e}"
                ) from e

        self._backend = _backend_tag

        self._model_name = resolved_model

        # Refine batch size using the actual embedding dimension of the loaded
        # model. Falls back to the class-level default if the dimension can't
        # be read (e.g., third-party model without a standard config attribute).
        try:
            # get_embedding_dimension() is the current name; fall back to the
            # deprecated get_sentence_embedding_dimension() for older versions.
            if hasattr(self._model, "get_embedding_dimension"):
                _actual_dim = self._model.get_embedding_dimension() or 384
            else:
                _actual_dim = self._model.get_sentence_embedding_dimension() or 384
        except Exception:
            _actual_dim = 384
        _model_seq_len = getattr(self._model, "max_seq_length", None)
        if not isinstance(_model_seq_len, int) or _model_seq_len <= 0:
            _model_seq_len = 256
        self._batch_size: int = _hw_embed_batch_size(_actual_dim, _model_seq_len)

        self._memories: dict[str, MemoryEvent] = {}
        self._embeddings: dict[str, np.ndarray] = {}
        # Pre-computed matrix for vectorized cosine similarity
        self._embedding_matrix: np.ndarray | None = None
        self._embedding_ids: list[str] = []
        self._norms: np.ndarray | None = None
        self._faiss_index: _FaissIndex | None = None

        # OPTIMIZATION: Query embedding cache (20-30% speedup if queries repeat)
        self._query_embedding_cache: dict[str, np.ndarray] = {}
        # OPTIMIZATION: User filter mask cache — mask is identical for all queries
        # with the same user_id within one cell; built once, reused 1977×
        self._user_mask_cache: dict[str, np.ndarray] = {}
        # Enable/disable cache via environment (default: enabled)
        self._cache_enabled = os.environ.get("BENCHMARK_EMBEDDING_QUERY_CACHE", "true").lower() == "true"

    def index(self, memories: list[MemoryEvent]) -> None:
        """Index memories by computing embeddings.

        Uses incremental encoding: only newly added memories are encoded;
        existing embeddings are reused from the previous index state.
        This reduces total encode work from O(N²) across days to O(N)
        (each memory is encoded exactly once per cell run).

        Args:
            memories: List of memories to index.

        Raises:
            RuntimeError: If embedding computation fails.
        """
        incoming = {mem.id: mem for mem in memories}

        # Invalidate user-mask cache whenever corpus changes
        new_ids = set(incoming) - set(self._memories)
        removed_ids = set(self._memories) - set(incoming)
        if new_ids or removed_ids:
            self._user_mask_cache = {}

        # Incremental path: keep embeddings for unchanged memories, encode only new ones
        if self._embedding_matrix is not None and new_ids and not removed_ids:
            new_mems = [incoming[mid] for mid in sorted(new_ids)]
            new_contents = [m.content for m in new_mems]
            try:
                new_vecs = self._model.encode(
                    new_contents,
                    convert_to_tensor=False,
                    normalize_embeddings=True,
                    show_progress_bar=False,
                    batch_size=self._batch_size,
                )
            except Exception as e:
                raise RuntimeError(f"Failed to encode {len(new_mems)} new memories: {e}")

            # Append new rows to the existing matrix
            new_matrix = np.array(new_vecs, dtype=np.float32)
            self._embedding_matrix = np.vstack([self._embedding_matrix, new_matrix])
            for i, mem in enumerate(new_mems):
                self._embeddings[mem.id] = new_vecs[i]
                self._embedding_ids.append(mem.id)
            self._norms = np.ones((len(self._embedding_ids), 1), dtype=np.float32)
            self._memories = incoming
            # Incremental append grows the matrix — invalidate the faiss index since
            # it was built for the old (smaller) corpus and would return wrong indices.
            self._faiss_index = None

            # Update the index cache with the grown matrix so that future instances
            # starting from the same full corpus can skip encoding entirely.
            _all_ids = list(incoming.keys())
            _full_hash = hashlib.md5("|".join(sorted(_all_ids)).encode()).hexdigest()[:16]
            _full_key = f"{self._model_name}:{self._backend}:{_full_hash}"
            if _full_key not in _INDEX_CACHE:
                _evict_index_cache_if_needed(int(self._embedding_matrix.nbytes))
                _INDEX_CACHE[_full_key] = (self._embedding_matrix, list(self._embedding_ids), self._norms, None)
                _INDEX_CACHE_ORDER.append(_full_key)
            return

        # Full rebuild path: first call, or memories were removed (pruning)
        self._memories = incoming
        self._embeddings = {}

        if not memories:
            self._embedding_matrix = None
            self._embedding_ids = []
            self._norms = None
            self._faiss_index = None
            return

        ids = [mem.id for mem in memories]

        # Index cache: same model + same corpus → skip re-encoding entirely
        _corpus_hash = hashlib.md5("|".join(sorted(ids)).encode()).hexdigest()[:16]
        _index_key = f"{self._model_name}:{self._backend}:{_corpus_hash}"
        if _index_key in _INDEX_CACHE:
            record_index_cache_hit()
            import logging as _log
            _log.getLogger(__name__).debug(
                "[INDEX_CACHE] Hit — skipping encode of %d memories (key=%r)", len(ids), _index_key
            )
            cached_matrix, cached_ids, cached_norms, cached_faiss = _INDEX_CACHE[_index_key]
            self._embedding_matrix = cached_matrix
            self._embedding_ids = list(cached_ids)  # copy — incremental appends must not mutate the cache
            self._norms = cached_norms
            self._faiss_index = cached_faiss
            for i, mid in enumerate(cached_ids):
                self._embeddings[mid] = cached_matrix[i]
            if _index_key in _INDEX_CACHE_ORDER:
                _INDEX_CACHE_ORDER.remove(_index_key)
            _INDEX_CACHE_ORDER.append(_index_key)
            return

        record_index_cache_miss()
        contents = [mem.content for mem in memories]
        batch_size = self._batch_size
        all_embeddings = None
        last_err: Exception | None = None
        while batch_size >= 1:
            try:
                all_embeddings = self._model.encode(
                    contents,
                    convert_to_tensor=False,
                    normalize_embeddings=True,
                    show_progress_bar=False,
                    batch_size=batch_size,
                )
                # Update instance batch size so future calls start from this known-good value
                self._batch_size = batch_size
                break
            except RuntimeError as e:
                if "out of memory" in str(e).lower() and batch_size > 1:
                    # Free VRAM and retry with half the batch size
                    try:
                        import torch as _t
                        _t.cuda.empty_cache()
                    except Exception:
                        pass
                    batch_size = max(1, batch_size // 2)
                    last_err = e
                    continue
                raise RuntimeError(f"Failed to batch-encode {len(memories)} memories: {e}") from e
        if all_embeddings is None:
            raise RuntimeError(
                f"Failed to batch-encode {len(memories)} memories after OOM retries: {last_err}"
            )

        for i, mem_id in enumerate(ids):
            self._embeddings[mem_id] = all_embeddings[i]

        # RAM guard: check available memory before allocating the matrix.
        # For large corpora (e.g. MS MARCO 500K passages × 768 dims = 1.5 GB) this
        # allocation can OOM silently on laptops without a clear error message.
        _n_docs = len(ids)
        _dims = len(all_embeddings[0]) if _n_docs > 0 and hasattr(all_embeddings[0], '__len__') else 0
        _needed_mb = (_n_docs * _dims * 4) / (1024 ** 2)
        if _needed_mb > 512:
            try:
                import psutil as _psutil
                _avail_mb = _psutil.virtual_memory().available / (1024 ** 2)
                if _needed_mb > _avail_mb * 0.8:
                    raise MemoryError(
                        f"Embedding matrix for {_n_docs} docs × {_dims} dims requires "
                        f"~{_needed_mb:.0f} MB but only {_avail_mb:.0f} MB RAM is available. "
                        f"Reduce corpus size or use --mode quick to skip embedding phases."
                    )
            except ImportError:
                pass  # psutil not installed — skip the check
        try:
            self._embedding_matrix = np.array(all_embeddings, dtype=np.float32)
        except MemoryError as _e:
            raise MemoryError(
                f"Out of memory building embedding matrix for {_n_docs} docs "
                f"(~{_needed_mb:.0f} MB needed). "
                f"Use --skip-models to exclude large embedding models or reduce the dataset."
            ) from _e
        self._embedding_ids = ids          # live reference — may grow via incremental appends
        self._norms = np.ones((len(ids), 1), dtype=np.float32)

        # Build faiss ANN index for large corpora.
        # - IndexFlatIP: exact inner-product search on L2-normalised vectors = cosine sim.
        #   Mathematically identical to brute-force numpy @ but uses SIMD-optimised BLAS
        #   internally and scales to millions of vectors without OOM (index lives on CPU).
        # - Threshold: brute-force numpy is faster below ~10K docs (index build overhead
        #   dominates). Above that, faiss query time is O(N × D / SIMD_width) instead of
        #   pure Python array operations, and supports GPU offload in future.
        # - UserID filtering: faiss doesn't support masking natively, so we fall back to
        #   numpy for user-filtered queries — the mask is applied post-search on the
        #   over-fetched result set (fetch top_k × fan_out, then filter).
        self._faiss_index = None
        if _FAISS_AVAILABLE and _faiss_mod is not None and len(ids) >= _ANN_THRESHOLD:
            try:
                _dims = self._embedding_matrix.shape[1]
                _fidx = cast(
                    "_FaissIndex",
                    _faiss_mod.IndexFlatIP(_dims),  # exact cosine (vectors are normalized)
                )
                _mat_c = np.ascontiguousarray(self._embedding_matrix, dtype=np.float32)
                _fidx.add(_mat_c)
                self._faiss_index = _fidx
                import logging as _lg
                _lg.getLogger(__name__).debug(
                    "[FAISS] Built IndexFlatIP for %d docs × %d dims", len(ids), _dims
                )
            except Exception as _fe:
                import logging as _lg
                _lg.getLogger(__name__).warning("faiss index build failed (%s) — using numpy", _fe)
                self._faiss_index = None

        _evict_index_cache_if_needed(int(self._embedding_matrix.nbytes))
        # Store a COPY of ids in the cache — incremental appends on self._embedding_ids
        # must never mutate the cached list (which would corrupt every future cache hit).
        _INDEX_CACHE[_index_key] = (self._embedding_matrix, list(ids), self._norms, self._faiss_index)
        _INDEX_CACHE_ORDER.append(_index_key)

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        user_id: str | None = None,
    ) -> list[tuple[str, float]]:
        """Retrieve using semantic similarity.

        Args:
            query: The query text.
            top_k: Number of results to return.
            user_id: Optional user filter.

        Returns:
            List of (memory_id, score) tuples.

        Raises:
            RuntimeError: If query encoding fails.
        """
        if not self._memories or self._embedding_matrix is None:
            return []

        # OPTIMIZATION: Check query embedding cache first (20-30% speedup if repeated)
        # Use hashlib.md5 — Python's hash() is non-collision-safe and unstable across runs
        query_hash = hashlib.md5(query.encode()).hexdigest()
        if self._cache_enabled and query_hash in self._query_embedding_cache:
            query_embedding = self._query_embedding_cache[query_hash]
        else:
            # Encode query — normalize so cosine = dot product (matches index)
            try:
                query_embedding = self._model.encode(
                    query, convert_to_tensor=False, normalize_embeddings=True
                )
            except Exception as e:
                raise RuntimeError(f"Failed to encode query '{query}': {e}") from e

            # Cache this query embedding for reuse
            if self._cache_enabled:
                self._query_embedding_cache[query_hash] = query_embedding

        # Cosine similarity = dot product (both sides are unit vectors after normalize_embeddings=True)
        query_vec = np.ascontiguousarray(query_embedding, dtype=np.float32)

        # ── ANN path (faiss) ──────────────────────────────────────────────────
        # Use faiss IndexFlatIP when:
        #   - faiss is installed and we have an index (corpus >= _ANN_THRESHOLD)
        #   - No user_id filter needed (faiss has no native mask support; we over-fetch
        #     then post-filter, but that's only worthwhile without tight user partitions)
        # Mathematically identical to brute-force for IndexFlatIP (exact search).
        # Falls back to numpy for small corpora or user-filtered queries.
        # ─────────────────────────────────────────────────────────────────────
        if self._faiss_index is not None and not user_id:
            _q = query_vec.reshape(1, -1)
            _scores, _idx = self._faiss_index.search(_q, min(top_k, len(self._embedding_ids)))
            return [
                (self._embedding_ids[int(i)], float(s))
                for s, i in zip(_scores[0], _idx[0])
                if i >= 0 and float(s) > 0
            ][:top_k]

        # ── Brute-force numpy path ────────────────────────────────────────────
        similarities = (self._embedding_matrix @ query_vec)
        # Clamp negatives to 0 (cosine similarity of normalised vectors in [−1, 1];
        # negative means the query is directionally opposite — treat as irrelevant)
        np.maximum(similarities, 0.0, out=similarities)

        # Apply user filter via boolean mask — cached per user_id, built once per index()
        if user_id:
            if user_id not in self._user_mask_cache:
                self._user_mask_cache[user_id] = np.array(
                    [self._memories[mid].user_id == user_id for mid in self._embedding_ids],
                    dtype=bool,
                )
            similarities[~self._user_mask_cache[user_id]] = -1.0

        # argpartition: O(N) top-k selection instead of O(N log N) full sort
        if top_k < len(similarities):
            top_indices = np.argpartition(similarities, -top_k)[-top_k:]
            top_indices = top_indices[np.argsort(similarities[top_indices])[::-1]]
        else:
            top_indices = np.argsort(similarities)[::-1]

        results = []
        for idx in top_indices:
            score = float(similarities[idx])
            if score <= 0:
                break
            results.append((self._embedding_ids[idx], score))

        return results[:top_k]

    def name(self) -> str:
        """Return strategy name."""
        return "embeddings"

    @classmethod
    def known_model_size_mb(cls, model_name: str) -> int | None:
        return cls._MODEL_SIZE_MB.get(model_name)

    def clear(self) -> None:
        """Clear all indexed data and caches."""
        self._memories.clear()
        self._embeddings.clear()
        self._embedding_matrix = None
        self._embedding_ids = []
        self._norms = None
        self._faiss_index = None
        self._query_embedding_cache.clear()
        self._user_mask_cache.clear()

    def encode_batch(self, texts: list[str]) -> np.ndarray | list[np.ndarray]:
        """Batch encode multiple texts at once.

        OPTIMIZATION (Phase 2): Process multiple queries in one pass
        instead of encoding them individually. Expected: 40% speedup.

        Args:
            texts: List of text strings to encode.

        Returns:
            List of embeddings (one per text).

        Raises:
            RuntimeError: If batch encoding fails.
        """
        if not texts:
            return []

        try:
            embeddings = self._model.encode(
                texts,
                convert_to_tensor=False,
                normalize_embeddings=True,
                batch_size=self._batch_size,
                show_progress_bar=False,
            )
            return embeddings
        except Exception as e:
            raise RuntimeError(f"Batch encoding failed for {len(texts)} texts: {e}") from e

    def retrieve_batch(
        self,
        queries: list[str],
        top_k: int = 5,
        user_id: str | None = None,
    ) -> list[list[tuple[str, float]]]:
        """Batch retrieve for multiple queries using pre-computed embeddings.

        OPTIMIZATION (Phase 2): Encode all queries at once, then compute
        similarities for all queries. Expected: 40% speedup.

        Args:
            queries: List of query strings.
            top_k: Number of top results per query.
            user_id: Filter results to specific user (optional).

        Returns:
            List of results per query: each is list of (memory_id, score) tuples.
        """
        if not self._memories or self._embedding_matrix is None:
            return [[] for _ in queries]

        # Batch encode all queries at once
        query_embeddings = self.encode_batch(queries)

        results = []

        # ── faiss batch path ─────────────────────────────────────────────────
        # When a faiss index is available and no user_id filter is needed,
        # batch-search all queries in a single C++ call — much faster than
        # looping over numpy @ for each query individually.
        if self._faiss_index is not None and not user_id:
            query_matrix = np.ascontiguousarray(
                [np.array(qe, dtype=np.float32) for qe in query_embeddings], dtype=np.float32
            )
            scores_batch, idx_batch = self._faiss_index.search(
                query_matrix, min(top_k, len(self._embedding_ids))
            )
            for scores_row, idx_row in zip(scores_batch, idx_batch):
                results.append([
                    (self._embedding_ids[int(i)], float(s))
                    for s, i in zip(scores_row, idx_row)
                    if i >= 0 and float(s) > 0
                ][:top_k])
            return results

        # ── numpy brute-force batch path ─────────────────────────────────────
        for query_embedding in query_embeddings:
            query_vec = np.array(query_embedding, dtype=np.float32).reshape(-1)
            # _embedding_matrix rows are already L2-normalised (normalize_embeddings=True)
            # and _norms is all-ones; dividing by ~1.0 adds no information.
            # Match the single-query retrieve() path which skips this division entirely.
            similarities = (self._embedding_matrix @ query_vec).flatten()
            np.maximum(similarities, 0.0, out=similarities)

            # Apply user filter via the shared cache — built once, reused for each query
            if user_id:
                if user_id not in self._user_mask_cache:
                    self._user_mask_cache[user_id] = np.array(
                        [self._memories[mid].user_id == user_id for mid in self._embedding_ids],
                        dtype=bool,
                    )
                similarities[~self._user_mask_cache[user_id]] = -1.0

            if top_k < len(similarities):
                top_indices = np.argpartition(similarities, -top_k)[-top_k:]
                top_indices = top_indices[np.argsort(similarities[top_indices])[::-1]]
            else:
                top_indices = np.argsort(similarities)[::-1]

            top_results = [
                (self._embedding_ids[idx], float(similarities[idx]))
                for idx in top_indices
                if similarities[idx] >= 0.0
            ]
            results.append(top_results[:top_k])

        return results

    @classmethod
    def is_available(cls) -> bool:
        """Check if sentence-transformers is installed."""
        return SentenceTransformer is not None
