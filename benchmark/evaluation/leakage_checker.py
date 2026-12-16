"""Leakage checker for benchmark evaluation.

Detects if evaluation queries appear verbatim (or near-verbatim) in the
indexed memory corpus — which would mean the benchmark is testing
memorization, not retrieval generalization.
"""

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass


@dataclass
class LeakageReport:
    leakage_rate: float
    leaked_count: int
    total_queries: int
    total_memories: int
    leaked_queries: list[dict[str, str | int]]
    is_clean: bool

    def summary(self) -> str:
        status = "CLEAN" if self.is_clean else "WARNING: LEAKAGE DETECTED"
        return (
            f"Leakage check: {status} | "
            f"{self.leaked_count}/{self.total_queries} queries leaked "
            f"({self.leakage_rate*100:.1f}%) | "
            f"{self.total_memories} memories checked"
        )


def _normalize(text: str) -> str:
    return re.sub(r'[^a-z0-9 ]', ' ', text.lower())


def _corpus_fingerprint(
    memory_contents: dict[str, str],
    memory_user_ids: Mapping[str, str | None] | None = None,
) -> str:
    corpus = json.dumps(
        sorted(
            (
                memory_id,
                content,
                memory_user_ids.get(memory_id) if memory_user_ids is not None else None,
            )
            for memory_id, content in memory_contents.items()
        ),
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(corpus.encode("utf-8")).hexdigest()


class LeakageChecker:
    """Detects query-in-corpus leakage before running evaluation.

    A query is 'leaked' if any min_overlap_chars-length substring of its
    normalized text appears in any memory content.

    Algorithm: O(total_memory_chars + n_queries × max_query_len)
    - Build a set of all min_n-grams from memory contents (one pass).
    - For each query, slide a window of width min_n over it and probe the set.
    This replaces the O(queries × memories × query_len²) nested loop.

    For repeated calls over the same corpus, call build_index() once and
    check() will reuse the cached index automatically.
    """

    def __init__(self, min_overlap_chars: int = 20):
        self.min_overlap_chars = min_overlap_chars
        self.leaked_queries: list[dict[str, str | int]] = []
        self.total_queries: int = 0
        self.total_memories: int = 0
        self._ngram_index: dict[str | None, dict[str, str]] | None = None
        self._indexed_corpus_fingerprint: str | None = None

    def build_index(
        self,
        memory_contents: dict[str, str],
        memory_user_ids: Mapping[str, str | None] | None = None,
    ) -> None:
        """Pre-build the n-gram index over memory contents.

        Call once per corpus to avoid rebuilding on every check() call.
        check() will use the cached index if the corpus hasn't changed.

        Args:
            memory_contents: Dict mapping memory_id -> content string.
        """
        min_n = self.min_overlap_chars
        scoped_indexes: dict[str | None, dict[str, str]] = {}
        for memory_id, content in memory_contents.items():
            user_id = (
                memory_user_ids.get(memory_id)
                if memory_user_ids is not None
                else None
            )
            ngram_to_memory = scoped_indexes.setdefault(user_id, {})
            nc = _normalize(content)
            for i in range(len(nc) - min_n + 1):
                ng = nc[i:i + min_n]
                if ng not in ngram_to_memory:
                    ngram_to_memory[ng] = memory_id
        self._ngram_index = scoped_indexes
        self._indexed_corpus_fingerprint = _corpus_fingerprint(
            memory_contents, memory_user_ids
        )
        self.total_memories = len(memory_contents)

    def check(
        self,
        queries: list[str],
        memory_contents: dict[str, str],
        *,
        query_user_ids: Sequence[str | None] | None = None,
        memory_user_ids: Mapping[str, str | None] | None = None,
    ) -> "LeakageReport":
        """Check for leakage between queries and memory contents.

        Reuses a pre-built index if build_index() was called with the same
        corpus. Rebuilds automatically when the corpus changes.

        Args:
            queries: List of query strings to check.
            memory_contents: Dict mapping memory_id -> content string.
            query_user_ids: Optional query owners, parallel to ``queries``.
                Unowned queries are checked against the complete corpus.
            memory_user_ids: Optional memory owners. Unowned memories are
                considered global and are checked for every query.

        Returns:
            LeakageReport with leakage_rate, leaked_queries, is_clean.
        """
        min_n = self.min_overlap_chars
        if query_user_ids is not None and len(query_user_ids) != len(queries):
            raise ValueError(
                "query_user_ids must have one entry for each query"
            )
        self.total_queries = len(queries)
        self.total_memories = len(memory_contents)
        self.leaked_queries = []

        # Rebuild index only when corpus has changed; reuse cached index otherwise.
        current_fingerprint = _corpus_fingerprint(memory_contents, memory_user_ids)
        if self._ngram_index is None or current_fingerprint != self._indexed_corpus_fingerprint:
            import logging as _logging
            _logging.getLogger(__name__).debug(
                "[LEAKAGE] %s ngram index for %d memories",
                "Building" if self._ngram_index is None else "Rebuilding (corpus changed)",
                len(memory_contents),
            )
            self.build_index(memory_contents, memory_user_ids)
        else:
            import logging as _logging
            _logging.getLogger(__name__).debug(
                "[LEAKAGE] Reusing cached ngram index (%d memories)", len(memory_contents)
            )
        if self._ngram_index is None:
            raise RuntimeError("Failed to build the leakage-check n-gram index")
        scoped_indexes = self._ngram_index

        # For each query, probe the ngram set with a sliding window.
        for query_index, query in enumerate(queries):
            query_user_id = (
                query_user_ids[query_index]
                if query_user_ids is not None
                else None
            )
            if query_user_id is None:
                indexes = list(scoped_indexes.values())
            else:
                indexes = [
                    index
                    for owner in (query_user_id, None)
                    if (index := scoped_indexes.get(owner)) is not None
                ]
            norm_q = _normalize(query)
            if len(norm_q) < min_n:
                continue
            for i in range(len(norm_q) - min_n + 1):
                fragment = norm_q[i:i + min_n]
                memory_id = next(
                    (
                        matched_id
                        for index in indexes
                        if (matched_id := index.get(fragment)) is not None
                    ),
                    None,
                )
                if memory_id is not None:
                    self.leaked_queries.append({
                        "query": query,
                        "memory_id": memory_id,
                        "overlap": fragment,
                        "overlap_chars": min_n,
                    })
                    break  # one match per query is enough

        leakage_rate = len(self.leaked_queries) / max(1, self.total_queries)
        return LeakageReport(
            leakage_rate=leakage_rate,
            leaked_count=len(self.leaked_queries),
            total_queries=self.total_queries,
            total_memories=self.total_memories,
            leaked_queries=self.leaked_queries,
            is_clean=leakage_rate < 0.01,
        )
