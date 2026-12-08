from collections.abc import Callable, Iterable, Sequence
from multiprocessing import Pool as Pool, cpu_count as cpu_count
from typing import Any, TypeVar

import math as math
import numpy as np
from numpy.typing import NDArray

_DocumentT = TypeVar("_DocumentT")


class BM25:
    corpus_size: int
    avgdl: float
    doc_freqs: list[dict[str, int]]
    idf: dict[str, float]
    doc_len: list[int]
    tokenizer: Callable[[str], Iterable[str]] | None

    def __init__(
        self,
        corpus: Iterable[Iterable[str] | str],
        tokenizer: Callable[[str], Iterable[str]] | None = None,
    ) -> None: ...
    def get_scores(self, query: Iterable[str]) -> NDArray[np.float64]: ...
    def get_batch_scores(
        self,
        query: Iterable[str],
        doc_ids: list[int] | NDArray[np.integer[Any]],
    ) -> list[float]: ...
    def get_top_n(
        self,
        query: Iterable[str],
        documents: Sequence[_DocumentT],
        n: int = 5,
    ) -> list[_DocumentT]: ...


class BM25Okapi(BM25):
    k1: float
    b: float
    epsilon: float
    average_idf: float

    def __init__(
        self,
        corpus: Iterable[Iterable[str] | str],
        tokenizer: Callable[[str], Iterable[str]] | None = None,
        k1: float = 1.5,
        b: float = 0.75,
        epsilon: float = 0.25,
    ) -> None: ...


class BM25L(BM25):
    k1: float
    b: float
    delta: float

    def __init__(
        self,
        corpus: Iterable[Iterable[str] | str],
        tokenizer: Callable[[str], Iterable[str]] | None = None,
        k1: float = 1.5,
        b: float = 0.75,
        delta: float = 0.5,
    ) -> None: ...


class BM25Plus(BM25):
    k1: float
    b: float
    delta: float

    def __init__(
        self,
        corpus: Iterable[Iterable[str] | str],
        tokenizer: Callable[[str], Iterable[str]] | None = None,
        k1: float = 1.5,
        b: float = 0.75,
        delta: float = 1,
    ) -> None: ...
