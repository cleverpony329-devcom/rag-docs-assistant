"""Keyword (BM25), vector, and hybrid search over chunks."""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Literal, Protocol

import numpy as np

from .chunks import Chunk

Mode = Literal["keyword", "vector", "hybrid"]
MODEL = "BAAI/bge-small-en-v1.5"


class Embedder(Protocol):
    def documents(self, texts: Sequence[str]) -> np.ndarray: ...
    def query(self, text: str) -> np.ndarray: ...


class LocalEmbedder:
    """Runs a small embedding model on the CPU. The first use downloads it."""

    def __init__(self, model: str = MODEL) -> None:
        from fastembed import TextEmbedding

        self._model = TextEmbedding(model)

    def documents(self, texts: Sequence[str]) -> np.ndarray:
        # Batches are padded to their longest text, so grouping by length saves work.
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        embedded = np.stack(list(self._model.embed([texts[i] for i in order], batch_size=32)))
        vectors = np.empty_like(embedded)
        vectors[order] = embedded
        return vectors

    def query(self, text: str) -> np.ndarray:
        return next(iter(self._model.query_embed(text)))


def tokenize(text: str) -> list[str]:
    """Lowercase words. Identifiers also yield their parts: response_model, HTTPException."""
    words = []
    for word in re.findall(r"\w+", text):
        words.append(word.lower())
        parts = re.findall(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|\d+", word)
        if len(parts) > 1:
            words += [part.lower() for part in parts]
    return words


class BM25:
    def __init__(self, texts: Sequence[str], k1: float = 1.5, b: float = 0.75) -> None:
        counts = [Counter(tokenize(text)) for text in texts]
        lengths = np.array([count.total() for count in counts], dtype=float)
        norm = k1 * (1 - b + b * lengths / max(lengths.mean(), 1))
        postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for i, count in enumerate(counts):
            for word, frequency in count.items():
                postings[word].append((i, frequency))
        self._size = len(texts)
        self._weights = {}
        for word, entries in postings.items():
            ids = np.array([i for i, _ in entries])
            tf = np.array([frequency for _, frequency in entries], dtype=float)
            idf = np.log(1 + (self._size - len(ids) + 0.5) / (len(ids) + 0.5))
            self._weights[word] = ids, idf * tf * (k1 + 1) / (tf + norm[ids])

    def scores(self, query: str) -> np.ndarray:
        total = np.zeros(self._size)
        for word in set(tokenize(query)):
            if word in self._weights:
                ids, weights = self._weights[word]
                total[ids] += weights
        return total


def fuse(rankings: Sequence[Sequence[int]], constant: int = 60) -> list[int]:
    """Reciprocal rank fusion: combine rankings without comparing their raw scores."""
    scores: dict[int, float] = defaultdict(float)
    for ranking in rankings:
        for rank, i in enumerate(ranking, 1):
            scores[i] += 1 / (constant + rank)
    return sorted(scores, key=lambda i: (-scores[i], i))


class Index:
    def __init__(self, chunks: Sequence[Chunk], vectors: np.ndarray, embedder: Embedder) -> None:
        if not chunks:
            raise ValueError("no text to index")
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors have different lengths")
        self.chunks = list(chunks)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        self.vectors = (vectors / np.maximum(norms, 1e-12)).astype(np.float32)
        self._embedder = embedder
        self._bm25 = BM25([chunk.search_text for chunk in self.chunks])

    @classmethod
    def build(cls, chunks: Sequence[Chunk], embedder: Embedder) -> Index:
        if not chunks:
            raise ValueError("no text to index")
        return cls(chunks, embedder.documents([chunk.search_text for chunk in chunks]), embedder)

    def save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        np.save(folder / "vectors.npy", self.vectors)
        data = [asdict(chunk) for chunk in self.chunks]
        (folder / "chunks.json").write_text(json.dumps(data), encoding="utf-8")

    @classmethod
    def load(cls, folder: Path, embedder: Embedder) -> Index:
        data = json.loads((folder / "chunks.json").read_text(encoding="utf-8"))
        vectors = np.load(folder / "vectors.npy", allow_pickle=False)
        return cls([Chunk(**row) for row in data], vectors, embedder)

    def search(self, query: str, k: int = 6, mode: Mode = "hybrid", pool: int = 50) -> list[Chunk]:
        rankings = []
        if mode in ("keyword", "hybrid"):
            scores = self._bm25.scores(query)
            order = np.argsort(-scores, kind="stable")[: max(k, pool)]
            rankings.append([int(i) for i in order if scores[i] > 0])
        if mode in ("vector", "hybrid"):
            vector = self._embedder.query(query)
            scores = self.vectors @ (vector / max(float(np.linalg.norm(vector)), 1e-12))
            order = np.argsort(-scores, kind="stable")[: max(k, pool)]
            rankings.append([int(i) for i in order])
        return [self.chunks[i] for i in fuse(rankings)[:k]]
