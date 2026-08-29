"""Hybrid BM25 + dense vector retriever with Reciprocal Rank Fusion and reranking."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Protocol, Sequence

from .bm25 import BM25OkapiRetriever, RetrievalResult, tokenize
from .chunker import Chunk


class Embedder(Protocol):
    """Protocol for dense embedding backends."""

    def embed(self, texts: Sequence[str]) -> List[List[float]]:
        ...


class Reranker(Protocol):
    """Protocol for cross-encoder rerankers."""

    def rerank(self, query: str, candidates: Sequence[RetrievalResult], top_k: int) -> List[RetrievalResult]:
        ...


class HashedBagOfWordsEmbedder:
    """Deterministic, zero-dependency dense embedder for offline tests and CI.

    Uses signed feature hashing over tokens and character bigrams into a
    normalized vector space so cosine similarity captures lexical & subword overlap.
    """

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim

    def _encode_one(self, text: str) -> List[float]:
        vec = [0.0] * self.dim
        tokens = tokenize(text, remove_stopwords=True)
        features = list(tokens)
        for tok in tokens:
            if len(tok) >= 3:
                for i in range(len(tok) - 2):
                    features.append(f"#{tok[i : i + 3]}")

        for feat in features:
            h = int(hashlib.blake2b(feat.encode("utf-8"), digest_size=8).hexdigest(), 16)
            idx = h % self.dim
            sign = 1.0 if ((h >> 8) & 1) == 0 else -1.0
            vec[idx] += sign

        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0.0:
            vec = [v / norm for v in vec]
        return vec

    def embed(self, texts: Sequence[str]) -> List[List[float]]:
        return [self._encode_one(t) for t in texts]


class SentenceTransformerEmbedder:
    """Optional SentenceTransformers dense embedder (e.g., BAAI/bge-small-en-v1.5)."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5") -> None:
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "sentence-transformers is required for SentenceTransformerEmbedder. "
                "Install it with: pip install sentence-transformers"
            ) from exc
        self._model = SentenceTransformer(model_name)

    def embed(self, texts: Sequence[str]) -> List[List[float]]:
        vectors = self._model.encode(list(texts), normalize_embeddings=True)
        return [v.tolist() for v in vectors]


class CrossEncoderReranker:
    """Optional cross-encoder reranker interface (default: BAAI/bge-reranker-base)."""

    def __init__(self, model_name: str = "BAAI/bge-reranker-base") -> None:
        try:
            from sentence_transformers import CrossEncoder  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "sentence-transformers is required for CrossEncoderReranker. "
                "Install it with: pip install sentence-transformers"
            ) from exc
        self.model_name = model_name
        self._model = CrossEncoder(model_name)

    def rerank(self, query: str, candidates: Sequence[RetrievalResult], top_k: int) -> List[RetrievalResult]:
        if not candidates or top_k <= 0:
            return []
        pairs = [(query, c.chunk.text) for c in candidates]
        scores = self._model.predict(pairs)
        scored = [
            RetrievalResult(chunk=c.chunk, score=round(float(s), 6), retriever="reranked")
            for c, s in zip(candidates, scores)
        ]
        scored.sort(key=lambda r: r.score, reverse=True)
        return scored[:top_k]


def _cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def reciprocal_rank_fusion(
    ranked_lists: Sequence[Sequence[RetrievalResult]],
    rrf_k: int = 60,
    top_k: int = 5,
    weights: Optional[Sequence[float]] = None,
) -> List[RetrievalResult]:
    """Fuse multiple ranked candidate lists using Reciprocal Rank Fusion (RRF).

    Score formula:
        RRF(d) = sum_i weight_i * (1 / (rrf_k + rank_i(d)))
    where rank_i(d) is 1-indexed.
    """
    if rrf_k <= 0:
        raise ValueError("rrf_k must be a positive integer.")
    if not ranked_lists or top_k <= 0:
        return []

    if weights is None:
        weights = [1.0] * len(ranked_lists)
    if len(weights) != len(ranked_lists):
        raise ValueError("weights length must match ranked_lists length.")

    fused_scores: Dict[str, float] = {}
    chunk_map: Dict[str, Chunk] = {}

    for list_idx, results in enumerate(ranked_lists):
        w = weights[list_idx]
        for rank, res in enumerate(results, start=1):
            cid = res.chunk.chunk_id
            chunk_map[cid] = res.chunk
            fused_scores[cid] = fused_scores.get(cid, 0.0) + w * (1.0 / (rrf_k + rank))

    ordered = sorted(fused_scores.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k]
    return [
        RetrievalResult(chunk=chunk_map[cid], score=round(score, 6), retriever="hybrid_rrf")
        for cid, score in ordered
    ]


@dataclass
class HybridRetrieverConfig:
    """Configuration for HybridRetriever."""

    rrf_k: int = 60
    bm25_weight: float = 1.0
    dense_weight: float = 1.0
    candidate_multiplier: int = 3


class HybridRetriever:
    """Combines BM25Okapi lexical search, dense cosine search, RRF, and optional reranking."""

    def __init__(
        self,
        embedder: Optional[Embedder] = None,
        reranker: Optional[Reranker] = None,
        config: Optional[HybridRetrieverConfig] = None,
    ) -> None:
        self.embedder: Embedder = embedder or HashedBagOfWordsEmbedder()
        self.reranker = reranker
        self.config = config or HybridRetrieverConfig()

        self.bm25 = BM25OkapiRetriever()
        self._chunks: List[Chunk] = []
        self._embeddings: List[List[float]] = []

    @property
    def size(self) -> int:
        return len(self._chunks)

    def index(self, chunks: Sequence[Chunk]) -> None:
        """Index chunks into both BM25 and dense vector memory."""
        self._chunks = list(chunks)
        self.bm25.index(self._chunks)
        if self._chunks:
            self._embeddings = self.embedder.embed([c.text for c in self._chunks])
        else:
            self._embeddings = []

    def add_chunks(self, new_chunks: Sequence[Chunk]) -> None:
        """Incrementally append chunks and update indices."""
        if not new_chunks:
            return
        self.index(self._chunks + list(new_chunks))

    def search_dense(self, query: str, top_k: int = 5) -> List[RetrievalResult]:
        """Dense-only cosine similarity search."""
        if not self._chunks or top_k <= 0:
            return []
        q_vec = self.embedder.embed([query])[0]
        scored = [
            (_cosine_similarity(q_vec, doc_vec), idx)
            for idx, doc_vec in enumerate(self._embeddings)
        ]
        scored.sort(key=lambda item: (item[0], -item[1]), reverse=True)
        return [
            RetrievalResult(chunk=self._chunks[idx], score=round(score, 6), retriever="dense")
            for score, idx in scored[:top_k]
            if score > 0.0
        ]

    def search(self, query: str, top_k: int = 5, use_reranker: bool = True) -> List[RetrievalResult]:
        """Run hybrid BM25 + dense search, fuse with RRF, and optionally rerank."""
        if not self._chunks or top_k <= 0:
            return []

        pool_k = max(top_k * self.config.candidate_multiplier, top_k)
        bm25_hits = self.bm25.search(query, top_k=pool_k)
        dense_hits = self.search_dense(query, top_k=pool_k)

        fused = reciprocal_rank_fusion(
            ranked_lists=[bm25_hits, dense_hits],
            rrf_k=self.config.rrf_k,
            top_k=pool_k if (use_reranker and self.reranker is not None) else top_k,
            weights=[self.config.bm25_weight, self.config.dense_weight],
        )

        if use_reranker and self.reranker is not None and fused:
            return self.reranker.rerank(query, fused, top_k=top_k)
        return fused[:top_k]
