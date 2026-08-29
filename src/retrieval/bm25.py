"""Pure-Python/NumPy BM25Okapi lexical retriever with zero heavy dependencies."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence

from .chunker import Chunk


_TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+")

_STOPWORDS = frozenset(
    {
        "a", "an", "the", "and", "or", "but", "in", "on", "at", "to", "for",
        "of", "with", "by", "from", "is", "are", "was", "were", "be", "been",
        "being", "it", "this", "that", "as", "if", "into", "than", "then",
    }
)


def tokenize(text: str, remove_stopwords: bool = True) -> List[str]:
    """Lowercase alphanumeric tokenizer suitable for technical BM25 retrieval."""
    tokens = _TOKEN_RE.findall(text.lower())
    if remove_stopwords:
        return [tok for tok in tokens if tok not in _STOPWORDS]
    return tokens


@dataclass(frozen=True)
class RetrievalResult:
    """Scored retrieval hit referencing an indexed Chunk."""

    chunk: Chunk
    score: float
    retriever: str = "bm25"


class BM25OkapiRetriever:
    """Exact BM25Okapi scoring implementation.

    Formula:
        score(q, d) = sum_{t in q} IDF(t) * (f(t, d) * (k1 + 1))
                      / (f(t, d) + k1 * (1 - b + b * |d| / avgdl))
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75, epsilon: float = 0.25) -> None:
        self.k1 = k1
        self.b = b
        self.epsilon = epsilon

        self._chunks: List[Chunk] = []
        self._doc_freqs: List[Counter[str]] = []
        self._doc_lens: List[int] = []
        self._idf: dict[str, float] = {}
        self._avgdl: float = 0.0

    @property
    def size(self) -> int:
        return len(self._chunks)

    def index(self, chunks: Sequence[Chunk]) -> None:
        """Build the inverted BM25 statistics over the given chunks."""
        self._chunks = list(chunks)
        self._doc_freqs = []
        self._doc_lens = []
        df: Counter[str] = Counter()

        for chunk in self._chunks:
            tokens = tokenize(chunk.text)
            counts = Counter(tokens)
            self._doc_freqs.append(counts)
            self._doc_lens.append(len(tokens))
            for term in counts:
                df[term] += 1

        n_docs = len(self._chunks)
        self._avgdl = (sum(self._doc_lens) / n_docs) if n_docs > 0 else 0.0
        self._idf = {}
        if n_docs == 0:
            return

        idf_sum = 0.0
        negative_terms: List[str] = []
        for term, freq in df.items():
            idf = math.log((n_docs - freq + 0.5) / (freq + 0.5))
            self._idf[term] = idf
            idf_sum += idf
            if idf < 0:
                negative_terms.append(term)

        avg_idf = idf_sum / len(self._idf) if self._idf else 0.0
        floor_idf = self.epsilon * avg_idf
        for term in negative_terms:
            self._idf[term] = max(floor_idf, 0.0)

    def add_chunks(self, new_chunks: Iterable[Chunk]) -> None:
        """Append chunks and rebuild the index."""
        combined = list(self._chunks) + list(new_chunks)
        self.index(combined)

    def score_query(self, query: str) -> List[float]:
        """Compute BM25Okapi scores for every indexed chunk."""
        if not self._chunks:
            return []

        q_tokens = tokenize(query)
        if not q_tokens:
            return [0.0] * len(self._chunks)

        avgdl = self._avgdl if self._avgdl > 0 else 1.0
        scores = [0.0] * len(self._chunks)

        for term in q_tokens:
            idf = self._idf.get(term)
            if idf is None or idf <= 0.0:
                continue
            for idx, doc_counts in enumerate(self._doc_freqs):
                tf = doc_counts.get(term, 0)
                if tf == 0:
                    continue
                doc_len = self._doc_lens[idx]
                denom = tf + self.k1 * (1.0 - self.b + self.b * (doc_len / avgdl))
                scores[idx] += idf * ((tf * (self.k1 + 1.0)) / denom)
        return scores

    def search(self, query: str, top_k: int = 5) -> List[RetrievalResult]:
        """Return top-K chunks ranked by BM25Okapi score."""
        if not self._chunks or top_k <= 0:
            return []

        scores = self.score_query(query)
        ranked_indices = sorted(
            range(len(scores)),
            key=lambda i: (scores[i], -i),
            reverse=True,
        )[:top_k]

        return [
            RetrievalResult(chunk=self._chunks[i], score=round(scores[i], 6), retriever="bm25")
            for i in ranked_indices
            if scores[i] > 0.0
        ]
