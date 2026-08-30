"""Unit tests for BM25OkapiRetriever, RRF fusion, and HybridRetriever."""

import unittest

from src.retrieval.bm25 import BM25OkapiRetriever, RetrievalResult
from src.retrieval.chunker import Chunk
from src.retrieval.hybrid import HybridRetriever, reciprocal_rank_fusion


def _make_chunks():
    return [
        Chunk("c1", "BM25Okapi uses k1 term saturation and b length normalization.", "bm25.md", 0),
        Chunk("c2", "Reciprocal Rank Fusion merges BM25 and dense vector rankings with k=60.", "rrf.md", 0),
        Chunk("c3", "Mistral-7B uses grouped query attention and sliding window attention.", "mistral.md", 0),
    ]


class TestRetrieval(unittest.TestCase):
    def test_bm25_ranks_exact_match_first(self):
        retriever = BM25OkapiRetriever()
        retriever.index(_make_chunks())
        hits = retriever.search("BM25Okapi saturation k1", top_k=2)

        self.assertGreaterEqual(len(hits), 1)
        self.assertEqual(hits[0].chunk.chunk_id, "c1")
        self.assertGreater(hits[0].score, 0.0)

    def test_rrf_boosts_documents_appearing_in_multiple_lists(self):
        c1, c2, c3 = _make_chunks()
        bm25_list = [RetrievalResult(c1, 2.0, "bm25"), RetrievalResult(c2, 1.5, "bm25")]
        dense_list = [RetrievalResult(c3, 0.9, "dense"), RetrievalResult(c2, 0.85, "dense")]

        fused = reciprocal_rank_fusion([bm25_list, dense_list], rrf_k=60, top_k=3)
        self.assertEqual(fused[0].chunk.chunk_id, "c2")
        self.assertAlmostEqual(fused[0].score, round(2.0 / 62.0, 6), places=5)

    def test_hybrid_retriever_returns_results(self):
        hybrid = HybridRetriever()
        hybrid.index(_make_chunks())
        hits = hybrid.search("sliding window attention Mistral", top_k=2)

        self.assertEqual(hits[0].chunk.chunk_id, "c3")
        self.assertEqual(hits[0].retriever, "hybrid_rrf")


if __name__ == "__main__":
    unittest.main()
