# Retrieval-Augmented Generation (RAG) Architecture

Retrieval-Augmented Generation (RAG) grounds large language model responses in external, verifiable knowledge bases rather than relying exclusively on parametric memory.

## Core Pipeline Stages

1. **Ingestion & Chunking**: Raw documents (Markdown, PDF, HTML) are normalized and split into overlapping chunks preserving section headings and source metadata.
2. **Indexing**: Each chunk is indexed into both a lexical inverted index (BM25) for exact keyword and identifier matching, and a dense vector store (such as ChromaDB) for semantic similarity search.
3. **Hybrid Retrieval**: At query time, lexical and dense candidate lists are merged using Reciprocal Rank Fusion (RRF), which is rank-based and immune to score-scale mismatch.
4. **Cross-Encoder Reranking**: A cross-encoder model (e.g., `BAAI/bge-reranker-base`) jointly attends to the query and each candidate chunk to re-score the top-K candidates with high precision.
5. **Grounded Generation**: The LLM synthesizes an answer using only the reranked context passages and cites exact chunk IDs.

## Common Failure Modes

- **Chunk Boundary Splitting**: Fixed-width character splitting can cut equations or definitions in half.
- **Exact-Match Blindness**: Pure dense retrieval often misses rare acronyms, error codes, or part numbers.
- **Hallucinated Claims**: Without faithfulness checks, models may extrapolate beyond retrieved passages.
