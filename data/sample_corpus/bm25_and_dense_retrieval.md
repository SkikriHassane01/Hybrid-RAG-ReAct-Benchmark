# BM25 and Dense Vector Retrieval

Combining lexical search with dense semantic embeddings yields stronger recall across both keyword-heavy and paraphrase-heavy queries.

## BM25Okapi

BM25 (Best Matching 25) is a probabilistic ranking function derived from TF-IDF with term-frequency saturation (`k1`, typically 1.2 to 2.0) and document-length normalization (`b`, typically 0.75). It excels on exact names, technical terms, SKU identifiers, and numeric references.

## Dense Embeddings

Dense retrievers map queries and passages into a continuous vector space where cosine similarity captures semantic relatedness. They handle synonyms, paraphrasing, and conceptual questions even when exact lexical overlap is zero.

## Reciprocal Rank Fusion (RRF)

Reciprocal Rank Fusion combines multiple ranked lists without requiring score calibration:

`RRF_score(d) = sum_over_r( 1 / (k + rank_r(d)) )`

A standard smoothing constant is `k = 60`. Documents appearing near the top of both BM25 and dense lists receive a substantial boost over documents found by only one retriever.
