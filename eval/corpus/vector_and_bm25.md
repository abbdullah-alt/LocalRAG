# Dense Embeddings, BM25, and Reciprocal Rank Fusion

## Dense Vector Embeddings
An embedding model such as nomic-embed-text transforms a text chunk into a 768-dimensional dense floating-point vector. Sentences expressing the same idea point in nearly the same direction in vector space even when they share zero identical vocabulary words.

## L2 Normalization and Cosine Similarity
Cosine similarity measures the angle between two vectors: cos(A, B) = (A dot B) / (||A|| ||B||). Pre-normalizing every stored vector to unit length (||v|| = 1) turns similarity search across thousands of chunks into a single NumPy matrix-vector dot product: scores = matrix @ query_vector.

## Okapi BM25 Lexical Scoring
Pure dense vector search can miss exact identifiers, acronyms, formulas, or function names. Okapi BM25 scores lexical matches using inverse document frequency (IDF), term frequency saturation controlled by k1 = 1.5, and document length normalization controlled by b = 0.75.

## Reciprocal Rank Fusion (RRF)
Cosine similarity lies between -1 and 1 while BM25 scores can exceed 30, making raw score averaging unreliable. Reciprocal Rank Fusion merges both lists strictly by rank using RRF(d) = 1/(60 + rank_vector) + 1/(60 + rank_bm25), promoting consensus chunks that rank highly in both retrievers.
