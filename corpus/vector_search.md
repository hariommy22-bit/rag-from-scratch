# Chunking and Search

Chunking splits a long document into short passages. A common rule is 100 to 300 words per chunk with a small overlap, so that a sentence cut at the edge of one chunk still appears in the next chunk.

Sparse retrieval methods such as BM25 match keywords. BM25 scores a chunk by term frequency, inverse document frequency and chunk length. It needs no training and works well for exact names and rare terms.

Dense retrieval methods embed text as vectors and compare them with cosine similarity. Dense search captures meaning, so it can find a passage that shares no words with the question.

Hybrid search runs both methods and merges the ranked lists. Reciprocal rank fusion is a simple merge rule: each chunk earns 1 / (60 + rank) from every list, and the sums are sorted. RRF is robust because it uses ranks, not raw scores.
