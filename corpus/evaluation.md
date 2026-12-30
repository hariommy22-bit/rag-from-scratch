# Evaluating a RAG Pipeline

Evaluation answers two questions. Does the retriever find the right passages? Does the answer stay faithful to those passages?

Retrieval quality is measured with recall at k, precision at k, mean reciprocal rank and nDCG. Recall at k is the share of relevant passages that appear in the top k results. Mean reciprocal rank rewards systems that put the first relevant passage near the top.

Answer quality is measured with groundedness and correctness. Groundedness checks whether the claims in an answer can be found in the retrieved context. A high groundedness score means fewer hallucinations.

Build a small evaluation set of real questions with known answers. Run it after every change to the chunk size, the retriever or the prompt. Track the numbers over time.
