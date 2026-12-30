# Retrieval-Augmented Generation

Retrieval-Augmented Generation, or RAG, combines a search step with a text generation step. A retriever first finds passages that are relevant to a user question. A generator then writes an answer that uses those passages as evidence.

RAG helps when a language model must answer questions about private or recent documents. The model does not need to memorize the facts. Instead, the facts are fetched at question time from an index and placed in the prompt.

A typical RAG pipeline has five stages: load the documents, split them into chunks, index the chunks, retrieve the best chunks for a question, and generate a grounded answer. Each stage can be evaluated on its own.

Good RAG systems always show their sources. A citation lets the reader check the evidence behind an answer.
