# rag-from-scratch

![CI](https://github.com/hariommy22-bit/rag-from-scratch/actions/workflows/ci.yml/badge.svg)

A small, readable Retrieval-Augmented Generation (RAG) pipeline in pure Python.
No dependencies, no API keys, no external services.

RAG lets a language model answer from your own documents. This project shows the
whole pipeline in about 350 lines of standard-library Python.

## How it works

```
documents (.md)
     |
     v
  chunking  ---> overlapping word windows (default: 120 words, 30 overlap)
     |
     v
  hybrid index ---> BM25 (keywords) + TF-IDF cosine (term weights)
     |
     v
  reciprocal rank fusion ---> merge both ranked lists
     |
     v
  extractive answer ---> best sentences + [source#chunk] citations
```

## Quickstart

Requires Python 3.10 or newer. There is nothing to install.

```bash
python -m rag "What is reciprocal rank fusion?"
python -m rag "How is retrieval quality measured?" --docs corpus --top-k 3
python -m rag "What should a grounded prompt say?" --json
```

The command prints an answer with citations and lists the sources it used.

## Use it as a library

```python
from rag import RAGPipeline

pipe = RAGPipeline(chunk_size=120, overlap=30, top_k=4)
pipe.add_directory("corpus")
result = pipe.answer("Why does chunk overlap help?")
print(result["answer"])
print(result["sources"])
```

Add your own text with `pipe.add_document("notes.md", text)`.

## Design choices

- **Zero dependencies.** BM25, TF-IDF and RRF are short enough to read in one sitting.
- **Hybrid retrieval.** BM25 catches exact names; TF-IDF adds term weighting; RRF merges them by rank, so score scales never clash.
- **Extractive answers.** Sentences from the best chunks are ranked by question-term overlap. Every sentence carries a citation.
- **Says "I don't know".** If no passage matches, the pipeline does not guess.
- **Tested.** `python -m unittest discover -s tests -v` runs the test suite.

## Project layout

```
rag/
  chunking.py   split documents into overlapping chunks
  index.py      BM25, TF-IDF, hybrid retriever with RRF
  pipeline.py   load -> chunk -> index -> retrieve -> cite
  cli.py        command line interface
corpus/         sample markdown knowledge base
tests/          unit tests
```

## Next steps

- Add dense embeddings for semantic search.
- Swap the extractive answer step for an LLM call with the same citation prompt.
- Measure retrieval quality with rag-eval-kit.

## License

MIT
