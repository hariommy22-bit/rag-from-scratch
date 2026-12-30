"""End-to-end extractive RAG: load -> chunk -> index -> retrieve -> cite."""
from __future__ import annotations

import re
from pathlib import Path

from .chunking import chunk_text
from .index import Chunk, Hit, HybridRetriever, tokenize

_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")


class RAGPipeline:
    """A small, readable retrieval-augmented answering pipeline."""

    def __init__(self, chunk_size: int = 120, overlap: int = 30, top_k: int = 4):
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.top_k = top_k
        self.chunks: list[Chunk] = []
        self._retriever: HybridRetriever | None = None

    # -- indexing ---------------------------------------------------------
    def add_document(self, doc_id: str, text: str) -> int:
        """Chunk ``text`` and add it to the index. Returns the chunk count."""
        parts = chunk_text(text, self.chunk_size, self.overlap)
        self.chunks.extend(Chunk(doc_id, i, part) for i, part in enumerate(parts))
        self._retriever = None
        return len(parts)

    def add_directory(self, path: str | Path, glob: str = "*.md") -> int:
        """Add every matching file in a folder. Returns the chunk count."""
        total = 0
        for file in sorted(Path(path).glob(glob)):
            total += self.add_document(file.name, file.read_text(encoding="utf-8"))
        return total

    # -- retrieval --------------------------------------------------------
    def retrieve(self, question: str, top_k: int | None = None) -> list[Hit]:
        if self._retriever is None:
            self._retriever = HybridRetriever(self.chunks)
        return self._retriever.search(question, top_k or self.top_k)

    # -- answering --------------------------------------------------------
    def answer(self, question: str, top_k: int | None = None) -> dict:
        """Retrieve passages and build an extractive answer with citations."""
        hits = self.retrieve(question, top_k)
        q_terms = set(tokenize(question))
        candidates: list[tuple[float, str, Chunk]] = []
        for rank, hit in enumerate(hits):
            for sentence in _SENTENCE_RE.split(hit.chunk.text):
                sentence = sentence.strip()
                if len(sentence.split()) < 4:
                    continue  # skip fragments cut at a chunk edge
                overlap = len(q_terms & set(tokenize(sentence)))
                candidates.append((overlap + 1.0 / (rank + 1), sentence, hit.chunk))
        candidates.sort(key=lambda item: item[0], reverse=True)

        picked: list[tuple[str, Chunk]] = []
        seen: set[str] = set()
        for score, sentence, chunk in candidates:
            if score <= 0 or sentence in seen:
                continue
            seen.add(sentence)
            picked.append((sentence, chunk))
            if len(picked) == 2:
                break

        if not picked:
            return {
                "question": question,
                "answer": "I could not find an answer in the corpus.",
                "sources": [],
                "hits": [],
            }

        answer_text = " ".join(f"{s} [{c.doc_id}#{c.chunk_id}]" for s, c in picked)
        sources = list(dict.fromkeys(f"{c.doc_id}#{c.chunk_id}" for _, c in picked))
        return {
            "question": question,
            "answer": answer_text,
            "sources": sources,
            "hits": [
                {
                    "source": f"{h.chunk.doc_id}#{h.chunk.chunk_id}",
                    "score": round(h.score, 4),
                    "text": h.chunk.text,
                }
                for h in hits
            ],
        }
