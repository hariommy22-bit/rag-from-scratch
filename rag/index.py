"""Dependency-free retrieval: BM25, TF-IDF cosine and reciprocal rank fusion."""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have",
    "in", "is", "it", "its", "of", "on", "or", "that", "the", "this", "to", "was",
    "were", "will", "with", "what", "which", "who", "how", "why", "when", "where",
}


def tokenize(text: str) -> list[str]:
    """Lowercase, split on words, and drop common stopwords."""
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOPWORDS]


@dataclass(frozen=True)
class Chunk:
    doc_id: str
    chunk_id: int
    text: str


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float


class BM25Index:
    """Okapi BM25 keyword scoring."""

    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75):
        self.chunks = chunks
        self.k1, self.b = k1, b
        self.docs = [tokenize(c.text) for c in chunks]
        self.tf = [Counter(d) for d in self.docs]
        self.lengths = [len(d) for d in self.docs]
        self.avg_len = (sum(self.lengths) / len(self.lengths)) if self.lengths else 0.0
        df: Counter[str] = Counter()
        for tf in self.tf:
            df.update(tf.keys())
        n = len(chunks)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: str) -> list[float]:
        terms = tokenize(query)
        avg = self.avg_len or 1.0
        out = []
        for i, tf in enumerate(self.tf):
            score = 0.0
            for t in terms:
                f = tf.get(t, 0)
                if not f:
                    continue
                denom = f + self.k1 * (1 - self.b + self.b * self.lengths[i] / avg)
                score += self.idf.get(t, 0.0) * f * (self.k1 + 1) / denom
            out.append(score)
        return out


class TfidfIndex:
    """TF-IDF vectors with cosine similarity."""

    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        self.tf = [Counter(tokenize(c.text)) for c in chunks]
        df: Counter[str] = Counter()
        for tf in self.tf:
            df.update(tf.keys())
        n = len(chunks)
        self.idf = {t: math.log((1 + n) / (1 + f)) + 1.0 for t, f in df.items()}
        self.vectors: list[dict[str, float]] = []
        for tf in self.tf:
            vec = {t: (1 + math.log(f)) * self.idf[t] for t, f in tf.items()}
            norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
            self.vectors.append({t: v / norm for t, v in vec.items()})

    def scores(self, query: str) -> list[float]:
        terms = [t for t in tokenize(query) if t in self.idf]
        counts = Counter(terms)
        qvec = {t: c * self.idf[t] for t, c in counts.items()}
        norm = math.sqrt(sum(v * v for v in qvec.values())) or 1.0
        qvec = {t: v / norm for t, v in qvec.items()}
        return [sum(qv * vec.get(t, 0.0) for t, qv in qvec.items()) for vec in self.vectors]


class HybridRetriever:
    """Merge BM25 and TF-IDF rankings with reciprocal rank fusion (RRF).

    A chunk earns 1 / (k + rank + 1) from each ranking list. Sums are sorted.
    RRF uses ranks, not raw scores, so the two very different scales never clash.
    """

    def __init__(self, chunks: list[Chunk], k: int = 60):
        self.chunks = chunks
        self.k = k
        self.rankers = [BM25Index(chunks), TfidfIndex(chunks)]

    def search(self, query: str, top_k: int = 4) -> list[Hit]:
        fused = [0.0] * len(self.chunks)
        for ranker in self.rankers:
            scores = ranker.scores(query)
            ranked = sorted((i for i, s in enumerate(scores) if s > 0), key=lambda i: scores[i], reverse=True)
            for rank, i in enumerate(ranked):
                fused[i] += 1.0 / (self.k + rank + 1)
        order = sorted(range(len(self.chunks)), key=lambda i: fused[i], reverse=True)
        return [Hit(self.chunks[i], fused[i]) for i in order[:top_k] if fused[i] > 0]
