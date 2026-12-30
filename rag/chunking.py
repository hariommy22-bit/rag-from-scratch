"""Split documents into overlapping word chunks."""
from __future__ import annotations


def chunk_text(text: str, chunk_size: int = 120, overlap: int = 30) -> list[str]:
    """Split ``text`` into chunks of ``chunk_size`` words.

    Each chunk shares ``overlap`` words with the next chunk so that a sentence
    cut at the edge of one chunk still appears in the next one.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and < chunk_size")
    words = text.split()
    if not words:
        return []
    step = chunk_size - overlap
    chunks: list[str] = []
    for start in range(0, len(words), step):
        piece = words[start:start + chunk_size]
        if not piece:
            break
        chunks.append(" ".join(piece))
        if start + chunk_size >= len(words):
            break
    return chunks
