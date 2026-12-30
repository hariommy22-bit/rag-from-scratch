import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rag.chunking import chunk_text
from rag.index import BM25Index, Chunk, HybridRetriever, tokenize
from rag.pipeline import RAGPipeline

DOCS = {
    "cats.md": "Cats are small carnivorous mammals. Cats sleep for many hours each day. A cat can jump very high.",
    "space.md": "Mars is the fourth planet from the Sun. Mars has two small moons. Rovers explore the surface of Mars.",
}


class ChunkingTest(unittest.TestCase):
    def test_chunk_count_and_overlap(self):
        words = " ".join(f"w{i}" for i in range(25))
        chunks = chunk_text(words, chunk_size=10, overlap=2)
        self.assertEqual(len(chunks), 3)  # starts at word 0, 8 and 16
        self.assertEqual(chunks[0].split()[-2:], chunks[1].split()[:2])

    def test_empty_text(self):
        self.assertEqual(chunk_text("   "), [])

    def test_invalid_overlap(self):
        with self.assertRaises(ValueError):
            chunk_text("some text here", chunk_size=5, overlap=5)


class RetrieverTest(unittest.TestCase):
    def setUp(self):
        self.chunks = [
            Chunk(doc, i, part)
            for doc, text in DOCS.items()
            for i, part in enumerate(chunk_text(text, 20, 4))
        ]

    def test_tokenize_removes_stopwords(self):
        self.assertEqual(tokenize("What is the cat?"), ["cat"])

    def test_bm25_ranks_relevant_chunk_first(self):
        scores = BM25Index(self.chunks).scores("sleep hours")
        best = max(range(len(scores)), key=scores.__getitem__)
        self.assertEqual(self.chunks[best].doc_id, "cats.md")

    def test_hybrid_search_returns_best_doc(self):
        hits = HybridRetriever(self.chunks).search("moons of Mars", top_k=2)
        self.assertEqual(hits[0].chunk.doc_id, "space.md")
        self.assertEqual(len(hits), 1)


class PipelineTest(unittest.TestCase):
    def make_pipeline(self):
        pipe = RAGPipeline(chunk_size=25, overlap=5, top_k=3)
        for name, text in DOCS.items():
            pipe.add_document(name, text)
        return pipe

    def test_answer_includes_citation(self):
        result = self.make_pipeline().answer("How many moons does Mars have?")
        self.assertEqual(result["sources"][0].split("#")[0], "space.md")
        self.assertIn("[space.md#", result["answer"])

    def test_unknown_question_says_not_found(self):
        result = self.make_pipeline().answer("zzzz qqqq")
        self.assertIn("could not find", result["answer"])
        self.assertEqual(result["sources"], [])


if __name__ == "__main__":
    unittest.main()
