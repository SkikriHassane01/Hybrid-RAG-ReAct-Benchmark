"""Unit tests for RecursiveChunker."""

import unittest

from src.retrieval.chunker import Document, RecursiveChunker


class TestRecursiveChunker(unittest.TestCase):
    def test_splits_long_document_with_overlap_and_section_metadata(self):
        doc = Document(
            text=(
                "# Intro\n\n"
                + ("Sentence one about hybrid retrieval. " * 20)
                + "\n\n## Details\n\n"
                + ("Reciprocal rank fusion combines ranked lists cleanly. " * 12)
            ),
            source="guide.md",
            metadata={"author": "test"},
        )
        chunker = RecursiveChunker(chunk_size=180, chunk_overlap=32)
        chunks = chunker.chunk_document(doc)

        self.assertGreater(len(chunks), 3)
        sections = {c.metadata.get("section") for c in chunks}
        self.assertIn("Intro", sections)
        self.assertIn("Details", sections)
        self.assertTrue(all(c.source == "guide.md" for c in chunks))
        self.assertTrue(all(c.metadata.get("author") == "test" for c in chunks))
        self.assertEqual(len({c.chunk_id for c in chunks}), len(chunks))

    def test_invalid_overlap_raises(self):
        with self.assertRaises(ValueError):
            RecursiveChunker(chunk_size=100, chunk_overlap=100)


if __name__ == "__main__":
    unittest.main()
