import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import rag


class SQLiteIndexTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.docs = Path(tmp.name) / "docs"
        self.docs.mkdir()
        index = patch.object(rag, "INDEX_DIR", self.docs.parent / "index")
        index.start()
        self.addCleanup(index.stop)
        embed = patch.object(rag, "embed")
        self.embed = embed.start()
        self.addCleanup(embed.stop)
        self.embed.return_value = [[100, 100], [1, 0], [-1, 0]]
        for name in ("a", "b", "c"):
            (self.docs / f"{name}.txt").write_text(name)
        rag.ingest(self.docs)
        self.embed.return_value = [[2, 0]]

    def test_cosine_and_limit(self):
        hits = rag.retrieve("q", 2)
        self.assertEqual([m["text"] for m, _ in hits], ["b", "a"])
        self.assertAlmostEqual(hits[0][1], 1)
        self.assertAlmostEqual(hits[1][1], 2 ** -0.5, places=6)
        self.assertEqual(rag.retrieve("q")[-1][1], -1)

    def test_rebuild_and_page_citation(self):
        for path in self.docs.iterdir():
            path.unlink()
        pdf = self.docs / "sample.pdf"
        pdf.touch()
        with patch.object(rag, "read_pages", return_value=[(3, "terms")]):
            rag.ingest(self.docs)
        self.assertEqual(rag.retrieve("q"), [
            ({"file": str(pdf), "page": 3, "text": "terms"}, 1.0)
        ])

    def test_failed_rebuild_preserves_index(self):
        self.embed.return_value = [[1, 0], [0, 0], [1, 1]]
        with self.assertRaises(ValueError):
            rag.ingest(self.docs)
        self.embed.return_value = [[2, 0]]
        self.assertEqual(rag.retrieve("q")[0][0]["text"], "b")

    def test_incompatible_model_or_dimensions(self):
        with patch.object(rag, "EMBED_MODEL", "another-model"):
            with self.assertRaisesRegex(SystemExit, "Index uses"):
                rag.retrieve("q")
        self.embed.return_value = [[1, 2, 3]]
        with self.assertRaisesRegex(SystemExit, "dimensions"):
            rag.retrieve("q")
