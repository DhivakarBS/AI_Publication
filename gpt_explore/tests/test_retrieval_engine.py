"""Unit tests for hybrid retrieval engine: RRF, BM25, diversity cap, reranker fallback, TTL cache."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from research_intelligence.retrieval_engine import (
    RetrievalCache,
    bm25_search,
    diversify_evidence,
    reciprocal_rank_fusion,
    rerank_evidence,
)


class TestRetrievalEngine(unittest.TestCase):
    def test_reciprocal_rank_fusion_boosts_items_in_both_lists(self) -> None:
        dense = [
            {"paper_id": "P1", "page": 1, "text": "alpha beta gamma"},
            {"paper_id": "P2", "page": 2, "text": "delta epsilon zeta"},
            {"paper_id": "P3", "page": 3, "text": "eta theta iota"},
        ]
        bm25 = [
            {"paper_id": "P3", "page": 3, "text": "eta theta iota"},
            {"paper_id": "P1", "page": 1, "text": "alpha beta gamma"},
            {"paper_id": "P4", "page": 4, "text": "kappa lambda mu"},
        ]

        fused = reciprocal_rank_fusion(dense, bm25, k=60)
        ids = [item["paper_id"] for item in fused]
        # P1 (ranks 1+2) and P3 (ranks 3+1) must outrank single-list items P2 and P4.
        self.assertEqual(ids[0], "P1")
        self.assertEqual(ids[1], "P3")
        self.assertIn("P2", ids[2:])
        self.assertIn("P4", ids[2:])
        self.assertGreater(fused[0]["rrf_score"], fused[2]["rrf_score"])

    def test_bm25_search_ranks_lexical_match_first(self) -> None:
        items = [
            {"paper_id": "P1", "page": 1, "text": "image classification with convolutional networks"},
            {"paper_id": "P2", "page": 2, "text": "qlora quantization for legal contract extraction"},
            {"paper_id": "P3", "page": 3, "text": "reinforcement learning in robotics"},
        ]
        ranked = bm25_search("qlora legal contract", items, top_k=3)
        self.assertEqual(ranked[0]["paper_id"], "P2")
        self.assertGreater(ranked[0]["bm25_score"], ranked[1]["bm25_score"])

    def test_diversify_evidence_caps_per_paper(self) -> None:
        items = [
            {"paper_id": "P1", "page": 1, "text": "c1"},
            {"paper_id": "P1", "page": 2, "text": "c2"},
            {"paper_id": "P1", "page": 3, "text": "c3"},
            {"paper_id": "P2", "page": 1, "text": "c4"},
            {"paper_id": "P3", "page": 1, "text": "c5"},
            {"paper_id": "P4", "page": 1, "text": "c6"},
        ]
        kept = diversify_evidence(items, top_k=4, max_per_paper=2)
        self.assertEqual(len(kept), 4)
        self.assertEqual([x["paper_id"] for x in kept], ["P1", "P1", "P2", "P3"])

    def test_diversify_evidence_fallback_fills_when_corpus_is_small(self) -> None:
        items = [
            {"paper_id": "P1", "page": 1, "text": "c1"},
            {"paper_id": "P1", "page": 2, "text": "c2"},
            {"paper_id": "P1", "page": 3, "text": "c3"},
            {"paper_id": "P2", "page": 1, "text": "c4"},
        ]
        kept = diversify_evidence(items, top_k=4, max_per_paper=2)
        self.assertEqual(len(kept), 4)
        # First pass keeps P1, P1, P2; fallback pass appends skipped P1(p.3).
        self.assertEqual([(x["paper_id"], x["page"]) for x in kept], [("P1", 1), ("P1", 2), ("P2", 1), ("P1", 3)])

    def test_rerank_evidence_graceful_fallback_when_disabled_or_missing(self) -> None:
        items = [
            {"paper_id": "P1", "page": 1, "text": "first"},
            {"paper_id": "P2", "page": 2, "text": "second"},
        ]
        with patch.dict(os.environ, {"RI_DISABLE_RERANK": "1"}):
            out = rerank_evidence("test query", items, top_n=2)
        self.assertEqual([x["paper_id"] for x in out], ["P1", "P2"])

        with patch.dict(os.environ, {"RI_DISABLE_RERANK": "0"}):
            with patch("research_intelligence.retrieval_engine._get_reranker", return_value=None):
                out2 = rerank_evidence("test query", items, top_n=2)
        self.assertEqual([x["paper_id"] for x in out2], ["P1", "P2"])

    def test_retrieval_cache_hit_miss_and_ttl_expiry(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache = RetrievalCache(cache_dir=Path(tmp), ttl_seconds=60)
            self.assertIsNone(cache.get("openalex", "qlora legal", 5))

            sample = [{"paper_id": "W1", "title": "QLoRA"}]
            cache.set("openalex", "qlora legal", 5, sample)
            self.assertEqual(cache.get("openalex", "qlora legal", 5), sample)
            # Case/whitespace insensitive key matching.
            self.assertEqual(cache.get("OpenAlex", "  QLoRA   legal ", 5), sample)

            # Expired TTL returns None.
            expired_cache = RetrievalCache(cache_dir=Path(tmp), ttl_seconds=-1)
            self.assertIsNone(expired_cache.get("openalex", "qlora legal", 5))


if __name__ == "__main__":
    unittest.main()
