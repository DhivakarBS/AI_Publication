"""Unit tests for Markdown report export, ChromaDB collection fallback, and FastAPI wrapper."""

from __future__ import annotations

from pathlib import Path
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from research_intelligence.api import app
from research_intelligence.live_runner import (
    FALLBACK_COLLECTION,
    PREFERRED_COLLECTION,
    build_llm_markdown_report,
    resolve_collection_name,
)


class TestLiveRunnerReportAndApi(unittest.TestCase):
    def setUp(self) -> None:
        self.client = TestClient(app)

    def test_build_llm_markdown_report_contains_key_sections_and_citations(self) -> None:
        evidence = [
            {"paper_id": "PAPER_001", "page": 3, "source": "chromadb", "text": "LoRA on GLUE."},
            {"paper_id": "W999999999", "page": None, "source": "openalex", "text": "Survey paper."},
        ]
        novelty = {
            "novelty_score": 8,
            "novelty_tier": "high",
            "core_verdict": "Distinct legal benchmark adaptation with partial method overlap.",
            "overlaps": [
                {
                    "dimension": "method",
                    "severity": "partial_overlap",
                    "explanation": "Both use parameter-efficient fine-tuning.",
                    "citations": [
                        {
                            "paper_id": "PAPER_001",
                            "page": 3,
                            "evidence": "Uses LoRA fine-tuning on GLUE.",
                        }
                    ],
                },
                {
                    "dimension": "problem",
                    "severity": "novel_adaptation",
                    "explanation": "Targets contract clause extraction.",
                    "citations": [],
                },
            ],
            "differentiators": ["Legal domain transfer objective"],
            "positioning_suggestions": ["Benchmark directly against PAPER_001"],
            "unverified_claims": ["2x faster convergence"],
        }
        feasibility = {
            "overall_feasibility": "medium",
            "feasibility_score": 7,
            "missing_specifications": ["Exact train/val/test split ratio"],
            "factors": [
                {
                    "factor": "compute_realism",
                    "rating": "high",
                    "reasoning": "Single GPU suffices with QLoRA.",
                    "mitigation": "Enable 4-bit quantization.",
                }
            ],
            "estimated_compute": "1x RTX 4090 for ~4 hours",
            "mvp_roadmap": ["Curate public split", "Run baseline", "Measure macro-F1"],
            "corpus_alignment_notes": [
                {
                    "paper_id": "W999999999",
                    "page": None,
                    "evidence": "Aligns with recent PEFT adaptation findings.",
                }
            ],
        }

        report = build_llm_markdown_report(
            idea="Apply QLoRA to legal clause classification on CUAD using macro-F1.",
            provider="gemini",
            evidence=evidence,
            novelty=novelty,
            feasibility=feasibility,
        )

        self.assertIn("8/10", report)
        self.assertIn("`medium`", report)
        self.assertIn("### Overlap Matrix", report)
        self.assertIn("| `method` | `partial_overlap` |", report)
        self.assertIn("`PAPER_001`", report)
        self.assertIn("`W999999999`", report)
        self.assertIn("## Grounded Citations Appendix", report)

    def test_api_rejects_empty_and_whitespace_idea_with_400(self) -> None:
        resp_empty = self.client.post("/assess", json={"idea": ""})
        self.assertEqual(resp_empty.status_code, 400)

        resp_ws = self.client.post("/assess", json={"idea": "   \t\n  "})
        self.assertEqual(resp_ws.status_code, 400)

    def test_collection_fallback_selects_v1_when_v2_absent(self) -> None:
        fake_dir = Path(__file__).resolve().parent
        with patch(
            "research_intelligence.live_runner._list_collection_names",
            return_value=[FALLBACK_COLLECTION],
        ):
            self.assertEqual(resolve_collection_name(db_dir=fake_dir), FALLBACK_COLLECTION)

    def test_collection_prefers_v2_when_present(self) -> None:
        fake_dir = Path(__file__).resolve().parent
        with patch(
            "research_intelligence.live_runner._list_collection_names",
            return_value=[FALLBACK_COLLECTION, PREFERRED_COLLECTION],
        ):
            self.assertEqual(resolve_collection_name(db_dir=fake_dir), PREFERRED_COLLECTION)

    @patch("research_intelligence.api.resolve_collection_name", return_value="ai_ml_papers")
    def test_health_endpoint(self, _mock_col) -> None:
        resp = self.client.get("/health")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["status"], "ok")
        self.assertEqual(data["active_collection"], "ai_ml_papers")
        self.assertIn("default_provider", data)


if __name__ == "__main__":
    unittest.main()
