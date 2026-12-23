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

    @patch("research_intelligence.api.run_assessment")
    def test_assess_pdf_endpoint_returns_facts_and_cleans_up_temp_file(self, mock_run) -> None:
        captured_paths: list[Path] = []

        def _fake_run(**kwargs):
            pdf_path = Path(kwargs["pdf_path"])
            captured_paths.append(pdf_path)
            self.assertTrue(pdf_path.is_file())
            return {
                "idea": kwargs["idea"],
                "provider": "gemini",
                "active_collection": "ai_ml_papers",
                "retrieved_evidence": [],
                "novelty_assessment": {"novelty_score": 8, "novelty_tier": "high", "core_verdict": "Strong."},
                "feasibility_assessment": {"feasibility_score": 8, "overall_feasibility": "high", "estimated_compute": "1 GPU"},
                "gaps": {"gap_confidence": "medium", "summary": "Ok.", "gaps": [], "corpus_blind_spots": []},
                "comparison_matrix": [],
                "markdown_report": "# Report",
                "paper_facts": {"datasets": [{"value": "GLUE"}]},
                "model_roles": {"proposed": [{"value": "LoRA"}], "baselines": []},
                "novelty_signals": {"contributions": [], "proposed": [{"value": "LoRA"}], "datasets": [{"value": "GLUE"}], "metrics": []},
            }

        mock_run.side_effect = _fake_run
        resp = self.client.post(
            "/assess-pdf",
            data={"idea": "LoRA fine-tuning"},
            files={"file": ("lora.pdf", b"%PDF-1.4 mock", "application/pdf")},
        )
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertIn("paper_facts", body)
        self.assertIn("model_roles", body)
        self.assertIn("novelty_signals", body)
        # Temporary uploaded PDF must be deleted after the request completes.
        self.assertEqual(len(captured_paths), 1)
        self.assertFalse(captured_paths[0].exists())

    def test_assess_pdf_rejects_non_pdf_upload_with_400(self) -> None:
        resp = self.client.post(
            "/assess-pdf",
            data={"idea": "LoRA fine-tuning"},
            files={"file": ("notes.txt", b"hello", "text/plain")},
        )
        self.assertEqual(resp.status_code, 400)


if __name__ == "__main__":
    unittest.main()
