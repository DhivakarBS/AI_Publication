"""Unit tests for LLM-backed research intelligence nodes, client, and schemas."""

from __future__ import annotations

import os
import unittest
from unittest.mock import MagicMock, patch

from pydantic import ValidationError

from research_intelligence.agent_nodes import (
    _compact_evidence,
    assess_all_llm,
    assess_feasibility_llm,
    assess_gaps_llm,
    assess_novelty_llm,
)
from research_intelligence.llm_client import get_llm, invoke_structured
from research_intelligence.schemas import (
    CombinedResearchAssessment,
    FeasibilityAssessment,
    FeasibilityFactor,
    GapAssessment,
    GroundedCitation,
    NoveltyAssessment,
    OverlapItem,
    ResearchGapItem,
)


class TestAgentNodesAndSchemas(unittest.TestCase):
    def setUp(self) -> None:
        self.retrieved_evidence = [
            {
                "paper_id": "PAPER_001",
                "page": 3,
                "source": "chromadb",
                "text": "Uses LoRA fine-tuning on GLUE with F1 metric.",
            },
            {
                "paper_id": "W1234567890",
                "page": None,
                "source": "openalex",
                "text": "Recent survey on parameter-efficient adaptation.",
            },
        ]

    @patch("research_intelligence.agent_nodes.invoke_structured")
    def test_novelty_filters_hallucinated_citations(self, mock_invoke) -> None:
        mock_invoke.return_value = NoveltyAssessment(
            novelty_score=7,
            novelty_tier="high",
            core_verdict="Strong adaptation with partial method overlap.",
            overlaps=[
                OverlapItem(
                    dimension="method",
                    severity="partial_overlap",
                    explanation="Both apply parameter-efficient fine-tuning.",
                    citations=[
                        GroundedCitation(
                            paper_id="PAPER_001",
                            page=3,
                            evidence="Uses LoRA fine-tuning on GLUE.",
                        ),
                        GroundedCitation(
                            paper_id="HALLUCINATED_999",
                            page=1,
                            evidence="Made-up paper citation.",
                        ),
                    ],
                ),
                OverlapItem(
                    dimension="dataset",
                    severity="novel_adaptation",
                    explanation="Targets a new domain benchmark.",
                    citations=[
                        GroundedCitation(
                            paper_id="W1234567890",
                            page=None,
                            evidence="Discusses adaptation benchmarks.",
                        ),
                        GroundedCitation(
                            paper_id="FAKE_ID",
                            page=None,
                            evidence="Should be stripped.",
                        ),
                    ],
                ),
            ],
            differentiators=["Cross-domain transfer objective"],
            positioning_suggestions=["Compare directly against PAPER_001"],
            unverified_claims=["Achieves 2x lower memory footprint"],
        )

        result = assess_novelty_llm(
            proposed_idea="Apply QLoRA to domain-specific legal classification on CUAD using macro-F1.",
            retrieved_evidence=self.retrieved_evidence,
        )

        mock_invoke.assert_called_once()
        method_ids = [c.paper_id for c in result.overlaps[0].citations]
        dataset_ids = [c.paper_id for c in result.overlaps[1].citations]
        self.assertEqual(method_ids, ["PAPER_001"])
        self.assertEqual(dataset_ids, ["W1234567890"])

    @patch("research_intelligence.agent_nodes.invoke_structured")
    def test_feasibility_filters_hallucinated_citations(self, mock_invoke) -> None:
        mock_invoke.return_value = FeasibilityAssessment(
            overall_feasibility="medium",
            feasibility_score=6,
            missing_specifications=[],
            factors=[
                FeasibilityFactor(
                    factor="compute_realism",
                    rating="high",
                    reasoning="Single consumer GPU suffices with QLoRA.",
                    mitigation="Use 4-bit quantization and gradient checkpointing.",
                )
            ],
            estimated_compute="1x RTX 4090 (24GB) for ~6 hours",
            mvp_roadmap=["Prepare public dataset split", "Run baseline", "Evaluate macro-F1"],
            corpus_alignment_notes=[
                GroundedCitation(
                    paper_id="PAPER_001",
                    page=3,
                    evidence="LoRA setup aligns with single-GPU constraints.",
                ),
                GroundedCitation(
                    paper_id="GHOST_PAPER_42",
                    page=5,
                    evidence="Non-existent paper should be removed.",
                ),
            ],
        )

        result = assess_feasibility_llm(
            proposed_idea="Apply QLoRA to domain-specific legal classification on CUAD using macro-F1.",
            retrieved_evidence=self.retrieved_evidence,
        )

        mock_invoke.assert_called_once()
        note_ids = [c.paper_id for c in result.corpus_alignment_notes]
        self.assertEqual(note_ids, ["PAPER_001"])

    def test_get_llm_rejects_unsupported_provider(self) -> None:
        with self.assertRaises(ValueError):
            get_llm(provider="unsupported_provider")

    def test_get_llm_gemini_default_and_ri_env_override(self) -> None:
        import sys

        fake_genai = MagicMock()
        with patch.dict(sys.modules, {"langchain_google_genai": fake_genai}):
            clean_env = {k: v for k, v in os.environ.items() if k not in {"RI_GEMINI_MODEL", "GEMINI_MODEL"}}
            with patch.dict(os.environ, clean_env, clear=True):
                get_llm(provider="gemini")
            fake_genai.ChatGoogleGenerativeAI.assert_called_with(
                model="gemini-3.5-flash-lite",
                temperature=0.1,
                timeout=60,
                max_retries=0,
            )

            fake_genai.ChatGoogleGenerativeAI.reset_mock()
            with patch.dict(os.environ, {"RI_GEMINI_MODEL": "gemini-3.5-flash", "GEMINI_MODEL": "gemini-legacy"}):
                get_llm(provider="gemini")
            fake_genai.ChatGoogleGenerativeAI.assert_called_with(
                model="gemini-3.5-flash",
                temperature=0.1,
                timeout=60,
                max_retries=0,
            )

    def test_schema_rejects_out_of_range_scores(self) -> None:
        with self.assertRaises(ValidationError):
            NoveltyAssessment(
                novelty_score=15,
                novelty_tier="high",
                core_verdict="Invalid score.",
            )

        with self.assertRaises(ValidationError):
            NoveltyAssessment(
                novelty_score=0,
                novelty_tier="low",
                core_verdict="Invalid score.",
            )

        with self.assertRaises(ValidationError):
            FeasibilityAssessment(
                overall_feasibility="high",
                feasibility_score=11,
                estimated_compute="1 GPU",
            )

    @patch("research_intelligence.agent_nodes.invoke_structured")
    def test_gaps_filters_hallucinated_citations(self, mock_invoke) -> None:
        mock_invoke.return_value = GapAssessment(
            gap_confidence="medium",
            summary="Evidence highlights evaluation gaps across adaptation benchmarks.",
            gaps=[
                ResearchGapItem(
                    gap_type="missing_evaluation",
                    severity="high",
                    title="Limited cross-domain robustness checks",
                    description="Retrieved works do not evaluate distribution shift thoroughly.",
                    suggested_direction="Add out-of-domain evaluation splits.",
                    citations=[
                        GroundedCitation(
                            paper_id="PAPER_001",
                            page=3,
                            evidence="Evaluated only on GLUE.",
                        ),
                        GroundedCitation(
                            paper_id="FAKE_GAP_ID",
                            page=2,
                            evidence="Hallucinated citation should be stripped.",
                        ),
                    ],
                )
            ],
            corpus_blind_spots=["No retrieved paper covers legal-domain corpora."],
        )

        result = assess_gaps_llm(
            proposed_idea="Apply QLoRA to legal clause classification.",
            retrieved_evidence=self.retrieved_evidence,
        )

        mock_invoke.assert_called_once()
        gap_ids = [c.paper_id for c in result.gaps[0].citations]
        self.assertEqual(gap_ids, ["PAPER_001"])

    @patch("research_intelligence.agent_nodes.invoke_structured")
    def test_assess_all_llm_parallel_execution_and_filters_all_sections(self, mock_invoke) -> None:
        nov = NoveltyAssessment(
            novelty_score=7,
            novelty_tier="high",
            core_verdict="Novel target domain.",
            overlaps=[
                OverlapItem(
                    dimension="method",
                    severity="partial_overlap",
                    explanation="Uses PEFT.",
                    citations=[
                        GroundedCitation(paper_id="PAPER_001", page=3, evidence="LoRA on GLUE."),
                        GroundedCitation(paper_id="GHOST_NOV", page=1, evidence="Fake."),
                    ],
                )
            ],
        )
        fea = FeasibilityAssessment(
            overall_feasibility="medium",
            feasibility_score=6,
            estimated_compute="1x RTX 4090 for ~4h",
            corpus_alignment_notes=[
                GroundedCitation(paper_id="W1234567890", page=None, evidence="Survey context."),
                GroundedCitation(paper_id="GHOST_FEA", page=4, evidence="Fake."),
            ],
        )
        gap = GapAssessment(
            gap_confidence="medium",
            summary="Partial evidence coverage.",
            gaps=[
                ResearchGapItem(
                    gap_type="open_future_work",
                    severity="medium",
                    title="Low-resource adaptation",
                    description="Needs empirical evaluation.",
                    suggested_direction="Test few-shot legal splits.",
                    citations=[
                        GroundedCitation(paper_id="PAPER_001", page=3, evidence="GLUE only."),
                        GroundedCitation(paper_id="GHOST_GAP", page=9, evidence="Fake."),
                    ],
                )
            ],
            corpus_blind_spots=["Missing legal benchmarks."],
        )

        def _dispatch(**kwargs):
            schema = kwargs["schema"]
            if schema is NoveltyAssessment:
                return nov
            if schema is FeasibilityAssessment:
                return fea
            if schema is GapAssessment:
                return gap
            raise AssertionError(f"Unexpected schema: {schema}")

        mock_invoke.side_effect = _dispatch

        result = assess_all_llm(
            proposed_idea="Apply QLoRA to legal clause classification.",
            retrieved_evidence=self.retrieved_evidence,
        )

        self.assertEqual(mock_invoke.call_count, 3)
        self.assertEqual([c.paper_id for c in result.novelty.overlaps[0].citations], ["PAPER_001"])
        self.assertEqual([c.paper_id for c in result.feasibility.corpus_alignment_notes], ["W1234567890"])
        self.assertEqual([c.paper_id for c in result.gaps.gaps[0].citations], ["PAPER_001"])

    def test_compact_evidence_drops_extra_keys_and_trims_text(self) -> None:
        raw = [
            {
                "paper_id": "PAPER_001",
                "page": 5,
                "section": "results",
                "chunk_id": "PAPER_001_CHUNK_005",
                "similarity": 88.12,
                "source": "chromadb",
                "doi": "10.1000/xyz",
                "text": "A" * 1200,
            }
        ]
        compacted = _compact_evidence(raw, max_chars_per_item=900)
        self.assertEqual(len(compacted), 1)
        self.assertEqual(set(compacted[0].keys()), {"paper_id", "page", "section", "evidence"})
        self.assertEqual(len(compacted[0]["evidence"]), 900)

    @patch("research_intelligence.agent_nodes.invoke_structured")
    def test_assess_all_llm_includes_paper_facts_context_and_is_optional(self, mock_invoke) -> None:
        def _dispatch(**kwargs):
            schema = kwargs["schema"]
            if schema is NoveltyAssessment:
                return NoveltyAssessment(novelty_score=7, novelty_tier="high", core_verdict="Ok.")
            if schema is FeasibilityAssessment:
                return FeasibilityAssessment(overall_feasibility="high", feasibility_score=8, estimated_compute="1 GPU")
            if schema is GapAssessment:
                return GapAssessment(gap_confidence="medium", summary="Ok.")
            raise AssertionError(f"Unexpected schema: {schema}")

        mock_invoke.side_effect = _dispatch

        # Without paper_facts_context: omitted from prompts
        assess_all_llm("Idea text", self.retrieved_evidence)
        for call in mock_invoke.call_args_list:
            self.assertNotIn("UPLOADED_PAPER_FACTS:", call.kwargs["user_prompt"])

        mock_invoke.reset_mock()

        # With paper_facts_context: included in all 3 parallel prompts
        facts_ctx = "### Datasets & Benchmarks\n- GLUE (experiments, p.5)"
        assess_all_llm("Idea text", self.retrieved_evidence, paper_facts_context=facts_ctx)
        self.assertEqual(mock_invoke.call_count, 3)
        for call in mock_invoke.call_args_list:
            self.assertIn("UPLOADED_PAPER_FACTS:", call.kwargs["user_prompt"])
            self.assertIn("GLUE (experiments, p.5)", call.kwargs["user_prompt"])

    @patch("research_intelligence.llm_client.time.sleep")
    @patch("research_intelligence.llm_client.get_llm")
    def test_invoke_structured_retries_on_429_and_succeeds(self, mock_get_llm, mock_sleep) -> None:
        expected = GapAssessment(gap_confidence="high", summary="Success after retry.")
        structured = MagicMock()
        structured.invoke.side_effect = [
            RuntimeError("429 RESOURCE_EXHAUSTED {'retryDelay': '12s'}"),
            expected,
        ]
        llm = MagicMock()
        llm.with_structured_output.return_value = structured
        mock_get_llm.return_value = llm

        out = invoke_structured("sys", "user", GapAssessment, max_retries=3)
        self.assertEqual(out, expected)
        self.assertEqual(structured.invoke.call_count, 2)
        mock_sleep.assert_called_once_with(12.0)

    @patch("research_intelligence.llm_client.time.sleep")
    @patch("research_intelligence.llm_client.get_llm")
    def test_invoke_structured_raises_immediately_on_non_429(self, mock_get_llm, mock_sleep) -> None:
        structured = MagicMock()
        structured.invoke.side_effect = ValueError("Invalid API key")
        llm = MagicMock()
        llm.with_structured_output.return_value = structured
        mock_get_llm.return_value = llm

        with self.assertRaises(ValueError):
            invoke_structured("sys", "user", GapAssessment, max_retries=3)
        self.assertEqual(structured.invoke.call_count, 1)
        mock_sleep.assert_not_called()

    @patch("research_intelligence.llm_client.time.sleep")
    @patch("research_intelligence.llm_client.get_llm")
    def test_invoke_structured_fails_fast_on_daily_quota_errors(self, mock_get_llm, mock_sleep) -> None:
        daily_errors = [
            "429 RESOURCE_EXHAUSTED: GenerateRequestsPerDayPerProjectPerModel exceeded",
            "429 quota exceeded (PerDay limit reached)",
            "429 RESOURCE_EXHAUSTED {'retryDelay': '180s'}",
        ]
        for err_msg in daily_errors:
            with self.subTest(err_msg=err_msg):
                structured = MagicMock()
                structured.invoke.side_effect = RuntimeError(err_msg)
                llm = MagicMock()
                llm.with_structured_output.return_value = structured
                mock_get_llm.return_value = llm
                mock_sleep.reset_mock()

                with self.assertRaises(RuntimeError):
                    invoke_structured("sys", "user", GapAssessment, max_retries=3)
                self.assertEqual(structured.invoke.call_count, 1)
                mock_sleep.assert_not_called()

    @patch("research_intelligence.llm_client.time.sleep")
    @patch("research_intelligence.llm_client.get_llm")
    def test_invoke_structured_retries_on_503_unavailable_and_succeeds(self, mock_get_llm, mock_sleep) -> None:
        expected = GapAssessment(gap_confidence="medium", summary="Recovered from 503.")
        structured = MagicMock()
        structured.invoke.side_effect = [
            RuntimeError("503 UNAVAILABLE: This model is currently experiencing high demand."),
            expected,
        ]
        llm = MagicMock()
        llm.with_structured_output.return_value = structured
        mock_get_llm.return_value = llm

        out = invoke_structured("sys", "user", GapAssessment, max_retries=3)
        self.assertEqual(out, expected)
        self.assertEqual(structured.invoke.call_count, 2)
        mock_sleep.assert_called_once()
        sleep_arg = mock_sleep.call_args[0][0]
        self.assertGreaterEqual(sleep_arg, 3.0)
        self.assertLessEqual(sleep_arg, 30.0)

    @patch("research_intelligence.agent_nodes.invoke_structured")
    @patch("research_intelligence.agent_nodes.ThreadPoolExecutor")
    def test_assess_all_llm_ri_max_workers_default_and_override(self, mock_executor_cls, mock_invoke) -> None:
        def _make_executor(max_workers: int):
            from concurrent.futures import ThreadPoolExecutor as RealExecutor

            return RealExecutor(max_workers=max_workers)

        def _dispatch(**kwargs):
            schema = kwargs["schema"]
            if schema is NoveltyAssessment:
                return NoveltyAssessment(novelty_score=7, novelty_tier="high", core_verdict="Ok.")
            if schema is FeasibilityAssessment:
                return FeasibilityAssessment(overall_feasibility="high", feasibility_score=8, estimated_compute="1 GPU")
            if schema is GapAssessment:
                return GapAssessment(gap_confidence="medium", summary="Ok.")
            raise AssertionError(f"Unexpected schema: {schema}")

        mock_executor_cls.side_effect = _make_executor
        mock_invoke.side_effect = _dispatch

        # Default (unset) -> 1
        env_without = {k: v for k, v in os.environ.items() if k != "RI_MAX_WORKERS"}
        with patch.dict(os.environ, env_without, clear=True):
            assess_all_llm("Idea", self.retrieved_evidence)
        mock_executor_cls.assert_called_with(max_workers=1)

        # Explicit RI_MAX_WORKERS=3 -> 3
        with patch.dict(os.environ, {"RI_MAX_WORKERS": "3"}):
            assess_all_llm("Idea", self.retrieved_evidence)
        mock_executor_cls.assert_called_with(max_workers=3)


if __name__ == "__main__":
    unittest.main()
