"""Unit tests for LLM-backed research intelligence nodes, client, and schemas."""

from __future__ import annotations

import os
import unittest
from unittest.mock import MagicMock, patch

from pydantic import ValidationError

from research_intelligence.agent_nodes import (
    COMBINED_SYSTEM_PROMPT,
    _build_user_prompt,
    _compact_evidence,
    _reconcile_feasibility_score,
    _verify_supporting_spans,
    assess_all_llm,
    assess_claim_traceability_llm,
    assess_feasibility_llm,
    assess_gaps_llm,
    assess_novelty_llm,
    build_evidence_facts,
    build_input_claims,
    verify_claim_evidence_links,
)
from research_intelligence.llm_client import get_llm, invoke_structured
from research_intelligence.schemas import (
    ClaimEvidenceLink,
    ClaimTraceabilityAssessment,
    CombinedResearchAssessment,
    FeasibilityAssessment,
    FeasibilityFactor,
    GapAssessment,
    GroundedCitation,
    NoveltyAssessment,
    OverlapItem,
    ResearchGapItem,
    VerbatimSpan,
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

    def test_build_input_claims_from_facts_and_idea_fallback(self) -> None:
        facts = {
            "contributions": [{"value": "New sparse adapter", "section": "abstract", "page_number": 1}],
            "models_methods": [
                {"value": "BioLens", "section": "abstract", "page_number": 1},
                {"value": "QLoRA adapter fine-tuning", "section": "methodology", "page_number": 3},
            ],
            "datasets": [{"value": "CUAD", "section": "experiments", "page_number": 4}],
            "metrics": [{"value": "Macro-F1: 88.2", "section": "results", "page_number": 6}],
            "limitations": [{"value": "Small test set", "section": "limitations", "page_number": 7}],
        }
        claims = build_input_claims("ignored", paper_facts=facts)
        self.assertEqual([c["claim_id"] for c in claims], ["U1", "U2", "U3", "U4", "U5"])
        self.assertEqual([c["category"] for c in claims], ["contribution", "method", "dataset", "metric", "limitation"])
        self.assertNotIn("BioLens", [c["text"] for c in claims])

        idea_claims = build_input_claims("First claim sentence. Second claim sentence!")
        self.assertEqual([c["claim_id"] for c in idea_claims], ["U1", "U2"])
        self.assertEqual(idea_claims[0]["category"], "idea_claim")

    def test_build_evidence_facts_assigns_p_ids_and_preserves_metadata(self) -> None:
        facts = build_evidence_facts(
            [
                {
                    "paper_id": "PAPER_001",
                    "page": 3,
                    "section": "methodology",
                    "source": "chromadb",
                    "text": "X" * 1500,
                },
                {
                    "paper_id": "W99",
                    "page": None,
                    "source": "openalex",
                    "title": "Survey Title",
                    "year": 2025,
                    "text": "Survey abstract.",
                },
            ],
            max_chars_per_item=1200,
        )
        self.assertEqual([f["evidence_id"] for f in facts], ["P1", "P2"])
        self.assertEqual(len(facts[0]["fact"]), 1200)
        self.assertEqual(facts[1]["title"], "Survey Title")
        self.assertEqual(facts[1]["year"], 2025)

    def test_verify_claim_evidence_links_enforces_exact_coverage_and_strips_hallucinations(self) -> None:
        input_claims = [
            {"claim_id": "U1", "category": "contribution", "text": "Claim 1"},
            {"claim_id": "U2", "category": "method", "text": "Claim 2"},
            {"claim_id": "U3", "category": "dataset", "text": "Claim 3"},
        ]
        evidence_facts = [
            {"evidence_id": "P1", "paper_id": "PAPER_001", "fact": "Fact 1"},
            {"evidence_id": "P2", "paper_id": "W123", "fact": "Fact 2"},
        ]
        raw_links = [
            ClaimEvidenceLink(
                claim_id="U1",
                evidence_ids=["P1", "P99"],
                relation="incremental",
                score_impact="positive",
                rationale="Extends P1.",
            ),
            ClaimEvidenceLink(
                claim_id="U2",
                evidence_ids=["P77"],
                relation="overlaps",
                score_impact="negative",
                rationale="Hallucinated P77 only.",
            ),
            ClaimEvidenceLink(
                claim_id="U99",
                evidence_ids=["P1"],
                relation="supported",
                score_impact="positive",
                rationale="Invented claim ID should be dropped.",
            ),
        ]

        verified = verify_claim_evidence_links(raw_links, input_claims, evidence_facts)
        self.assertEqual([l.claim_id for l in verified], ["U1", "U2", "U3"])
        self.assertEqual(verified[0].evidence_ids, ["P1"])
        self.assertEqual(verified[0].relation, "incremental")
        # All P# IDs hallucinated -> downgraded to unverified
        self.assertEqual(verified[1].evidence_ids, [])
        self.assertEqual(verified[1].relation, "unverified")
        # Missing U3 -> auto-filled as unverified
        self.assertEqual(verified[2].evidence_ids, [])
        self.assertEqual(verified[2].relation, "unverified")
        self.assertEqual(verified[2].score_impact, "neutral")

    def test_claim_traceability_schema_validation(self) -> None:
        with self.assertRaises(ValidationError):
            ClaimEvidenceLink(
                claim_id="X1",
                evidence_ids=[],
                relation="novel",
                score_impact="positive",
                rationale="Bad claim ID prefix.",
            )
        with self.assertRaises(ValidationError):
            ClaimTraceabilityAssessment(
                overall_novelty_score=10.5,
                overall_feasibility_score=5.0,
                executive_summary="Out of range.",
            )

    @patch("research_intelligence.agent_nodes.invoke_structured")
    def test_assess_all_llm_with_traceability_wires_combined_prompt(self, mock_invoke) -> None:
        def _dispatch(**kwargs):
            schema = kwargs["schema"]
            if schema is NoveltyAssessment:
                return NoveltyAssessment(novelty_score=7, novelty_tier="high", core_verdict="Ok.")
            if schema is FeasibilityAssessment:
                return FeasibilityAssessment(overall_feasibility="high", feasibility_score=8, estimated_compute="1 GPU")
            if schema is GapAssessment:
                return GapAssessment(gap_confidence="medium", summary="Ok.")
            if schema is ClaimTraceabilityAssessment:
                self.assertEqual(kwargs["system_prompt"], COMBINED_SYSTEM_PROMPT)
                return ClaimTraceabilityAssessment(
                    overall_novelty_score=7.5,
                    overall_feasibility_score=8.0,
                    executive_summary="Well-grounded adaptation.",
                    claim_evidence_links=[
                        ClaimEvidenceLink(
                            claim_id="U1",
                            evidence_ids=["P1", "P99"],
                            relation="incremental",
                            score_impact="positive",
                            rationale="Builds incrementally on P1.",
                        )
                    ],
                )
            raise AssertionError(f"Unexpected schema: {schema}")

        mock_invoke.side_effect = _dispatch

        result = assess_all_llm(
            "Single sentence claim.",
            self.retrieved_evidence,
            include_traceability=True,
        )
        self.assertEqual(mock_invoke.call_count, 4)
        self.assertEqual(result.traceability_summary, "Well-grounded adaptation.")
        self.assertEqual(len(result.claim_evidence_links), 1)
        self.assertEqual(result.claim_evidence_links[0].evidence_ids, ["P1"])
        self.assertEqual(len(result.input_claims), 1)
        self.assertEqual(len(result.evidence_facts), 2)

    def _make_factors(
        self,
        data_availability: str,
        compute_realism: str,
        technical_risk: str,
        evaluation_clarity: str,
        methodological_viability: str = "medium",
    ) -> list[FeasibilityFactor]:
        return [
            FeasibilityFactor(
                factor="methodological_viability",
                rating=methodological_viability,
                reasoning="r",
                mitigation="m",
            ),
            FeasibilityFactor(factor="data_availability", rating=data_availability, reasoning="r", mitigation="m"),
            FeasibilityFactor(factor="compute_realism", rating=compute_realism, reasoning="r", mitigation="m"),
            FeasibilityFactor(factor="technical_risk", rating=technical_risk, reasoning="r", mitigation="m"),
            FeasibilityFactor(factor="evaluation_clarity", rating=evaluation_clarity, reasoning="r", mitigation="m"),
        ]

    def test_reconcile_feasibility_score_inverted_risk_and_alignment(self) -> None:
        # All favorable including HIGH methodological_viability and LOW technical_risk -> 45/5 = 9 -> high
        high_case = FeasibilityAssessment(
            overall_feasibility="low",
            feasibility_score=2,
            estimated_compute="1 workstation",
            factors=self._make_factors("high", "high", "low", "high", methodological_viability="high"),
        )
        reconciled_high = _reconcile_feasibility_score(high_case)
        self.assertEqual(reconciled_high.feasibility_score, 9)
        self.assertEqual(reconciled_high.overall_feasibility, "high")

        # All unfavorable including LOW methodological_viability and HIGH technical_risk -> 15/5 = 3 -> low
        low_case = FeasibilityAssessment(
            overall_feasibility="high",
            feasibility_score=10,
            estimated_compute="cluster",
            factors=self._make_factors("low", "low", "high", "low", methodological_viability="low"),
        )
        reconciled_low = _reconcile_feasibility_score(low_case)
        self.assertEqual(reconciled_low.feasibility_score, 3)
        self.assertEqual(reconciled_low.overall_feasibility, "low")

        # Mixed -> (9+9+6+6+3)/5 = 6.6 -> 7 -> medium
        mid_case = FeasibilityAssessment(
            overall_feasibility="high",
            feasibility_score=9,
            estimated_compute="1 GPU",
            factors=self._make_factors("high", "medium", "medium", "low", methodological_viability="high"),
        )
        reconciled_mid = _reconcile_feasibility_score(mid_case)
        self.assertEqual(reconciled_mid.feasibility_score, 7)
        self.assertEqual(reconciled_mid.overall_feasibility, "medium")

        # Verify methodological_viability polarity (high=9 vs low=3)
        mv_high = _reconcile_feasibility_score(
            FeasibilityAssessment(
                overall_feasibility="medium",
                feasibility_score=5,
                estimated_compute="1 GPU",
                factors=self._make_factors("medium", "medium", "medium", "medium", methodological_viability="high"),
            )
        )
        mv_low = _reconcile_feasibility_score(
            FeasibilityAssessment(
                overall_feasibility="medium",
                feasibility_score=5,
                estimated_compute="1 GPU",
                factors=self._make_factors("medium", "medium", "medium", "medium", methodological_viability="low"),
            )
        )
        self.assertEqual(mv_high.feasibility_score, 7)
        self.assertEqual(mv_low.feasibility_score, 5)

        # Verify low risk strictly scores higher than high risk (all else equal)
        r_low_risk = _reconcile_feasibility_score(
            FeasibilityAssessment(
                overall_feasibility="medium",
                feasibility_score=5,
                estimated_compute="1 GPU",
                factors=self._make_factors("medium", "medium", "low", "medium", methodological_viability="medium"),
            )
        )
        r_high_risk = _reconcile_feasibility_score(
            FeasibilityAssessment(
                overall_feasibility="medium",
                feasibility_score=5,
                estimated_compute="1 GPU",
                factors=self._make_factors("medium", "medium", "high", "medium", methodological_viability="medium"),
            )
        )
        self.assertGreater(r_low_risk.feasibility_score, r_high_risk.feasibility_score)

    def test_reconcile_feasibility_score_preserves_insufficient_detail(self) -> None:
        vague_case = FeasibilityAssessment(
            overall_feasibility="insufficient_detail",
            feasibility_score=2,
            missing_specifications=["Concrete method", "Evaluation dataset"],
            estimated_compute="Unknown",
            factors=self._make_factors("high", "high", "low", "high"),
        )
        reconciled = _reconcile_feasibility_score(vague_case)
        self.assertEqual(reconciled.overall_feasibility, "insufficient_detail")
        self.assertEqual(reconciled.feasibility_score, 2)

    def test_build_user_prompt_adds_note_for_placeholder_with_facts(self) -> None:
        prompt_with_facts = _build_user_prompt(
            proposed_idea="Assess uploaded paper: BioLens_Journal.pdf",
            valid_paper_ids={"PAPER_001"},
            compacted_evidence=[],
            paper_facts_context="### Datasets\n- Sample set (experiments, p.4)",
        )
        self.assertIn("full technical specification lives in UPLOADED_PAPER_FACTS", prompt_with_facts)

        prompt_no_facts = _build_user_prompt(
            proposed_idea="Assess uploaded paper: BioLens_Journal.pdf",
            valid_paper_ids={"PAPER_001"},
            compacted_evidence=[],
            paper_facts_context="",
        )
        self.assertNotIn("full technical specification lives in UPLOADED_PAPER_FACTS", prompt_no_facts)

    def test_verify_supporting_spans_exact_linebreak_and_hallucination_filtering(self) -> None:
        uploaded = {
            "U1": "We evaluate our method on the public multi-\nmodal benchmark with five-fold cross-validation.",
        }
        evidence = {
            "P1": "Prior work demonstrates 92.4% accuracy on clean   validation splits,\nwithout testing domain shift.",
            "PAPER_001": "Prior work demonstrates 92.4% accuracy on clean validation splits.",
        }
        spans = [
            # Exact match across PDF hyphenated line break; LLM falsely sent verified=False
            VerbatimSpan(
                source="uploaded_pdf",
                ref_id="U1",
                page=4,
                section="experiments",
                quote="public multimodal benchmark with five-fold cross-validation",
                verified=False,
            ),
            # Exact match normalizing extra spaces & newlines
            VerbatimSpan(
                source="evidence_paper",
                ref_id="P1",
                page=6,
                section="results",
                quote="92.4% accuracy on clean validation splits, without testing domain shift.",
                verified=False,
            ),
            # Hallucinated/paraphrased quote — LLM falsely claimed verified=True -> MUST be dropped
            VerbatimSpan(
                source="evidence_paper",
                ref_id="P1",
                page=6,
                section="results",
                quote="Achieved 99% robustness under heavy domain shift.",
                verified=True,
            ),
        ]

        checked = _verify_supporting_spans(spans, uploaded_source_texts=uploaded, evidence_source_texts=evidence)
        self.assertEqual(len(checked), 2)
        self.assertTrue(all(s.verified for s in checked))
        self.assertEqual([s.ref_id for s in checked], ["U1", "P1"])

        # With drop_unverified=False, hallucinated quote is explicitly marked verified=False
        checked_keep = _verify_supporting_spans(
            spans,
            uploaded_source_texts=uploaded,
            evidence_source_texts=evidence,
            drop_unverified=False,
        )
        self.assertEqual(len(checked_keep), 3)
        self.assertFalse(checked_keep[2].verified)

    def test_verify_claim_evidence_links_verifies_and_drops_bad_spans(self) -> None:
        input_claims = [
            {
                "claim_id": "U1",
                "category": "dataset",
                "text": "Public dataset X",
                "evidence_quote": "Experiments use Public dataset X with 10,000 samples.",
            }
        ]
        evidence_facts = [
            {
                "evidence_id": "P1",
                "paper_id": "PAPER_001",
                "fact": "Evaluated on Public dataset X achieving F1=0.84.",
            }
        ]
        links = [
            ClaimEvidenceLink(
                claim_id="U1",
                evidence_ids=["P1"],
                relation="overlaps",
                score_impact="negative",
                rationale="Same dataset.",
                supporting_spans=[
                    VerbatimSpan(
                        source="uploaded_pdf",
                        ref_id="U1",
                        page=3,
                        section="experiments",
                        quote="Public dataset X with 10,000 samples",
                    ),
                    VerbatimSpan(
                        source="evidence_paper",
                        ref_id="P1",
                        page=5,
                        section="results",
                        quote="completely invented quote from memory",
                        verified=True,
                    ),
                ],
            )
        ]

        verified = verify_claim_evidence_links(links, input_claims, evidence_facts)
        # Hallucinated P1 quote is dropped, then deterministic fallback attaches a real verified P1 snippet.
        refs = [s.ref_id for s in verified[0].supporting_spans]
        self.assertEqual(refs, ["U1", "P1"])
        self.assertTrue(all(s.verified for s in verified[0].supporting_spans))
        self.assertIn("Public dataset X", verified[0].supporting_spans[1].quote)
        self.assertNotEqual(verified[0].supporting_spans[1].section.lower(), "null")

    def test_build_evidence_facts_defaults_null_openalex_section_to_abstract(self) -> None:
        facts = build_evidence_facts(
            [
                {
                    "paper_id": "W77",
                    "page": None,
                    "section": "Null",
                    "source": "openalex",
                    "title": "Sample Work",
                    "doi": "https://doi.org/10.1234/sample.2025",
                    "url": "https://openalex.org/W77",
                    "text": "Abstract text here.",
                },
                {
                    "paper_id": "PAPER_010",
                    "page": 2,
                    "section": "null",
                    "source": "chromadb",
                    "doi": "null",
                    "text": "Chunk text here.",
                },
            ]
        )
        self.assertEqual(facts[0]["section"], "abstract")
        self.assertIsNone(facts[0]["page"])
        self.assertEqual(facts[0]["doi"], "https://doi.org/10.1234/sample.2025")
        self.assertEqual(facts[0]["url"], "https://openalex.org/W77")
        self.assertEqual(facts[1]["section"], "")
        self.assertEqual(facts[1]["page"], 2)
        self.assertNotIn("doi", facts[1])

    @patch("research_intelligence.agent_nodes.invoke_structured")
    def test_assess_feasibility_attaches_fallback_span_for_empty_factors(self, mock_invoke) -> None:
        mock_invoke.return_value = FeasibilityAssessment(
            overall_feasibility="medium",
            feasibility_score=6,
            estimated_compute="1x GPU",
            factors=[
                FeasibilityFactor(
                    factor="evaluation_clarity",
                    rating="high",
                    reasoning="Uses F1 score and accuracy on labeled test splits.",
                    mitigation="Report macro-F1.",
                    supporting_spans=[],
                ),
                FeasibilityFactor(
                    factor="data_availability",
                    rating="medium",
                    reasoning="Relies on public benchmark datasets.",
                    mitigation="Cache split manifests.",
                    supporting_spans=[],
                ),
            ],
        )

        # Case 1: Uploaded PDF facts mode -> parses section + page from bullet line
        pdf_facts_ctx = (
            "### Datasets & Benchmarks\n"
            '- Public microscopy benchmark (experiments, p.4) | quote: "Evaluated on 1,200 labeled microscopy images."\n\n'
            "### Key Metrics\n"
            '- F1 score: 0.91 (results, p.7) | quote: "Achieved F1 score of 0.91 and accuracy of 94% on test splits."\n'
        )
        res_pdf = assess_feasibility_llm(
            proposed_idea="Assess uploaded paper: demo.pdf",
            retrieved_evidence=self.retrieved_evidence,
            paper_facts_context=pdf_facts_ctx,
        )
        for fac in res_pdf.factors:
            self.assertGreaterEqual(len(fac.supporting_spans), 1)
            self.assertTrue(fac.supporting_spans[0].verified)
        self.assertEqual(res_pdf.factors[0].supporting_spans[0].page, 7)
        self.assertEqual(res_pdf.factors[0].supporting_spans[0].section, "results")

        # Case 2: No PDF facts -> falls back to highest-overlap retrieved evidence chunk with page
        res_ev = assess_feasibility_llm(
            proposed_idea="Apply LoRA fine-tuning on GLUE.",
            retrieved_evidence=self.retrieved_evidence,
        )
        self.assertGreaterEqual(len(res_ev.factors[0].supporting_spans), 1)
        self.assertEqual(res_ev.factors[0].supporting_spans[0].source, "evidence_paper")
        self.assertEqual(res_ev.factors[0].supporting_spans[0].ref_id, "PAPER_001")
        self.assertEqual(res_ev.factors[0].supporting_spans[0].page, 3)
        self.assertTrue(res_ev.factors[0].supporting_spans[0].verified)

    def test_build_evidence_facts_accepts_paper_title_and_page_number(self) -> None:
        facts = build_evidence_facts(
            [
                {
                    "paper_id": "PAPER_018",
                    "paper_title": "Deep learning in agriculture: A survey",
                    "page_number": "4",
                    "source": "chromadb",
                    "doi": "https://doi.org/10.1016/j.compag.2018.02.016",
                    "text": "Survey of 40 deep learning efforts.",
                }
            ]
        )
        self.assertEqual(facts[0]["title"], "Deep learning in agriculture: A survey")
        self.assertEqual(facts[0]["page"], 4)
        self.assertEqual(facts[0]["doi"], "https://doi.org/10.1016/j.compag.2018.02.016")

    def test_verify_supporting_spans_computes_lines_and_sentence_index(self) -> None:
        pdf_page = (
            "Title header line\n"
            "Author line\n"
            "Abstract heading\n"
            "We introduce a fast method for\n"
            "robust multi-label classification.\n"
            "Experiments confirm strong gains."
        )
        oa_abstract = (
            "Deep learning has transformed imaging. "
            "Recent surveys highlight limited generalization across domains. "
            "Further benchmarks are needed."
        )
        single_line_paged = "Table 2 summarizes accuracy of 94.2% across all folds."

        spans = [
            VerbatimSpan(
                source="uploaded_pdf",
                ref_id="U1",
                page=1,
                section="abstract",
                quote="We introduce a fast method for robust multi-label classification.",
            ),
            VerbatimSpan(
                source="evidence_paper",
                ref_id="P1",
                page=None,
                section="abstract",
                quote="Recent surveys highlight limited generalization across domains.",
            ),
            VerbatimSpan(
                source="evidence_paper",
                ref_id="P2",
                page=7,
                section="results",
                quote="accuracy of 94.2% across all folds.",
            ),
        ]
        checked = _verify_supporting_spans(
            spans,
            uploaded_source_texts={"U1": pdf_page},
            evidence_source_texts={"P1": oa_abstract, "P2": single_line_paged},
            evidence_meta_map={
                "P1": {"source": "openalex", "page": None},
                "P2": {"source": "chromadb", "page": 7},
            },
        )
        self.assertEqual(len(checked), 3)
        # Multi-line PDF span -> exact Lines 4–5 on page 1
        self.assertEqual(checked[0].page, 1)
        self.assertEqual(checked[0].line_start, 4)
        self.assertEqual(checked[0].line_end, 5)
        self.assertIsNone(checked[0].sentence_index)
        # OpenAlex abstract-only -> exact Sentence 2, page stays None
        self.assertIsNone(checked[1].page)
        self.assertIsNone(checked[1].line_start)
        self.assertEqual(checked[1].sentence_index, 2)
        # Single-line paged chunk -> keeps page 7 without inventing Line 1
        self.assertEqual(checked[2].page, 7)
        self.assertIsNone(checked[2].line_start)
        self.assertIsNone(checked[2].sentence_index)

    def test_verify_claim_evidence_links_keeps_valid_p_and_downgrades_empty_supported(self) -> None:
        input_claims = [
            {"claim_id": "U1", "category": "method", "text": "Text winnowing algorithm for document fingerprinting"},
            {"claim_id": "U2", "category": "contribution", "text": "No supporting evidence returned"},
        ]
        evidence_facts = [
            {
                "evidence_id": "P3",
                "paper_id": "W999",
                "source": "openalex",
                "page": None,
                "section": "abstract",
                "fact": "Fingerprinting documents via local algorithms. Winnowing is a document fingerprinting algorithm for plagiarism detection.",
            }
        ]
        links = [
            # LLM forgot P3 in evidence_ids AND paraphrased the quote -> P3 must be promoted & kept with verified fallback!
            ClaimEvidenceLink(
                claim_id="U1",
                evidence_ids=[],
                relation="overlaps",
                score_impact="negative",
                rationale="Matches foundational winnowing work.",
                supporting_spans=[
                    VerbatimSpan(
                        source="evidence_paper",
                        ref_id="P3",
                        page=None,
                        section="abstract",
                        quote="paraphrased quote not literally in text",
                    )
                ],
            ),
            # LLM claimed 'supported' with zero linked P# -> downgrade to 'unverified'
            ClaimEvidenceLink(
                claim_id="U2",
                evidence_ids=[],
                relation="supported",
                score_impact="positive",
                rationale="Claimed without evidence.",
                supporting_spans=[],
            ),
        ]
        verified = verify_claim_evidence_links(links, input_claims, evidence_facts)
        by_cid = {v.claim_id: v for v in verified}
        self.assertEqual(by_cid["U1"].evidence_ids, ["P3"])
        self.assertEqual(by_cid["U1"].relation, "overlaps")
        p3_spans = [s for s in by_cid["U1"].supporting_spans if s.ref_id == "P3"]
        self.assertGreaterEqual(len(p3_spans), 1)
        self.assertTrue(p3_spans[0].verified)
        self.assertEqual(p3_spans[0].sentence_index, 2)

        self.assertEqual(by_cid["U2"].evidence_ids, [])
        self.assertEqual(by_cid["U2"].relation, "unverified")


if __name__ == "__main__":
    unittest.main()
