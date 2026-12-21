"""Unit tests for LLM-backed research intelligence nodes, client, and schemas."""

from __future__ import annotations

import unittest
from unittest.mock import patch

from pydantic import ValidationError

from research_intelligence.agent_nodes import (
    _compact_evidence,
    assess_all_llm,
    assess_feasibility_llm,
    assess_gaps_llm,
    assess_novelty_llm,
)
from research_intelligence.llm_client import get_llm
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
    def test_assess_all_llm_single_call_and_filters_all_sections(self, mock_invoke) -> None:
        mock_invoke.return_value = CombinedResearchAssessment(
            novelty=NoveltyAssessment(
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
            ),
            feasibility=FeasibilityAssessment(
                overall_feasibility="medium",
                feasibility_score=6,
                estimated_compute="1x RTX 4090 for ~4h",
                corpus_alignment_notes=[
                    GroundedCitation(paper_id="W1234567890", page=None, evidence="Survey context."),
                    GroundedCitation(paper_id="GHOST_FEA", page=4, evidence="Fake."),
                ],
            ),
            gaps=GapAssessment(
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
            ),
        )

        result = assess_all_llm(
            proposed_idea="Apply QLoRA to legal clause classification.",
            retrieved_evidence=self.retrieved_evidence,
        )

        # Must be EXACTLY one LLM call for all three assessments combined.
        self.assertEqual(mock_invoke.call_count, 1)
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


if __name__ == "__main__":
    unittest.main()
