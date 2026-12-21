"""Unit tests for gpt_explore/research_intelligence/claims.py."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from research_intelligence import (
    analyze_research,
    analyze_saved_jsons,
    assess_feasibility,
    assess_novelty,
    build_research_report,
    compare_normalized_claims,
    identify_research_gaps,
    load_facts_json,
    normalize_claim_record,
    normalize_claims_from_facts,
)


class TestResearchIntelligenceClaims(unittest.TestCase):
    def test_valid_records_preserve_exact_provenance(self):
        facts = {
            "contributions": [
                {
                    "statement": "This paper proposes a lightweight detector.",
                    "evidence": "This paper proposes a lightweight detector.",
                    "page": 2,
                    "section": "introduction",
                }
            ],
            "limitations": [
                {
                    "statement": "The method struggles with low-light scenes.",
                    "evidence": "The method struggles with low-light scenes.",
                    "page": 7,
                    "section": "limitations",
                }
            ],
        }

        result = normalize_claims_from_facts(facts)

        self.assertEqual(result["future_work"], [])
        self.assertEqual(len(result["contributions"]), 1)
        self.assertEqual(len(result["limitations"]), 1)
        self.assertEqual(
            result["contributions"][0],
            {
                "claim_type": "contribution",
                "statement": "This paper proposes a lightweight detector.",
                "evidence": "This paper proposes a lightweight detector.",
                "page": 2,
                "section": "introduction",
            },
        )
        self.assertEqual(
            result["limitations"][0],
            {
                "claim_type": "limitation",
                "statement": "The method struggles with low-light scenes.",
                "evidence": "The method struggles with low-light scenes.",
                "page": 7,
                "section": "limitations",
            },
        )

    def test_empty_inputs(self):
        self.assertEqual(
            normalize_claims_from_facts(None),
            {"contributions": [], "limitations": [], "future_work": []},
        )
        self.assertEqual(
            normalize_claims_from_facts({}),
            {"contributions": [], "limitations": [], "future_work": []},
        )
        self.assertEqual(
            normalize_claims_from_facts({"contributions": [], "limitations": []}),
            {"contributions": [], "limitations": [], "future_work": []},
        )

    def test_missing_evidence_raises(self):
        for bad_evidence in (None, "", "   "):
            with self.subTest(evidence=bad_evidence):
                with self.assertRaises(ValueError):
                    normalize_claim_record(
                        {
                            "statement": "A valid statement.",
                            "evidence": bad_evidence,
                            "page": 1,
                            "section": "abstract",
                        },
                        "contribution",
                    )

    def test_missing_statement_raises(self):
        with self.assertRaises(ValueError):
            normalize_claim_record(
                {
                    "statement": "",
                    "evidence": "Some evidence sentence.",
                    "page": 1,
                    "section": "abstract",
                },
                "limitation",
            )

    def test_invalid_page_numbers_raise(self):
        for bad_page in (0, -3, "2", 1.5, True):
            with self.subTest(page=bad_page):
                with self.assertRaises(ValueError):
                    normalize_claim_record(
                        {
                            "statement": "A valid statement.",
                            "evidence": "A valid evidence sentence.",
                            "page": bad_page,
                            "section": "results",
                        },
                        "limitation",
                    )

    def test_none_page_and_missing_section_handled(self):
        record = normalize_claim_record(
            {
                "statement": "A valid statement.",
                "evidence": "A valid evidence sentence.",
                "page": None,
                "section": None,
            },
            "contribution",
        )
        self.assertIsNone(record["page"])
        self.assertEqual(record["section"], "unknown")

    def test_invalid_types_and_claim_type_raise(self):
        with self.assertRaises(TypeError):
            normalize_claims_from_facts(["not", "a", "dict"])
        with self.assertRaises(TypeError):
            normalize_claims_from_facts({"contributions": "not-a-list"})
        with self.assertRaises(TypeError):
            normalize_claim_record("not-a-dict", "contribution")
        with self.assertRaises(ValueError):
            normalize_claim_record(
                {"statement": "s", "evidence": "e", "page": 1, "section": "a"},
                "future_work",
            )


class TestResearchIntelligenceComparison(unittest.TestCase):
    def test_groups_recurring_limitations_and_preserves_provenance(self):
        papers = {
            "PAPER_001": {
                "limitations": [
                    {
                        "claim_type": "limitation",
                        "statement": "High computational cost limits real-time deployment on edge devices.",
                        "evidence": "High computational cost limits real-time deployment on edge devices.",
                        "page": 6,
                        "section": "limitations",
                    }
                ],
                "future_work": [],
            },
            "PAPER_002": {
                "limitations": [
                    {
                        "claim_type": "limitation",
                        "statement": "Computational cost remains high for real-time edge devices.",
                        "evidence": "Computational cost remains high for real-time edge devices.",
                        "page": 8,
                        "section": "conclusion",
                    }
                ],
                "future_work": [],
            },
            "PAPER_003": {
                "limitations": [
                    {
                        "claim_type": "limitation",
                        "statement": "Dataset lacks nighttime thermal imagery samples.",
                        "evidence": "Dataset lacks nighttime thermal imagery samples.",
                        "page": 5,
                        "section": "discussion",
                    }
                ],
                "future_work": [],
            },
        }

        result = compare_normalized_claims(papers)

        self.assertEqual(result["paper_count"], 3)
        self.assertEqual(len(result["recurring_limitations"]), 1)
        recurring = result["recurring_limitations"][0]
        self.assertEqual(recurring["paper_count"], 2)
        self.assertEqual(recurring["supporting_papers"], ["PAPER_001", "PAPER_002"])
        self.assertTrue(recurring["is_recurring"])
        self.assertEqual(recurring["status"], "candidate_recurring_theme")
        self.assertNotIn("confirmed", recurring["status"])
        self.assertIn("not confirmed research gaps", result["caveat"].lower())

        items_by_paper = {item["paper_id"]: item for item in recurring["items"]}
        self.assertEqual(items_by_paper["PAPER_001"]["page"], 6)
        self.assertEqual(items_by_paper["PAPER_001"]["section"], "limitations")
        self.assertEqual(items_by_paper["PAPER_002"]["page"], 8)
        self.assertEqual(items_by_paper["PAPER_002"]["section"], "conclusion")
        self.assertEqual(
            items_by_paper["PAPER_001"]["evidence"],
            "High computational cost limits real-time deployment on edge devices.",
        )

    def test_groups_recurring_future_work_themes(self):
        papers = {
            "PAPER_010": {
                "limitations": [],
                "future_work": [
                    {
                        "claim_type": "future_work",
                        "statement": "Explore transformer quantization for mobile inference.",
                        "evidence": "Explore transformer quantization for mobile inference.",
                        "page": 9,
                        "section": "conclusion",
                    }
                ],
            },
            "PAPER_011": {
                "limitations": [],
                "future_work": [
                    {
                        "claim_type": "future_work",
                        "statement": "Investigate quantization of transformer models for mobile inference.",
                        "evidence": "Investigate quantization of transformer models for mobile inference.",
                        "page": 11,
                        "section": "limitations",
                    }
                ],
            },
        }

        result = compare_normalized_claims(papers)

        self.assertEqual(len(result["recurring_future_work"]), 1)
        fw_theme = result["recurring_future_work"][0]
        self.assertEqual(fw_theme["paper_count"], 2)
        self.assertEqual(fw_theme["status"], "candidate_recurring_theme")
        self.assertEqual(fw_theme["supporting_papers"], ["PAPER_010", "PAPER_011"])

    def test_same_paper_duplicates_are_not_recurring(self):
        papers = {
            "PAPER_001": {
                "limitations": [
                    {
                        "claim_type": "limitation",
                        "statement": "Small annotated dataset restricts generalization.",
                        "evidence": "Small annotated dataset restricts generalization.",
                        "page": 4,
                        "section": "limitations",
                    },
                    {
                        "claim_type": "limitation",
                        "statement": "Small annotated dataset restricts cross-domain generalization.",
                        "evidence": "Small annotated dataset restricts cross-domain generalization.",
                        "page": 7,
                        "section": "conclusion",
                    },
                ],
                "future_work": [],
            }
        }

        result = compare_normalized_claims(papers)

        self.assertEqual(len(result["limitation_themes"]), 1)
        self.assertEqual(result["limitation_themes"][0]["paper_count"], 1)
        self.assertFalse(result["limitation_themes"][0]["is_recurring"])
        self.assertEqual(result["limitation_themes"][0]["status"], "single_paper_observation")
        self.assertEqual(result["recurring_limitations"], [])

    def test_empty_and_invalid_inputs(self):
        empty = compare_normalized_claims({})
        self.assertEqual(empty["papers_compared"], [])
        self.assertEqual(empty["recurring_limitations"], [])
        self.assertEqual(empty["recurring_future_work"], [])

        with self.assertRaises(TypeError):
            compare_normalized_claims(["bad"])
        with self.assertRaises(ValueError):
            compare_normalized_claims({}, similarity_threshold=0.0)
        with self.assertRaises(ValueError):
            compare_normalized_claims({}, min_papers=1)
        with self.assertRaises(ValueError):
            compare_normalized_claims({"PAPER_001": {"limitations": [{"statement": "s", "evidence": "", "page": 1, "section": "a"}]}})


class TestResearchIntelligenceGaps(unittest.TestCase):
    def _assert_gap_schema(self, gap):
        required = {
            "gap_id", "description", "gap_type",
            "supporting_papers", "evidence", "confidence", "caveat",
        }
        self.assertTrue(required.issubset(gap.keys()))
        self.assertTrue(gap["evidence"])
        self.assertTrue(gap["supporting_papers"])
        self.assertIn("not", gap["caveat"].lower())

    def test_recurring_limitation_and_future_work_gaps(self):
        papers = {
            "PAPER_001": {
                "limitations": [{
                    "claim_type": "limitation",
                    "statement": "High computational cost prevents real-time edge deployment.",
                    "evidence": "High computational cost prevents real-time edge deployment.",
                    "page": 6,
                    "section": "limitations",
                }],
                "future_work": [{
                    "claim_type": "future_work",
                    "statement": "Apply model quantization for mobile deployment.",
                    "evidence": "Apply model quantization for mobile deployment.",
                    "page": 8,
                    "section": "conclusion",
                }],
            },
            "PAPER_002": {
                "limitations": [{
                    "claim_type": "limitation",
                    "statement": "Computational cost prevents real-time deployment on edge devices.",
                    "evidence": "Computational cost prevents real-time deployment on edge devices.",
                    "page": 7,
                    "section": "discussion",
                }],
                "future_work": [{
                    "claim_type": "future_work",
                    "statement": "Explore quantization of the model for mobile deployment.",
                    "evidence": "Explore quantization of the model for mobile deployment.",
                    "page": 9,
                    "section": "conclusion",
                }],
            },
        }
        comp = compare_normalized_claims(papers)
        result = identify_research_gaps(comp, papers_claims=papers)

        types = [g["gap_type"] for g in result["gaps"]]
        self.assertIn("recurring_limitation", types)
        self.assertIn("future_work_theme", types)
        for gap in result["gaps"]:
            self._assert_gap_schema(gap)
            self.assertEqual(gap["confidence"], "medium")
            self.assertIn("not a confirmed", gap["caveat"].lower()) if gap["gap_type"] == "recurring_limitation" else None

    def test_isolated_single_paper_limitation_not_emitted_as_gap(self):
        papers = {
            "PAPER_001": {
                "limitations": [{
                    "claim_type": "limitation",
                    "statement": "Camera lens glare degrades frames.",
                    "evidence": "Camera lens glare degrades frames.",
                    "page": 5,
                    "section": "limitations",
                }],
                "future_work": [],
            }
        }
        comp = compare_normalized_claims(papers)
        result = identify_research_gaps(comp, papers_claims=papers)
        self.assertEqual(result["gaps"], [])

    def test_unsupported_evidence_is_ignored(self):
        fake_comp = {
            "recurring_limitations": [{
                "shared_keywords": ["cost"],
                "items": [
                    {"paper_id": "PAPER_001", "statement": "s1", "evidence": "", "page": 1, "section": "limitations"},
                    {"paper_id": "PAPER_002", "statement": "s2", "evidence": "   ", "page": 2, "section": "limitations"},
                ],
            }],
            "recurring_future_work": [],
        }
        result = identify_research_gaps(fake_comp)
        self.assertEqual(result["gaps"], [])

    def test_insufficient_evaluation_and_contradiction_gaps(self):
        papers_claims = {
            "PAPER_003": {
                "contributions": [{
                    "claim_type": "contribution",
                    "statement": "Our model enables real-time object detection with high accuracy.",
                    "evidence": "Our model enables real-time object detection with high accuracy.",
                    "page": 2,
                    "section": "introduction",
                }],
                "limitations": [{
                    "claim_type": "limitation",
                    "statement": "The object detection model fails to achieve real-time speed on CPU.",
                    "evidence": "The object detection model fails to achieve real-time speed on CPU.",
                    "page": 7,
                    "section": "limitations",
                }],
                "future_work": [],
            }
        }
        papers_facts = {
            "PAPER_003": {
                "metrics_and_results": [{
                    "status": "ambiguous",
                    "raw_text": "detection performance with 91.3 Index Terms",
                    "explanation": "No explicit metric name or unit.",
                    "page": 6,
                    "section": "results",
                }]
            }
        }
        result = identify_research_gaps(compare_normalized_claims({}), papers_claims=papers_claims, papers_facts=papers_facts)
        by_type = {g["gap_type"]: g for g in result["gaps"]}
        self.assertIn("insufficient_evaluation", by_type)
        self.assertIn("claim_evidence_contradiction", by_type)
        self._assert_gap_schema(by_type["insufficient_evaluation"])
        self._assert_gap_schema(by_type["claim_evidence_contradiction"])
        self.assertEqual(by_type["insufficient_evaluation"]["confidence"], "low")
        self.assertEqual(by_type["claim_evidence_contradiction"]["confidence"], "low")

    def test_empty_inputs(self):
        result = identify_research_gaps(compare_normalized_claims({}))
        self.assertEqual(result["gaps"], [])
        self.assertEqual(result["summary"]["total_gaps"], 0)
        with self.assertRaises(TypeError):
            identify_research_gaps("not-a-dict")

    def test_survey_paper_not_flagged_as_insufficient_evaluation(self):
        papers_claims = {
            "PAPER_SURVEY": {
                "contributions": [{
                    "claim_type": "contribution",
                    "statement": "This paper presents a survey of DRL approaches for cyber security.",
                    "evidence": "This paper presents a survey of DRL approaches for cyber security.",
                    "page": 1,
                    "section": "unknown",
                }],
                "limitations": [],
                "future_work": [],
            }
        }
        papers_facts = {"PAPER_SURVEY": {"metrics_and_results": []}}
        result = identify_research_gaps(
            compare_normalized_claims({}),
            papers_claims=papers_claims,
            papers_facts=papers_facts,
        )
        self.assertEqual(result["gaps"], [])


class TestResearchIntelligenceNovelty(unittest.TestCase):
    def test_high_overlap_detected(self):
        claims = {
            "PAPER_001": {
                "contributions": [{
                    "claim_type": "contribution",
                    "statement": "YOLOv8n object detection on edge devices with transfer learning.",
                    "evidence": "YOLOv8n object detection on edge devices with transfer learning.",
                    "page": 2,
                    "section": "introduction",
                }],
                "limitations": [],
                "future_work": [],
            }
        }
        facts = {
            "PAPER_001": {
                "algorithms": [{"name": "YOLO", "variant": "YOLOv8n"}],
                "techniques_and_architectures": [{"name": "transfer learning"}],
            }
        }
        comp = {
            "recurring_limitations": [{
                "theme_id": "THEME_001",
                "representative_statement": "High latency on edge devices.",
                "shared_keywords": ["edge", "devices", "latency"],
            }],
            "recurring_future_work": [],
        }

        result = assess_novelty(
            "YOLOv8n object detection on edge devices using transfer learning",
            papers_claims=claims,
            papers_facts=facts,
            comparison_result=comp,
        )

        self.assertEqual(result["status"], "high_overlap_detected")
        self.assertEqual(result["confidence"], "medium")
        self.assertGreaterEqual(result["similarity_signals"]["overall_overlap_score"], 0.5)
        self.assertEqual(result["matching_papers"][0]["paper_id"], "PAPER_001")
        self.assertIn("YOLOv8n", result["matching_papers"][0]["matched_methods"])
        self.assertIn("transfer learning", result["matching_papers"][0]["matched_techniques"])
        self.assertTrue(any("absolute novelty" in c.lower() for c in result["caveats"]))

    def test_low_overlap_in_corpus(self):
        claims = {
            "PAPER_001": {
                "contributions": [{
                    "claim_type": "contribution",
                    "statement": "Random forest classification for credit card fraud records.",
                    "evidence": "Random forest classification for credit card fraud records.",
                    "page": 3,
                    "section": "methodology",
                }],
                "limitations": [],
                "future_work": [],
            }
        }
        facts = {
            "PAPER_001": {
                "algorithms": [{"name": "Random Forest", "variant": None}],
                "techniques_and_architectures": [],
            }
        }
        result = assess_novelty(
            "Quantum graph attention for protein folding simulations",
            papers_claims=claims,
            papers_facts=facts,
            comparison_result={},
        )

        self.assertEqual(result["status"], "low_overlap_in_corpus")
        self.assertEqual(result["confidence"], "low")
        self.assertEqual(result["matching_papers"], [])
        self.assertIn("quantum", result["distinguishing_aspects"])
        self.assertTrue(any("not evidence of originality" in c.lower() for c in result["caveats"]))
        self.assertTrue(any("absolute novelty" in c.lower() for c in result["caveats"]))

    def test_missing_evidence_returns_inconclusive(self):
        result = assess_novelty(
            "Adaptive federated pruning for autonomous drones",
            papers_claims={},
            papers_facts={},
            comparison_result={},
        )
        self.assertEqual(result["status"], "inconclusive")
        self.assertEqual(result["confidence"], "inconclusive")
        self.assertEqual(result["matching_papers"], [])
        self.assertEqual(result["potential_novelty_indicators"], [])

    def test_empty_and_invalid_inputs(self):
        empty = assess_novelty("   ", papers_claims={}, papers_facts={}, comparison_result={})
        self.assertEqual(empty["status"], "inconclusive")
        self.assertEqual(empty["confidence"], "inconclusive")

        with self.assertRaises(TypeError):
            assess_novelty(123)
        with self.assertRaises(TypeError):
            assess_novelty("idea", papers_claims=["bad"])

    def test_q_learning_does_not_falsely_match_machine_learning(self):
        facts = {
            "PAPER_081": {
                "algorithms": [{"name": "Q-learning"}],
                "techniques_and_architectures": [],
            }
        }
        result = assess_novelty("Improving machine learning performance", papers_facts=facts)
        self.assertEqual(result["matching_papers"], [])
        self.assertEqual(result["status"], "low_overlap_in_corpus")


class TestResearchIntelligenceFeasibility(unittest.TestCase):
    def test_high_feasibility_with_complete_evidence(self):
        facts = {
            "PAPER_001": {
                "datasets": [{"name": "CIFAR-10", "description": "Standard benchmark dataset: CIFAR-10", "evidence": "evaluated on CIFAR-10", "page": 4, "section": "experiments"}],
                "experimental_setup": {
                    "hardware": [{"name": "Raspberry Pi", "detail": "Raspberry Pi 4", "evidence": "deployed on Raspberry Pi 4", "page": 5, "section": "experiments"}],
                    "software_and_frameworks": [{"name": "PyTorch", "evidence": "implemented in PyTorch", "page": 5, "section": "experiments"}],
                    "hyperparameters": [{"name": "epochs", "value": "50"}],
                },
                "metrics_and_results": [
                    {"metric_name": "accuracy", "status": "confirmed", "raw_text": "92.1% accuracy", "page": 6, "section": "results"},
                    {"metric_name": "f1-score", "status": "confirmed", "raw_text": "0.91 f1-score", "page": 6, "section": "results"},
                ],
                "algorithms": [{"name": "MobileNet"}],
            }
        }
        claims = {
            "PAPER_001": {"contributions": [{"statement": "s1", "evidence": "e1", "page": 1, "section": "intro"}], "limitations": [], "future_work": []},
            "PAPER_002": {"contributions": [{"statement": "s2", "evidence": "e2", "page": 1, "section": "intro"}], "limitations": [], "future_work": []},
        }
        comp = {"recurring_limitations": [{"theme_id": "THEME_001"}], "recurring_future_work": []}

        result = assess_feasibility("MobileNet image classification on edge", papers_facts=facts, papers_claims=claims, comparison_result=comp)
        self.assertEqual(result["overall_feasibility"], "high")
        self.assertEqual(result["unknowns"], [])
        self.assertEqual(result["factors"]["dataset_availability"]["status"], "high")
        self.assertEqual(result["factors"]["computational_requirements"]["status"], "high")
        self.assertEqual(result["factors"]["evaluation_readiness"]["status"], "high")

    def test_medium_feasibility_with_partial_evidence(self):
        facts = {
            "PAPER_001": {
                "datasets": [{"name": "custom plant images", "description": "Custom dataset: custom plant images", "evidence": "dataset of custom plant images", "page": 3, "section": "dataset"}],
                "experimental_setup": {
                    "hardware": [{"name": "GPU", "detail": "RTX 3090", "evidence": "trained on RTX 3090", "page": 4, "section": "experiments"}],
                    "software_and_frameworks": [{"name": "PyTorch", "evidence": "using PyTorch", "page": 4, "section": "experiments"}],
                    "hyperparameters": [],
                },
                "metrics_and_results": [{"metric_name": "accuracy", "status": "confirmed", "raw_text": "88% accuracy", "page": 5, "section": "results"}],
                "algorithms": [],
            }
        }
        result = assess_feasibility("Plant disease classification", papers_facts=facts, papers_claims={})
        self.assertEqual(result["overall_feasibility"], "medium")
        self.assertIn("supporting_research_evidence", result["unknowns"])
        self.assertEqual(result["factors"]["supporting_research_evidence"]["status"], "unknown")

    def test_low_feasibility_high_compute_and_missing_config(self):
        facts = {
            "PAPER_001": {
                "datasets": [],
                "experimental_setup": {
                    "hardware": [{"name": "GPU", "detail": "A100 cluster", "evidence": "trained on an A100 cluster", "page": 4, "section": "experiments"}],
                    "software_and_frameworks": [],
                    "hyperparameters": [],
                },
                "metrics_and_results": [{"status": "ambiguous", "raw_text": "achieved 91.3", "page": 6, "section": "results"}],
                "algorithms": [{"name": "LLaMA"}],
            }
        }
        claims = {
            "PAPER_001": {
                "contributions": [],
                "limitations": [{"statement": "High computational cost limits replication.", "evidence": "High computational cost limits replication.", "page": 8, "section": "limitations"}],
                "future_work": [],
            }
        }
        result = assess_feasibility("Pretrain a large LLM", papers_facts=facts, papers_claims=claims)
        self.assertEqual(result["overall_feasibility"], "low")
        self.assertEqual(result["factors"]["computational_requirements"]["status"], "low")
        self.assertEqual(result["factors"]["dataset_availability"]["status"], "unknown")
        self.assertNotIn("unavailable", result["factors"]["dataset_availability"]["status"])

    def test_missing_evidence_and_empty_idea_return_inconclusive(self):
        r1 = assess_feasibility("New idea", papers_facts={}, papers_claims={}, comparison_result={})
        self.assertEqual(r1["overall_feasibility"], "inconclusive")
        self.assertEqual(len(r1["unknowns"]), 5)
        self.assertTrue(any("not assumed unavailable" in c.lower() for c in r1["caveats"]))

        r2 = assess_feasibility("   ", papers_facts={}, papers_claims={})
        self.assertEqual(r2["overall_feasibility"], "inconclusive")

        with self.assertRaises(TypeError):
            assess_feasibility(None)

    def test_generic_platform_kaggle_is_not_rated_high_dataset_availability(self):
        facts = {
            "PAPER_013": {
                "datasets": [{"name": "Kaggle", "description": "Standard benchmark dataset: Kaggle", "evidence": "from Kaggle", "page": 4, "section": "dataset"}],
            }
        }
        result = assess_feasibility("Tabular classification", papers_facts=facts)
        self.assertEqual(result["factors"]["dataset_availability"]["status"], "medium")

    def test_idea_text_constraints_override_corpus_defaults(self):
        facts = {
            "PAPER_033": {
                "datasets": [{"name": "NSL-KDD", "description": "Standard benchmark dataset: NSL-KDD", "evidence": "evaluated on NSL-KDD", "page": 4, "section": "experiments"}],
                "experimental_setup": {
                    "hardware": [{"name": "GPU", "detail": "RTX 3090", "evidence": "RTX 3090", "page": 4, "section": "experiments"}],
                    "software_and_frameworks": [{"name": "TensorFlow", "evidence": "TensorFlow", "page": 4, "section": "experiments"}],
                    "hyperparameters": [{"name": "epochs", "value": "50"}],
                },
                "metrics_and_results": [
                    {"metric_name": "accuracy", "status": "confirmed", "raw_text": "95% accuracy", "page": 5, "section": "results"},
                    {"metric_name": "f1-score", "status": "confirmed", "raw_text": "0.94 f1-score", "page": 5, "section": "results"},
                ],
                "algorithms": [{"name": "RL"}],
            }
        }
        r_gpu = assess_feasibility(
            "Large-scale deep reinforcement learning using distributed GPU clusters.",
            papers_facts=facts,
        )
        self.assertEqual(r_gpu["factors"]["computational_requirements"]["status"], "low")
        self.assertNotEqual(r_gpu["overall_feasibility"], "high")

        r_vague = assess_feasibility(
            "A new AI-based prediction system without a specified dataset or method.",
            papers_facts=facts,
        )
        self.assertEqual(r_vague["overall_feasibility"], "inconclusive")
        self.assertIn("dataset_availability", r_vague["unknowns"])
        self.assertIn("implementation_complexity", r_vague["unknowns"])


class TestResearchIntelligencePipeline(unittest.TestCase):
    def setUp(self):
        self.papers_claims = {
            "PAPER_001": {
                "contributions": [{
                    "statement": "This paper proposes YOLOv8n detection on edge devices.",
                    "evidence": "This paper proposes YOLOv8n detection on edge devices.",
                    "page": 2,
                    "section": "introduction",
                }],
                "limitations": [{
                    "statement": "High computational cost limits real-time edge deployment.",
                    "evidence": "High computational cost limits real-time edge deployment.",
                    "page": 6,
                    "section": "limitations",
                }],
                "future_work": [{
                    "statement": "Explore model quantization for mobile edge inference.",
                    "evidence": "Explore model quantization for mobile edge inference.",
                    "page": 8,
                    "section": "conclusion",
                }],
            },
            "PAPER_002": {
                "contributions": [{
                    "statement": "This paper presents a lightweight detector using transfer learning.",
                    "evidence": "This paper presents a lightweight detector using transfer learning.",
                    "page": 2,
                    "section": "introduction",
                }],
                "limitations": [{
                    "statement": "Computational cost limits real-time deployment on edge devices.",
                    "evidence": "Computational cost limits real-time deployment on edge devices.",
                    "page": 7,
                    "section": "discussion",
                }],
                "future_work": [{
                    "statement": "Investigate quantization of the model for mobile edge inference.",
                    "evidence": "Investigate quantization of the model for mobile edge inference.",
                    "page": 9,
                    "section": "conclusion",
                }],
            },
            "PAPER_003": {
                "contributions": [{
                    "statement": "We introduce a synthetic dataset benchmark for object detection.",
                    "evidence": "We introduce a synthetic dataset benchmark for object detection.",
                    "page": 3,
                    "section": "methodology",
                }],
                "limitations": [{
                    "statement": "Limited evaluation on nighttime thermal imagery.",
                    "evidence": "Limited evaluation on nighttime thermal imagery.",
                    "page": 7,
                    "section": "limitations",
                }],
                "future_work": [],
            },
        }
        self.papers_facts = {
            "PAPER_001": {
                "algorithms": [{"name": "YOLO", "variant": "YOLOv8n"}],
                "techniques_and_architectures": [{"name": "transfer learning"}],
                "datasets": [{"name": "COCO", "description": "Standard benchmark dataset: COCO", "evidence": "evaluated on COCO", "page": 4, "section": "experiments"}],
                "experimental_setup": {
                    "hardware": [{"name": "Raspberry Pi", "detail": "Raspberry Pi 4", "evidence": "tested on Raspberry Pi 4", "page": 5, "section": "experiments"}],
                    "software_and_frameworks": [{"name": "PyTorch", "evidence": "built with PyTorch", "page": 5, "section": "experiments"}],
                    "hyperparameters": [{"name": "epochs", "value": "100"}],
                },
                "metrics_and_results": [
                    {"metric_name": "map@0.5", "status": "confirmed", "raw_text": "0.87 mAP@0.5", "page": 6, "section": "results"},
                    {"metric_name": "precision", "status": "confirmed", "raw_text": "91.2% precision", "page": 6, "section": "results"},
                ],
            },
            "PAPER_002": {
                "algorithms": [{"name": "MobileNet"}],
                "techniques_and_architectures": [{"name": "transfer learning"}],
            },
            "PAPER_003": {
                "algorithms": [{"name": "ResNet"}],
                "metrics_and_results": [],
            },
        }

    def test_pipeline_without_proposed_idea(self):
        result = analyze_research(self.papers_claims, papers_facts=self.papers_facts)

        self.assertEqual(result["papers_analyzed"], ["PAPER_001", "PAPER_002", "PAPER_003"])
        self.assertEqual(result["paper_count"], 3)
        self.assertIsNone(result["proposed_idea"])
        self.assertIsNone(result["novelty"])
        self.assertIsNone(result["feasibility"])
        self.assertEqual(len(result["comparison"]["recurring_limitations"]), 1)
        self.assertEqual(len(result["comparison"]["recurring_future_work"]), 1)
        gap_types = {g["gap_type"] for g in result["research_gaps"]["gaps"]}
        self.assertIn("recurring_limitation", gap_types)
        self.assertIn("future_work_theme", gap_types)
        self.assertIn("insufficient_evaluation", gap_types)

    def test_pipeline_with_proposed_idea(self):
        idea = "YOLOv8n quantization with transfer learning for real-time edge devices"
        result = analyze_research(self.papers_claims, papers_facts=self.papers_facts, proposed_idea=idea)

        self.assertEqual(result["proposed_idea"], idea)
        self.assertIsNotNone(result["novelty"])
        self.assertIsNotNone(result["feasibility"])
        self.assertIn(result["novelty"]["status"], {
            "high_overlap_detected", "moderate_overlap_detected", "low_overlap_in_corpus", "inconclusive"
        })
        self.assertEqual(result["feasibility"]["overall_feasibility"], "high")
        self.assertEqual(
            result["normalized_claims"]["PAPER_001"]["contributions"][0]["page"], 2
        )
        self.assertEqual(
            result["normalized_claims"]["PAPER_001"]["limitations"][0]["section"], "limitations"
        )

    def test_pipeline_invalid_inputs(self):
        with self.assertRaises(TypeError):
            analyze_research(["bad"])
        with self.assertRaises(TypeError):
            analyze_research({}, papers_facts=["bad"])
        with self.assertRaises(TypeError):
            analyze_research({}, proposed_idea=42)


class TestResearchIntelligenceReportBuilder(unittest.TestCase):
    def test_complete_pipeline_report_contains_all_sections_and_provenance(self):
        papers_claims = {
            "PAPER_001": {
                "contributions": [{
                    "statement": "This paper proposes YOLOv8n detection on edge devices.",
                    "evidence": "This paper proposes YOLOv8n detection on edge devices.",
                    "page": 2,
                    "section": "introduction",
                }],
                "limitations": [{
                    "statement": "High computational cost limits real-time edge deployment.",
                    "evidence": "High computational cost limits real-time edge deployment.",
                    "page": 6,
                    "section": "limitations",
                }],
                "future_work": [{
                    "statement": "Explore model quantization for mobile edge inference.",
                    "evidence": "Explore model quantization for mobile edge inference.",
                    "page": 8,
                    "section": "conclusion",
                }],
            },
            "PAPER_002": {
                "contributions": [],
                "limitations": [{
                    "statement": "Computational cost limits real-time deployment on edge devices.",
                    "evidence": "Computational cost limits real-time deployment on edge devices.",
                    "page": 7,
                    "section": "discussion",
                }],
                "future_work": [{
                    "statement": "Investigate quantization of the model for mobile edge inference.",
                    "evidence": "Investigate quantization of the model for mobile edge inference.",
                    "page": 9,
                    "section": "conclusion",
                }],
            },
        }
        papers_facts = {
            "PAPER_001": {
                "algorithms": [{"name": "YOLO", "variant": "YOLOv8n"}],
                "datasets": [{"name": "COCO", "description": "Standard benchmark dataset: COCO", "evidence": "evaluated on COCO", "page": 4, "section": "experiments"}],
                "experimental_setup": {
                    "hardware": [{"name": "Raspberry Pi", "detail": "Raspberry Pi 4", "evidence": "tested on Raspberry Pi 4", "page": 5, "section": "experiments"}],
                    "software_and_frameworks": [{"name": "PyTorch", "evidence": "built with PyTorch", "page": 5, "section": "experiments"}],
                    "hyperparameters": [{"name": "epochs", "value": "50"}],
                },
                "metrics_and_results": [
                    {"metric_name": "map@0.5", "status": "confirmed", "raw_text": "0.87 mAP@0.5", "page": 6, "section": "results"},
                    {"metric_name": "precision", "status": "confirmed", "raw_text": "91.2% precision", "page": 6, "section": "results"},
                ],
            }
        }
        pipeline_res = analyze_research(
            papers_claims,
            papers_facts=papers_facts,
            proposed_idea="YOLOv8n quantization for real-time edge devices",
        )
        md = build_research_report(pipeline_res)

        for section in (
            "## 1. Research Landscape",
            "## 2. Cross-Paper Limitation & Future-Work Themes",
            "## 3. Potential Research Gaps (Candidate Signals)",
            "## 4. Novelty Assessment",
            "## 5. Feasibility Assessment",
            "## 6. Caveats & Suggested Research Directions",
        ):
            self.assertIn(section, md)
        self.assertIn("Candidate recurring theme (not a confirmed gap)", md)
        self.assertIn("PAPER_001", md)
        self.assertIn("p.6", md)
        self.assertIn("limitations", md)
        self.assertIn("High computational cost limits real-time edge deployment.", md)
        self.assertIn("absolute novelty", md.lower())

    def test_partial_and_empty_pipeline_report(self):
        md_partial = build_research_report({"papers_analyzed": ["PAPER_001"]})
        self.assertIn("Not evaluated (no proposed idea provided).", md_partial)
        self.assertIn("No candidate research gaps identified", md_partial)
        self.assertIn("None detected in supplied evidence.", md_partial)

        with self.assertRaises(TypeError):
            build_research_report("not-a-dict")


class TestResearchIntelligenceAdapter(unittest.TestCase):
    def test_load_raw_and_wrapped_json_formats(self):
        raw_facts = {
            "contributions": [{
                "statement": "This paper proposes a compact detector.",
                "evidence": "This paper proposes a compact detector.",
                "page": 2,
                "section": "introduction",
            }],
            "limitations": [],
        }
        wrapped_payload = {"input_file": "PAPER_002.pdf", "new_paper_facts": raw_facts}

        with tempfile.TemporaryDirectory() as tmp:
            raw_path = Path(tmp) / "raw.json"
            wrapped_path = Path(tmp) / "wrapped.json"
            raw_path.write_text(json.dumps(raw_facts), encoding="utf-8")
            wrapped_path.write_text(json.dumps(wrapped_payload), encoding="utf-8")

            self.assertEqual(load_facts_json(raw_path), raw_facts)
            self.assertEqual(load_facts_json(str(wrapped_path)), raw_facts)

    def test_invalid_inputs_raise_clear_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad_json = Path(tmp) / "bad.json"
            bad_json.write_text("{not valid json", encoding="utf-8")
            list_json = Path(tmp) / "list.json"
            list_json.write_text("[]", encoding="utf-8")
            bad_wrapped = Path(tmp) / "bad_wrapped.json"
            bad_wrapped.write_text(json.dumps({"new_paper_facts": "not-a-dict"}), encoding="utf-8")

            with self.assertRaises(TypeError):
                load_facts_json(123)
            with self.assertRaises(FileNotFoundError):
                load_facts_json(Path(tmp) / "missing.json")
            with self.assertRaises(ValueError):
                load_facts_json(bad_json)
            with self.assertRaises(TypeError):
                load_facts_json(list_json)
            with self.assertRaises(ValueError):
                load_facts_json(bad_wrapped)
            with self.assertRaises(TypeError):
                analyze_saved_jsons(["bad"])
            with self.assertRaises(ValueError):
                analyze_saved_jsons({"": raw_path if False else bad_json})

    def test_analyze_saved_jsons_end_to_end_with_report_and_provenance(self):
        p1 = {
            "contributions": [],
            "limitations": [{
                "statement": "High computational cost limits real-time edge deployment.",
                "evidence": "High computational cost limits real-time edge deployment.",
                "page": 6,
                "section": "limitations",
            }],
            "algorithms": [{"name": "YOLO", "variant": "YOLOv8n"}],
            "datasets": [{"name": "COCO", "description": "Standard benchmark dataset: COCO", "evidence": "evaluated on COCO", "page": 4, "section": "experiments"}],
        }
        p2 = {
            "new_paper_facts": {
                "contributions": [],
                "limitations": [{
                    "statement": "Computational cost limits real-time deployment on edge devices.",
                    "evidence": "Computational cost limits real-time deployment on edge devices.",
                    "page": 7,
                    "section": "discussion",
                }],
            }
        }

        with tempfile.TemporaryDirectory() as tmp:
            path1 = Path(tmp) / "p1.json"
            path2 = Path(tmp) / "p2.json"
            path1.write_text(json.dumps(p1), encoding="utf-8")
            path2.write_text(json.dumps(p2), encoding="utf-8")

            result = analyze_saved_jsons(
                {"PAPER_001": path1, "PAPER_002": path2},
                proposed_idea="YOLOv8n for real-time edge deployment",
            )

        self.assertEqual(result["papers_analyzed"], ["PAPER_001", "PAPER_002"])
        self.assertEqual(result["normalized_claims"]["PAPER_001"]["limitations"][0]["page"], 6)
        self.assertEqual(result["normalized_claims"]["PAPER_002"]["limitations"][0]["section"], "discussion")
        self.assertEqual(len(result["comparison"]["recurring_limitations"]), 1)
        self.assertIn("# Research Intelligence Report", result["markdown_report"])
        self.assertIn("PAPER_001", result["markdown_report"])
        self.assertIn("PAPER_002", result["markdown_report"])
        self.assertIn("p.6", result["markdown_report"])
        self.assertIn("p.7", result["markdown_report"])


if __name__ == "__main__":
    unittest.main()
