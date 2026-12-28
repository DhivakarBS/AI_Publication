"""Unit tests for the deterministic zero-LLM-call Execution Plan builder."""

from __future__ import annotations

import json
import unittest
from unittest.mock import patch

from pydantic import ValidationError

from research_intelligence.execution_plan import (
    MethodologyReimplementationPlan,
    _build_reimplementation_context,
    build_deterministic_execution_plan,
    build_reimplementation_cache_key,
    generate_reimplementation_plan_llm,
)


class TestExecutionPlan(unittest.TestCase):
    def _sample_assessment(self) -> dict:
        return {
            "reference_integrity": {
                "references": [
                    {"ref_id": "R1", "page": 9, "line_start": 4, "line_end": 5, "title": "Bad Paper"},
                    {"ref_id": "R2", "page": 10, "line_start": 1, "line_end": 2, "title": "Web Doc"},
                ],
                "verdicts": [
                    {
                        "ref_id": "R1",
                        "verdict": "contaminated",
                        "reason": "retracted",
                        "retraction_details": "OpenAlex is_retracted=true",
                    },
                    {
                        "ref_id": "R2",
                        "verdict": "unverified",
                        "reason": "insufficient_metadata",
                    },
                ],
                "claim_statuses": [
                    {
                        "claim_id": "U2",
                        "worst_verdict": "contaminated",
                        "contaminated_ref_ids": ["R1"],
                    }
                ],
                "misquotations": [
                    {
                        "cited_ref_id": "R1",
                        "attributed_quote": "achieves 98.4% accuracy on clean splits",
                        "flag_type": "distorted",
                        "page": 4,
                        "line_start": 12,
                        "line_end": 12,
                        "note": "Numeric value(s) absent from matched source snippet: 98.4%.",
                    }
                ],
                "sensitivity": {
                    "delta_novelty": 3,
                    "delta_feasibility": -2,
                },
            },
            "feasibility_assessment": {
                "factors": [
                    {
                        "factor": "data_availability",
                        "rating": "low",
                        "reasoning": "Dataset access is restricted.",
                        "mitigation": "Switch to a public benchmark split.",
                        "supporting_spans": [
                            {"source": "uploaded_pdf", "ref_id": "U3", "page": 3, "line_start": 7, "section": "experiments"}
                        ],
                    },
                    {
                        "factor": "technical_risk",
                        "rating": "high",
                        "reasoning": "No fallback when retrieval fails.",
                        "mitigation": "Add conservative abstention gate.",
                        "supporting_spans": [],
                    },
                    {
                        "factor": "compute_realism",
                        "rating": "medium",
                        "reasoning": "Needs multi-GPU fine-tuning.",
                        "mitigation": "Use LoRA adapters on 1 GPU.",
                        "supporting_spans": [],
                    },
                    {
                        "factor": "methodological_viability",
                        "rating": "high",
                        "reasoning": "Solid design.",
                        "mitigation": "None.",
                        "supporting_spans": [],
                    },
                ]
            },
            "claim_evidence_links": [
                {
                    "claim_id": "U5",
                    "evidence_ids": [],
                    "relation": "unverified",
                    "score_impact": "positive",
                    "rationale": "No matched prior evidence in pool.",
                    "supporting_spans": [{"source": "uploaded_pdf", "ref_id": "U5", "page": 2, "section": "abstract"}],
                }
            ],
            "gaps": {
                "gaps": [
                    {
                        "gap_type": "missing_evaluation",
                        "severity": "high",
                        "title": "No cross-domain evaluation",
                        "description": "Tested on a single dataset only.",
                        "suggested_direction": "Add an out-of-domain benchmark baseline.",
                        "citations": [{"paper_id": "PAPER_001"}],
                    }
                ]
            },
        }

    def test_p0_captures_contaminated_ref_and_distorted_quote(self) -> None:
        plan = build_deterministic_execution_plan(self._sample_assessment())
        p0 = plan["p0_critical_integrity"]
        self.assertEqual(plan["summary"]["mode"], "deterministic_zero_llm")
        self.assertEqual(len(p0), 2)

        contam = next(i for i in p0 if i["category"] == "contaminated_reference")
        self.assertEqual(contam["priority"], "P0")
        self.assertEqual(contam["target_id"], "R1")
        self.assertIn("U2", contam["action"])
        self.assertIn("p. 9", contam["source_provenance"])
        self.assertIn("Lines 4", contam["source_provenance"])

        misq = next(i for i in p0 if i["category"] == "misquotation_distorted")
        self.assertEqual(misq["target_id"], "R1")
        self.assertIn("98.4%", misq["issue"])
        self.assertIn("p. 4", misq["source_provenance"])

    def test_p1_captures_weak_feasibility_high_risk_and_unverified_positive_claim(self) -> None:
        plan = build_deterministic_execution_plan(self._sample_assessment())
        p1 = plan["p1_feasibility_and_evidence"]
        targets = {i["target_id"] for i in p1}
        self.assertIn("data_availability", targets)
        self.assertIn("technical_risk", targets)
        self.assertIn("compute_realism", targets)
        self.assertNotIn("methodological_viability", targets)  # high positive axis excluded
        self.assertIn("U5", targets)

    def test_p2_captures_research_gaps_and_unverified_reference(self) -> None:
        plan = build_deterministic_execution_plan(self._sample_assessment())
        p2 = plan["p2_novelty_and_gaps"]
        self.assertEqual(len(p2), 2)
        cats = {i["category"] for i in p2}
        self.assertEqual(cats, {"research_gap", "unverified_reference"})
        unv = next(i for i in p2 if i["target_id"] == "R2")
        self.assertIn("DOI", unv["action"])

    def test_deterministic_identical_json_across_calls(self) -> None:
        sample = self._sample_assessment()
        first = json.dumps(build_deterministic_execution_plan(sample), sort_keys=True)
        second = json.dumps(build_deterministic_execution_plan(sample), sort_keys=True)
        self.assertEqual(first, second)

    def test_empty_or_minimal_assessment_does_not_crash(self) -> None:
        plan = build_deterministic_execution_plan({})
        self.assertEqual(
            plan["summary"],
            {
                "total_actions": 0,
                "p0_count": 0,
                "p1_count": 0,
                "p2_count": 0,
                "mode": "deterministic_zero_llm",
            },
        )
        self.assertEqual(plan["p0_critical_integrity"], [])
        self.assertEqual(plan["p1_feasibility_and_evidence"], [])
        self.assertEqual(plan["p2_novelty_and_gaps"], [])

    def _sample_reimplementation_payload(self) -> dict:
        return {
            "executive_summary": (
                "Replace retracted citation R1 with verified baselines, switch to public splits "
                "for data availability, and add out-of-domain ablations."
            ),
            "positioning_upgrade": [
                {
                    "target_claim_or_gap": "U2",
                    "current_weakness": "Relies on retracted source R1.",
                    "proposed_reframe": "Anchor contribution in verified benchmarks and ablations.",
                    "differentiate_against_refs": ["PAPER_001"],
                }
            ],
            "methodology_changes": [
                {
                    "component": "Retrieval fallback",
                    "current_approach": "No fallback when retrieval fails.",
                    "proposed_reimplementation": "Add deterministic abstention gate.",
                    "rationale": "Reduces technical risk from high to low.",
                    "targets_id": "technical_risk",
                }
            ],
            "datasets_and_baselines": [
                {
                    "item_type": "dataset",
                    "name_or_spec": "Public benchmark split",
                    "purpose": "Replaces restricted dataset.",
                    "targets_id": "data_availability",
                }
            ],
            "ablation_and_evaluation": [
                {
                    "experiment": "Cross-domain generalization test",
                    "metrics": ["F1", "Calibration error"],
                    "success_criteria": "Matches in-domain within 5%.",
                    "targets_id": "missing_evaluation",
                }
            ],
            "implementation_roadmap": [
                {
                    "phase": "Phase 1",
                    "title": "Integrity & Data Remediation",
                    "tasks": ["Remove R1", "Migrate to public split"],
                    "deliverable": "Clean bibliography and data manifest.",
                }
            ],
            "expected_impact": {
                "novelty_lift": "Clear differentiation against PAPER_001.",
                "feasibility_lift": "Resolves high technical risk and low data availability.",
                "gap_coverage": "Closes cross-domain evaluation gap.",
            },
        }

    def test_reimplementation_schema_validation_and_context_flags_contaminated(self) -> None:
        sample = self._sample_assessment()
        ctx = _build_reimplementation_context(sample)
        self.assertIn("CONTAMINATED_REFS_DO_NOT_BUILD_ON", ctx)
        self.assertIn("R1", ctx)
        self.assertIn("retracted", ctx)

        raw = self._sample_reimplementation_payload()
        validated = MethodologyReimplementationPlan.model_validate(raw)
        self.assertEqual(validated.datasets_and_baselines[0].item_type, "dataset")

        # Strict extra="forbid" and item_type Literal validation.
        bad_extra = {**raw, "unexpected_field": 123}
        with self.assertRaises(ValidationError):
            MethodologyReimplementationPlan.model_validate(bad_extra)

        bad_type = json.loads(json.dumps(raw))
        bad_type["datasets_and_baselines"][0]["item_type"] = "invalid_kind"
        with self.assertRaises(ValidationError):
            MethodologyReimplementationPlan.model_validate(bad_type)

    def test_generate_reimplementation_plan_llm_mocked_and_error_handling(self) -> None:
        sample = self._sample_assessment()
        payload = self._sample_reimplementation_payload()

        with patch("research_intelligence.llm_client.invoke_structured", return_value=payload) as mock_inv:
            out = generate_reimplementation_plan_llm(sample, provider="gemini")
        self.assertEqual(mock_inv.call_count, 1)
        self.assertEqual(out["expected_impact"]["gap_coverage"], payload["expected_impact"]["gap_coverage"])

        # Cache key stability
        k1 = build_reimplementation_cache_key(sample, report_id="ri_test_1", provider="gemini")
        k2 = build_reimplementation_cache_key(sample, report_id="ri_test_1", provider="gemini")
        self.assertEqual(k1, k2)

        # LLM failure surfaces cleanly as RuntimeError
        with patch("research_intelligence.llm_client.invoke_structured", side_effect=Exception("429 quota")):
            with self.assertRaises(RuntimeError) as ctx_err:
                generate_reimplementation_plan_llm(sample, provider="gemini")
        self.assertIn("429 quota", str(ctx_err.exception))

        # Empty assessment rejected fast
        with self.assertRaises(ValueError):
            generate_reimplementation_plan_llm({})


if __name__ == "__main__":
    unittest.main()
