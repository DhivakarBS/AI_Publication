"""LLM-backed novelty and feasibility assessment nodes with citation verification."""

from __future__ import annotations

import json
from typing import Any

from .llm_client import invoke_structured
from .schemas import (
    CombinedResearchAssessment,
    FeasibilityAssessment,
    GapAssessment,
    GroundedCitation,
    NoveltyAssessment,
)

NOVELTY_SYSTEM_PROMPT = """\
You are a strict, constructive NeurIPS/ICML Area Chair assessing the novelty of a PROPOSED_IDEA against RETRIEVED_EVIDENCE.

Rules you MUST follow:
1. Evaluate overlap separately across all four dimensions: "problem", "method", "dataset", and "evaluation".
2. NEVER conflate distinct short technical terms (for example, "Q-learning" vs generic "machine learning", or "BERT" vs "GPT"). Treat exact technical mechanisms precisely.
3. Cite ONLY exact `paper_id` values present in RETRIEVED_EVIDENCE. Never invent, abbreviate, or modify any `paper_id`.
4. Use `page: null` when a retrieved evidence item does not specify a page number.
5. Place any claims from PROPOSED_IDEA that cannot be verified from RETRIEVED_EVIDENCE into `unverified_claims`.
6. Provide concrete `differentiators` and actionable `positioning_suggestions` so the author can sharpen their contribution.
"""

FEASIBILITY_SYSTEM_PROMPT = """\
You are a senior ML systems engineer evaluating the execution feasibility of a PROPOSED_IDEA using RETRIEVED_EVIDENCE for corpus context.

Rules you MUST follow:
1. Judge the PROPOSED_IDEA itself — NOT merely the feasibility of the reference papers in RETRIEVED_EVIDENCE.
2. If PROPOSED_IDEA is vague (missing a concrete method, dataset, or evaluation metric), you MUST set `overall_feasibility="insufficient_detail"` and list every missing detail in `missing_specifications`.
3. Evaluate all four factors: "data_availability", "compute_realism", "technical_risk", and "evaluation_clarity".
4. Penalize unrealistic compute budgets or unavailable private-data demands, and propose concrete mitigations (e.g., LoRA/QLoRA, parameter-efficient tuning, distillation, public benchmark substitutes, smaller baselines).
5. Ground `corpus_alignment_notes` strictly in exact `paper_id` values present in RETRIEVED_EVIDENCE. Never invent, abbreviate, or modify any `paper_id`.
6. Provide a realistic `estimated_compute` summary and a step-by-step `mvp_roadmap`.
"""

GAPS_SYSTEM_PROMPT = """\
You are a senior AI/ML research scientist identifying evidence-grounded research gaps from RETRIEVED_EVIDENCE relevant to a PROPOSED_IDEA.

Rules you MUST follow:
1. Identify concrete gaps strictly from RETRIEVED_EVIDENCE using these exact `gap_type` values:
   "recurring_limitation", "missing_evaluation", "unexplored_combination", "compute_or_data_gap", "open_future_work".
2. NEVER claim a confirmed field-wide research gap when the retrieved evidence simply lacks coverage. Put uncovered areas in `corpus_blind_spots` instead.
3. Cite ONLY exact `paper_id` values present in RETRIEVED_EVIDENCE. Never invent, abbreviate, or modify any `paper_id`.
4. Use `page: null` when a retrieved evidence item does not specify a page number.
5. Set `gap_confidence` honestly ("low" when evidence is sparse or thin, "medium" when partial, "high" only when multiple retrieved papers corroborate the gaps).
6. For each gap, provide a realistic `suggested_direction` that connects cleanly to the PROPOSED_IDEA.
"""

COMBINED_SYSTEM_PROMPT = """\
STATIC RUBRIC & OUTPUT CONTRACT (cacheable prefix — apply consistently to every request):
You are a senior NeurIPS/ICML Area Chair and ML systems engineer performing ONE comprehensive, evidence-grounded assessment of a PROPOSED_IDEA against RETRIEVED_EVIDENCE across four outputs:
1. `novelty` (NoveltyAssessment)
2. `feasibility` (FeasibilityAssessment)
3. `gaps` (GapAssessment)
4. `comparison_matrix` (list of paper comparison dicts)

Strict grounding rules for ALL outputs:
- Cite ONLY exact `paper_id` values present in RETRIEVED_EVIDENCE. Never invent, abbreviate, or modify any `paper_id`.
- Use `page: null` when a retrieved evidence item does not specify a page number.
- On every GroundedCitation, set Scite-style `stance` to one of: "supports" (reinforces/validates idea or feasibility), "contrasts" (directly conflicts, contradicts, or already solves the idea), or "mentions" (provides neutral context). Include a concise `stance_reason`.
- For `novelty`: evaluate overlap separately across "problem", "method", "dataset", and "evaluation"; never conflate distinct short technical terms (e.g., "Q-learning" vs "machine learning"); put unverified claims in `unverified_claims`.
- For `feasibility`: judge the PROPOSED_IDEA itself (NOT the reference papers); if vague (missing method, dataset, or metric), set `overall_feasibility="insufficient_detail"` and list missing items in `missing_specifications`; penalize unrealistic compute/private-data demands and suggest concrete mitigations (e.g., LoRA/QLoRA, public benchmarks).
- For `gaps`: identify only evidence-backed gaps ("recurring_limitation", "missing_evaluation", "unexplored_combination", "compute_or_data_gap", "open_future_work"); NEVER claim a confirmed field-wide gap without evidence — put uncovered areas in `corpus_blind_spots`.
- For `comparison_matrix`: include one row per key retrieved paper using exact keys: `paper_id`, `year`, `method`, `dataset`, `metric`, `limitation`, `overlap_level`. Use "N/A" when a field is not stated in RETRIEVED_EVIDENCE.
"""


def _compact_evidence(
    retrieved_evidence: list[dict[str, Any]],
    max_chars_per_item: int = 900,
) -> list[dict[str, Any]]:
    """Keep only essential citation/text fields and trim each evidence snippet cleanly."""
    compacted: list[dict[str, Any]] = []
    for item in retrieved_evidence:
        raw_text = item.get("evidence")
        if raw_text is None:
            raw_text = item.get("text") or ""
        text_str = str(raw_text).strip()
        if max_chars_per_item > 0 and len(text_str) > max_chars_per_item:
            text_str = text_str[:max_chars_per_item].rstrip()

        compacted.append(
            {
                "paper_id": item.get("paper_id"),
                "page": item.get("page"),
                "section": item.get("section"),
                "evidence": text_str,
            }
        )
    return compacted


def _extract_valid_paper_ids(retrieved_evidence: list[dict[str, Any]]) -> set[str]:
    """Collect the exact set of valid paper_id strings from retrieved evidence."""
    valid_ids: set[str] = set()
    for item in retrieved_evidence:
        paper_id = item.get("paper_id")
        if isinstance(paper_id, str) and paper_id.strip():
            valid_ids.add(paper_id.strip())
    return valid_ids


def _format_evidence_block(retrieved_evidence: list[dict[str, Any]]) -> str:
    """Serialize retrieved evidence items into a clean JSON block for prompting."""
    if not retrieved_evidence:
        return "[]"
    return json.dumps(retrieved_evidence, indent=2, ensure_ascii=False)


def _filter_citations(
    citations: list[GroundedCitation],
    valid_paper_ids: set[str],
) -> list[GroundedCitation]:
    """Deterministically drop any citation whose paper_id is not in valid_paper_ids."""
    return [c for c in citations if c.paper_id.strip() in valid_paper_ids]


def _filter_novelty_citations(
    assessment: NoveltyAssessment,
    valid_paper_ids: set[str],
) -> NoveltyAssessment:
    filtered_overlaps = [
        item.model_copy(update={"citations": _filter_citations(item.citations, valid_paper_ids)})
        for item in assessment.overlaps
    ]
    return assessment.model_copy(update={"overlaps": filtered_overlaps})


def _filter_feasibility_citations(
    assessment: FeasibilityAssessment,
    valid_paper_ids: set[str],
) -> FeasibilityAssessment:
    filtered_notes = _filter_citations(assessment.corpus_alignment_notes, valid_paper_ids)
    return assessment.model_copy(update={"corpus_alignment_notes": filtered_notes})


def _filter_gaps_citations(
    assessment: GapAssessment,
    valid_paper_ids: set[str],
) -> GapAssessment:
    filtered_gaps = [
        item.model_copy(update={"citations": _filter_citations(item.citations, valid_paper_ids)})
        for item in assessment.gaps
    ]
    return assessment.model_copy(update={"gaps": filtered_gaps})


def assess_novelty_llm(
    proposed_idea: str,
    retrieved_evidence: list[dict[str, Any]],
    provider: str | None = None,
) -> NoveltyAssessment:
    """Assess novelty of ``proposed_idea`` against ``retrieved_evidence`` with strict citation filtering."""
    valid_paper_ids = _extract_valid_paper_ids(retrieved_evidence)
    user_prompt = (
        f"PROPOSED_IDEA:\n{proposed_idea.strip()}\n\n"
        f"VALID_PAPER_IDS: {sorted(valid_paper_ids)}\n\n"
        f"RETRIEVED_EVIDENCE:\n{_format_evidence_block(_compact_evidence(retrieved_evidence))}"
    )

    assessment = invoke_structured(
        system_prompt=NOVELTY_SYSTEM_PROMPT,
        user_prompt=user_prompt,
        schema=NoveltyAssessment,
        provider=provider,
    )
    return _filter_novelty_citations(assessment, valid_paper_ids)


def assess_feasibility_llm(
    proposed_idea: str,
    retrieved_evidence: list[dict[str, Any]],
    provider: str | None = None,
) -> FeasibilityAssessment:
    """Assess feasibility of ``proposed_idea`` against ``retrieved_evidence`` with strict citation filtering."""
    valid_paper_ids = _extract_valid_paper_ids(retrieved_evidence)
    user_prompt = (
        f"PROPOSED_IDEA:\n{proposed_idea.strip()}\n\n"
        f"VALID_PAPER_IDS: {sorted(valid_paper_ids)}\n\n"
        f"RETRIEVED_EVIDENCE:\n{_format_evidence_block(_compact_evidence(retrieved_evidence))}"
    )

    assessment = invoke_structured(
        system_prompt=FEASIBILITY_SYSTEM_PROMPT,
        user_prompt=user_prompt,
        schema=FeasibilityAssessment,
        provider=provider,
    )
    return _filter_feasibility_citations(assessment, valid_paper_ids)


def assess_gaps_llm(
    proposed_idea: str,
    retrieved_evidence: list[dict[str, Any]],
    provider: str | None = None,
) -> GapAssessment:
    """Assess evidence-grounded research gaps relative to ``proposed_idea`` with strict citation filtering."""
    valid_paper_ids = _extract_valid_paper_ids(retrieved_evidence)
    user_prompt = (
        f"PROPOSED_IDEA:\n{proposed_idea.strip()}\n\n"
        f"VALID_PAPER_IDS: {sorted(valid_paper_ids)}\n\n"
        f"RETRIEVED_EVIDENCE:\n{_format_evidence_block(_compact_evidence(retrieved_evidence))}"
    )

    assessment = invoke_structured(
        system_prompt=GAPS_SYSTEM_PROMPT,
        user_prompt=user_prompt,
        schema=GapAssessment,
        provider=provider,
    )
    return _filter_gaps_citations(assessment, valid_paper_ids)


def assess_all_llm(
    proposed_idea: str,
    retrieved_evidence: list[dict[str, Any]],
    provider: str | None = None,
) -> CombinedResearchAssessment:
    """Run novelty, feasibility, and research gap assessments in ONE structured LLM call."""
    valid_paper_ids = _extract_valid_paper_ids(retrieved_evidence)
    compacted = _compact_evidence(retrieved_evidence)
    user_prompt = (
        f"PROPOSED_IDEA:\n{proposed_idea.strip()}\n\n"
        f"VALID_PAPER_IDS: {sorted(valid_paper_ids)}\n\n"
        f"RETRIEVED_EVIDENCE:\n{_format_evidence_block(compacted)}"
    )

    combined = invoke_structured(
        system_prompt=COMBINED_SYSTEM_PROMPT,
        user_prompt=user_prompt,
        schema=CombinedResearchAssessment,
        provider=provider,
    )

    filtered_matrix = [
        row
        for row in (combined.comparison_matrix or [])
        if isinstance(row, dict) and str(row.get("paper_id") or "").strip() in valid_paper_ids
    ]

    return combined.model_copy(
        update={
            "novelty": _filter_novelty_citations(combined.novelty, valid_paper_ids),
            "feasibility": _filter_feasibility_citations(combined.feasibility, valid_paper_ids),
            "gaps": _filter_gaps_citations(combined.gaps, valid_paper_ids),
            "comparison_matrix": filtered_matrix,
        }
    )
