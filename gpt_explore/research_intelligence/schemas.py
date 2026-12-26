"""Strict Pydantic v2 schemas for LLM-backed novelty and feasibility assessments."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class GroundedCitation(BaseModel):
    """A citation grounded strictly in retrieved evidence."""

    model_config = ConfigDict(extra="forbid")

    paper_id: str = Field(..., min_length=1, description="Exact paper_id from RETRIEVED_EVIDENCE.")
    page: int | None = Field(
        default=None,
        description="1-based page number when available in the retrieved chunk metadata, else null.",
    )
    evidence: str = Field(
        ...,
        min_length=1,
        description="Short supporting quote or faithful factual paraphrase from that paper.",
    )
    stance: Literal["supports", "contrasts", "mentions"] = Field(
        default="mentions",
        description="Scite-style evidence stance toward the proposed idea.",
    )
    stance_reason: str = Field(
        default="",
        description="Brief rationale for the assigned stance label.",
    )


class OverlapItem(BaseModel):
    """Overlap assessment along a single research dimension."""

    model_config = ConfigDict(extra="forbid")

    dimension: Literal["problem", "method", "dataset", "evaluation"]
    severity: Literal["direct_collision", "partial_overlap", "novel_adaptation"]
    explanation: str = Field(..., min_length=1)
    citations: list[GroundedCitation] = Field(default_factory=list)


class NoveltyAssessment(BaseModel):
    """Structured output for LLM-backed novelty assessment."""

    model_config = ConfigDict(extra="forbid")

    novelty_score: int = Field(..., ge=1, le=10, description="Novelty score from 1 (low) to 10 (high).")
    novelty_tier: Literal["low", "moderate", "high"]
    core_verdict: str = Field(..., min_length=1)
    overlaps: list[OverlapItem] = Field(default_factory=list)
    differentiators: list[str] = Field(default_factory=list)
    positioning_suggestions: list[str] = Field(default_factory=list)
    unverified_claims: list[str] = Field(default_factory=list)


class VerbatimSpan(BaseModel):
    """Exact verbatim quote span pinned to an uploaded PDF or retrieved evidence paper."""

    model_config = ConfigDict(extra="forbid")

    source: Literal["uploaded_pdf", "evidence_paper"]
    ref_id: str = Field(..., min_length=1, description="Exact U#, P#, or paper_id reference.")
    page: int | None = Field(default=None, description="1-based page number when known, else null.")
    line_start: int | None = Field(
        default=None,
        description="1-based starting line number within the page/chunk when line breaks exist.",
    )
    line_end: int | None = Field(
        default=None,
        description="1-based ending line number within the page/chunk when line breaks exist.",
    )
    sentence_index: int | None = Field(
        default=None,
        description="1-based sentence index within an abstract/chunk when page numbers are unavailable.",
    )
    section: str = Field(default="", description="Section name when known.")
    quote: str = Field(..., min_length=1, description="Exact verbatim line/substring from source text.")
    verified: bool = Field(
        default=False,
        description="Set deterministically by Python substring verification (never trusted from LLM).",
    )


class FeasibilityFactor(BaseModel):
    """Assessment of a single execution feasibility factor.

    Polarity: for ``methodological_viability``, ``data_availability``, ``compute_realism``,
    and ``evaluation_clarity``, ``high`` is favorable. For ``technical_risk``, ``low`` is
    favorable (manageable risk) and ``high`` is unfavorable (severe risk).
    """

    model_config = ConfigDict(extra="forbid")

    factor: Literal[
        "methodological_viability",
        "data_availability",
        "compute_realism",
        "technical_risk",
        "evaluation_clarity",
    ]
    rating: Literal["low", "medium", "high"]
    reasoning: str = Field(..., min_length=1)
    mitigation: str = Field(..., min_length=1)
    supporting_spans: list[VerbatimSpan] = Field(
        default_factory=list,
        description="Exact verbatim quote spans supporting this factor's rating.",
    )


class FeasibilityAssessment(BaseModel):
    """Structured output for LLM-backed feasibility assessment."""

    model_config = ConfigDict(extra="forbid")

    overall_feasibility: Literal["insufficient_detail", "low", "medium", "high"]
    feasibility_score: int = Field(..., ge=1, le=10, description="Feasibility score from 1 (low) to 10 (high).")
    missing_specifications: list[str] = Field(default_factory=list)
    factors: list[FeasibilityFactor] = Field(default_factory=list)
    estimated_compute: str = Field(..., min_length=1)
    mvp_roadmap: list[str] = Field(default_factory=list)
    corpus_alignment_notes: list[GroundedCitation] = Field(default_factory=list)


class ResearchGapItem(BaseModel):
    """A grounded research gap inferred strictly from retrieved evidence."""

    model_config = ConfigDict(extra="forbid")

    gap_type: Literal[
        "recurring_limitation",
        "missing_evaluation",
        "unexplored_combination",
        "compute_or_data_gap",
        "open_future_work",
    ]
    severity: Literal["low", "medium", "high"]
    title: str = Field(..., min_length=1)
    description: str = Field(..., min_length=1)
    suggested_direction: str = Field(..., min_length=1)
    citations: list[GroundedCitation] = Field(default_factory=list)


class GapAssessment(BaseModel):
    """Structured output for LLM-backed research gap assessment."""

    model_config = ConfigDict(extra="forbid")

    gap_confidence: Literal["low", "medium", "high"]
    summary: str = Field(..., min_length=1)
    gaps: list[ResearchGapItem] = Field(default_factory=list)
    corpus_blind_spots: list[str] = Field(
        default_factory=list,
        description="Topics or areas NOT covered by retrieved evidence (avoid claiming field-wide gaps without evidence).",
    )


class ClaimEvidenceLink(BaseModel):
    """Traceable link mapping one input claim (U#) to retrieved evidence facts (P#)."""

    model_config = ConfigDict(extra="forbid")

    claim_id: str = Field(..., pattern=r"^U\d+$", description="Exact input claim ID (e.g., U1).")
    evidence_ids: list[str] = Field(
        default_factory=list,
        description="Exact retrieved evidence fact IDs (e.g., P1, P4) referenced from input.",
    )
    relation: Literal[
        "novel",
        "incremental",
        "overlaps",
        "supported",
        "contradicts",
        "unverified",
    ]
    score_impact: Literal["positive", "neutral", "negative"]
    rationale: str = Field(..., min_length=1)
    supporting_spans: list[VerbatimSpan] = Field(
        default_factory=list,
        description="Exact verbatim quote spans from U# or P# backing this link.",
    )


class ClaimTraceabilityAssessment(BaseModel):
    """Structured output schema for COMBINED_SYSTEM_PROMPT U# <-> P# traceability."""

    model_config = ConfigDict(extra="forbid")

    overall_novelty_score: float = Field(..., ge=0.0, le=10.0)
    overall_feasibility_score: float = Field(..., ge=0.0, le=10.0)
    executive_summary: str = Field(..., min_length=1)
    claim_evidence_links: list[ClaimEvidenceLink] = Field(default_factory=list)


class CombinedResearchAssessment(BaseModel):
    """Combined assessment covering novelty, feasibility, research gaps, matrix, and U#/P# traceability."""

    model_config = ConfigDict(extra="forbid")

    novelty: NoveltyAssessment
    feasibility: FeasibilityAssessment
    gaps: GapAssessment
    comparison_matrix: list[dict[str, str]] = Field(
        default_factory=list,
        description=(
            "Elicit-style paper comparison rows, each containing: "
            "paper_id, year, method, dataset, metric, limitation, overlap_level."
        ),
    )
    claim_evidence_links: list[ClaimEvidenceLink] = Field(
        default_factory=list,
        description="Auditable U# -> P# claim-to-evidence links produced by COMBINED_SYSTEM_PROMPT.",
    )
    traceability_summary: str = Field(
        default="",
        description="Executive synthesis grounded in U# and P# evidence.",
    )
    input_claims: list[dict[str, str]] = Field(
        default_factory=list,
        description="Numbered input claims (U1, U2, ...) evaluated in claim_evidence_links.",
    )
    evidence_facts: list[dict[str, Any]] = Field(
        default_factory=list,
        description="Numbered retrieved evidence facts (P1, P2, ...) tied to source paper_ids.",
    )
