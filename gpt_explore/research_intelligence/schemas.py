"""Strict Pydantic v2 schemas for LLM-backed novelty and feasibility assessments."""

from __future__ import annotations

from typing import Literal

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


class FeasibilityFactor(BaseModel):
    """Assessment of a single execution feasibility factor."""

    model_config = ConfigDict(extra="forbid")

    factor: Literal["data_availability", "compute_realism", "technical_risk", "evaluation_clarity"]
    rating: Literal["low", "medium", "high"]
    reasoning: str = Field(..., min_length=1)
    mitigation: str = Field(..., min_length=1)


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


class CombinedResearchAssessment(BaseModel):
    """Single-call combined assessment covering novelty, feasibility, research gaps, and comparison matrix."""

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
