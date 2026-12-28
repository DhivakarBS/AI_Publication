"""Strict Pydantic v2 schemas for Reference Integrity verification."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

IntegrityVerdict = Literal["verified", "unverified", "contaminated"]

IntegrityReason = Literal[
    "matched_doi",
    "matched_title",
    "retracted",
    "not_found",
    "metadata_mismatch",
    "api_unavailable",
    "insufficient_metadata",
]


class ParsedReference(BaseModel):
    """A single reference entry extracted from a manuscript with source provenance."""

    model_config = ConfigDict(extra="forbid")

    ref_id: str = Field(..., min_length=1, description="Sequential reference ID (e.g., R1).")
    raw_text: str = Field(..., min_length=1, description="Normalized raw reference entry text.")
    page: int | None = Field(default=None, ge=1, description="1-based PDF page where the entry starts.")
    line_start: int | None = Field(default=None, ge=1, description="1-based starting line on the page.")
    line_end: int | None = Field(default=None, ge=1, description="1-based ending line on the page.")
    doi: str = Field(default="", description="Normalized bare DOI (e.g., 10.1145/3457607) when present.")
    arxiv_id: str = Field(default="", description="Normalized arXiv identifier when present.")
    title: str = Field(default="", description="Best-effort parsed title string.")
    authors: list[str] = Field(default_factory=list, description="Extracted author names or surnames.")
    year: int | None = Field(default=None, ge=1800, le=2100, description="4-digit publication year when present.")


class ReferenceCheckResult(BaseModel):
    """Deterministic verification verdict for one parsed reference."""

    model_config = ConfigDict(extra="forbid")

    ref_id: str = Field(..., min_length=1)
    verdict: IntegrityVerdict
    reason: IntegrityReason
    matched_source: Literal["crossref", "openalex", ""] = ""
    matched_doi: str = ""
    matched_title: str = ""
    matched_year: int | None = None
    matched_url: str = ""
    title_similarity: float | None = Field(default=None, ge=0.0, le=1.0)
    author_overlap: float | None = Field(default=None, ge=0.0, le=1.0)
    year_delta: int | None = None
    is_retracted: bool = False
    retraction_details: str = ""
    abstract: str = Field(
        default="",
        description="Matched source abstract (when available) preserved for downstream quote checks.",
    )
    checked_from_cache: bool = False
    notes: list[str] = Field(default_factory=list)


class ClaimRefStatus(BaseModel):
    """Per-reference integrity status attached to a single U# claim."""

    model_config = ConfigDict(extra="forbid")

    ref_id: str = Field(..., min_length=1, description="Linked R# or P# identifier.")
    resolved_ref_id: str = Field(
        default="",
        description="Resolved R# identifier when mapped from a P# evidence ID.",
    )
    verdict: IntegrityVerdict
    reason: str = Field(..., min_length=1)
    matched_doi: str = ""
    is_retracted: bool = False
    note: str = ""


class ClaimIntegrityResult(BaseModel):
    """Propagated worst-case integrity verdict for one U# claim."""

    model_config = ConfigDict(extra="forbid")

    claim_id: str = Field(..., min_length=1)
    linked_ref_ids: list[str] = Field(default_factory=list)
    worst_verdict: IntegrityVerdict
    reasons: list[str] = Field(default_factory=list)
    verified_ref_ids: list[str] = Field(default_factory=list)
    unverified_ref_ids: list[str] = Field(default_factory=list)
    contaminated_ref_ids: list[str] = Field(default_factory=list)
    breakdown: list[ClaimRefStatus] = Field(default_factory=list)


FeasibilityAxisName = Literal[
    "methodological_viability",
    "data_availability",
    "compute_realism",
    "technical_risk",
    "evaluation_clarity",
]

RatingLevel = Literal["low", "medium", "high"]


class AxisSensitivity(BaseModel):
    """Counterfactual shift for one of the 5 feasibility axes."""

    model_config = ConfigDict(extra="forbid")

    factor: FeasibilityAxisName
    all_rating: RatingLevel
    clean_rating: RatingLevel
    all_points: int = Field(..., ge=1, le=10)
    clean_points: int = Field(..., ge=1, le=10)
    delta_points: int
    total_spans: int = Field(..., ge=0)
    removed_spans: int = Field(..., ge=0)
    remaining_spans: int = Field(..., ge=0)
    inverted_polarity: bool = False


class ScoreSnapshot(BaseModel):
    """Novelty and 5-axis feasibility snapshot for an evidence pool."""

    model_config = ConfigDict(extra="forbid")

    novelty_score: int = Field(..., ge=1, le=10)
    novelty_tier: Literal["low", "moderate", "high"]
    feasibility_score: int = Field(..., ge=1, le=10)
    overall_feasibility: Literal["insufficient_detail", "low", "medium", "high"]
    active_overlap_citations: int = Field(..., ge=0)
    active_supporting_spans: int = Field(..., ge=0)


class SensitivityDelta(BaseModel):
    """Zero-LLM-call deterministic counterfactual comparing all vs. clean-only evidence."""

    model_config = ConfigDict(extra="forbid")

    scoring_method: Literal["deterministic_sensitivity_bound"] = "deterministic_sensitivity_bound"
    exclude_unverified: bool = False
    removed_ref_ids: list[str] = Field(default_factory=list)
    removed_claim_ids: list[str] = Field(default_factory=list)
    all_evidence: ScoreSnapshot
    clean_only: ScoreSnapshot
    delta_novelty: int
    delta_feasibility: int
    axis_shifts: list[AxisSensitivity] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


MisquotationFlagType = Literal[
    "exact",
    "minor_paraphrase",
    "distorted",
    "unmatched",
    "source_text_unavailable",
]


class MisquotationFlag(BaseModel):
    """Deterministic quote-vs-source comparison result for one attributed quote."""

    model_config = ConfigDict(extra="forbid")

    cited_ref_id: str = Field(..., min_length=1)
    attributed_quote: str = Field(..., min_length=1)
    best_source_snippet: str = ""
    similarity_score: float | None = Field(default=None, ge=0.0, le=1.0)
    token_containment: float | None = Field(default=None, ge=0.0, le=1.0)
    flag_type: MisquotationFlagType
    page: int | None = Field(default=None, ge=1)
    line_start: int | None = Field(default=None, ge=1)
    line_end: int | None = Field(default=None, ge=1)
    note: str = ""


class ReferenceAuditReport(BaseModel):
    """Combined Reference Integrity audit payload returned by /references endpoints."""

    model_config = ConfigDict(extra="forbid")

    summary: dict[str, int] = Field(default_factory=dict)
    references: list[ParsedReference] = Field(default_factory=list)
    verdicts: list[ReferenceCheckResult] = Field(default_factory=list)
    claim_statuses: list[ClaimIntegrityResult] = Field(default_factory=list)
    claim_summary: dict[str, int] = Field(default_factory=dict)
    misquotations: list[MisquotationFlag] = Field(default_factory=list)
    misquotation_summary: dict[str, int] = Field(default_factory=dict)
    sensitivity: SensitivityDelta | None = None




