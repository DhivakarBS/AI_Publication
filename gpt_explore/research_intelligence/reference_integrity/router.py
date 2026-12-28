"""Standalone FastAPI router for Reference Integrity endpoints (Step 5)."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
from typing import Any

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, ConfigDict, Field

from .cache import ReferenceCache
from .extractor import extract_references_from_pdf, extract_references_from_text
from .misquotation import detect_misquotations, summarize_misquotations
from .propagation import propagate_claim_integrity, summarize_claim_integrity
from .schemas import (
    ClaimIntegrityResult,
    ReferenceAuditReport,
    ReferenceCheckResult,
    SensitivityDelta,
)
from .sensitivity import compute_evidence_sensitivity
from .verifier import verify_references

router = APIRouter(prefix="/references", tags=["Reference Integrity"])

_DEFAULT_CACHE = ReferenceCache()


class AuditTextRequest(BaseModel):
    """Request body for POST /references/audit-text."""

    model_config = ConfigDict(extra="forbid")

    text: str = Field(..., min_length=1, description="Raw reference list text.")
    page: int | None = Field(default=None, ge=1, description="Optional starting page number.")
    require_heading: bool = Field(
        default=False,
        description="When true, only parse entries following a References/Bibliography heading.",
    )
    use_cache: bool = Field(default=True, description="Reuse cached Crossref/OpenAlex lookups.")
    exclude_unverified: bool = Field(
        default=False,
        description="Exclude unverified references alongside contaminated ones in sensitivity scoring.",
    )
    claim_links: list[dict[str, Any]] | None = Field(
        default=None,
        description="Optional U# claim links for claim-level status propagation.",
    )
    evidence_facts: list[dict[str, Any]] | None = Field(default=None)
    evidence_to_ref_map: dict[str, str] | None = Field(default=None)
    attributed_quotes: list[dict[str, Any]] | None = Field(
        default=None,
        description="Optional attributed manuscript quotes for misquotation detection.",
    )
    source_texts_by_ref: dict[str, str] | None = Field(default=None)
    assessment: dict[str, Any] | None = Field(
        default=None,
        description="Optional existing assessment payload for zero-LLM-call sensitivity scoring.",
    )


class SensitivityRequest(BaseModel):
    """Request body for POST /references/sensitivity."""

    model_config = ConfigDict(extra="forbid")

    assessment: dict[str, Any] = Field(
        ...,
        description="Existing cached assessment payload (novelty_assessment, feasibility_assessment, etc.).",
    )
    verdicts: list[ReferenceCheckResult] = Field(
        default_factory=list,
        description="Reference verification verdicts produced by /references/audit-*.",
    )
    claim_statuses: list[ClaimIntegrityResult] | None = Field(default=None)
    evidence_facts: list[dict[str, Any]] | None = Field(default=None)
    evidence_to_ref_map: dict[str, str] | None = Field(default=None)
    exclude_unverified: bool = Field(default=False)


def _summarize_verdicts(verdicts: list[ReferenceCheckResult]) -> dict[str, int]:
    counts = {"total": len(verdicts), "verified": 0, "unverified": 0, "contaminated": 0}
    for v in verdicts:
        counts[v.verdict] = counts.get(v.verdict, 0) + 1
    return counts


def _parse_optional_json(raw: str | None, field_name: str, expected_type: type) -> Any:
    if raw is None or not raw.strip():
        return None
    try:
        parsed = json.loads(raw)
    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid JSON in form field '{field_name}': {exc}",
        ) from exc
    if not isinstance(parsed, expected_type):
        raise HTTPException(
            status_code=400,
            detail=f"Form field '{field_name}' must be a JSON {expected_type.__name__}.",
        )
    return parsed


def _build_report(
    refs: list[Any],
    verdicts: list[ReferenceCheckResult],
    *,
    claim_links: list[dict[str, Any]] | None = None,
    evidence_facts: list[dict[str, Any]] | None = None,
    evidence_to_ref_map: dict[str, str] | None = None,
    attributed_quotes: list[dict[str, Any]] | None = None,
    source_texts_by_ref: dict[str, str] | None = None,
    assessment: dict[str, Any] | None = None,
    exclude_unverified: bool = False,
) -> ReferenceAuditReport:
    claim_statuses: list[ClaimIntegrityResult] = []
    claim_summary: dict[str, int] = {}
    if claim_links:
        claim_statuses = propagate_claim_integrity(
            claim_links,
            verdicts,
            evidence_facts=evidence_facts,
            evidence_to_ref_map=evidence_to_ref_map,
        )
        claim_summary = summarize_claim_integrity(claim_statuses)

    misquotations = []
    misquotation_summary: dict[str, int] = {}
    if attributed_quotes:
        misquotations = detect_misquotations(
            attributed_quotes,
            ref_results=verdicts,
            source_texts_by_ref=source_texts_by_ref,
        )
        misquotation_summary = summarize_misquotations(misquotations)

    sensitivity: SensitivityDelta | None = None
    if assessment is not None:
        sensitivity = compute_evidence_sensitivity(
            assessment,
            verdicts,
            claim_integrity=claim_statuses or None,
            evidence_facts=evidence_facts,
            evidence_to_ref_map=evidence_to_ref_map,
            exclude_unverified=exclude_unverified,
        )

    return ReferenceAuditReport(
        summary=_summarize_verdicts(verdicts),
        references=refs,
        verdicts=verdicts,
        claim_statuses=claim_statuses,
        claim_summary=claim_summary,
        misquotations=misquotations,
        misquotation_summary=misquotation_summary,
        sensitivity=sensitivity,
    )


def _collect_attributed_quotes(assessment: dict[str, Any]) -> list[dict[str, Any]]:
    """Gather cited external evidence quotes from claim_evidence_links for misquotation checks."""
    quotes: list[dict[str, Any]] = []
    for link in assessment.get("claim_evidence_links") or []:
        if not isinstance(link, dict):
            continue
        for sp in link.get("supporting_spans") or []:
            if not isinstance(sp, dict):
                continue
            if str(sp.get("source") or "").strip().lower() != "evidence_paper":
                continue
            ref_id = str(sp.get("ref_id") or "").strip()
            quote_text = str(sp.get("quote") or "").strip()
            if ref_id and quote_text:
                quotes.append(
                    {
                        "cited_ref_id": ref_id,
                        "quote": quote_text,
                        "page": sp.get("page"),
                        "line_start": sp.get("line_start"),
                        "line_end": sp.get("line_end"),
                    }
                )
    return quotes


def audit_pdf_with_assessment(
    pdf_path: str | Path,
    assessment: dict[str, Any],
    *,
    use_cache: bool = True,
    exclude_unverified: bool = False,
) -> ReferenceAuditReport:
    """Run deterministic extractor -> verifier -> propagation -> misquotation -> sensitivity.

    Zero LLM calls. Safe against corrupt/empty PDFs (returns an empty valid report).
    """
    try:
        refs = extract_references_from_pdf(pdf_path, use_llm_fallback=False)
    except Exception:
        refs = []

    verdicts = verify_references(
        refs,
        cache=_DEFAULT_CACHE if use_cache else None,
        use_cache=use_cache,
    ) if refs else []

    claim_links = list(assessment.get("claim_evidence_links") or []) or None
    evidence_facts = list(assessment.get("evidence_facts") or []) or None
    attributed_quotes = _collect_attributed_quotes(assessment) or None

    return _build_report(
        refs,
        verdicts,
        claim_links=claim_links,
        evidence_facts=evidence_facts,
        attributed_quotes=attributed_quotes,
        assessment=assessment,
        exclude_unverified=exclude_unverified,
    )


@router.post("/audit-text", response_model=ReferenceAuditReport)
def audit_text(request: AuditTextRequest) -> ReferenceAuditReport:
    """Parse and verify references supplied as plain text."""
    text = request.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Field 'text' must be non-empty.")

    refs = extract_references_from_text(
        text,
        page=request.page,
        require_heading=request.require_heading,
    )
    verdicts = verify_references(
        refs,
        cache=_DEFAULT_CACHE if request.use_cache else None,
        use_cache=request.use_cache,
    )
    return _build_report(
        refs,
        verdicts,
        claim_links=request.claim_links,
        evidence_facts=request.evidence_facts,
        evidence_to_ref_map=request.evidence_to_ref_map,
        attributed_quotes=request.attributed_quotes,
        source_texts_by_ref=request.source_texts_by_ref,
        assessment=request.assessment,
        exclude_unverified=request.exclude_unverified,
    )


@router.post("/audit-pdf", response_model=ReferenceAuditReport)
async def audit_pdf(
    file: UploadFile = File(..., description="Research paper PDF file."),
    use_llm_fallback: bool = Form(False, description="Allow optional LLM fallback for malformed references."),
    exclude_unverified: bool = Form(False, description="Exclude unverified references in sensitivity scoring."),
    use_cache: bool = Form(True, description="Reuse cached Crossref/OpenAlex lookups."),
    claim_links_json: str | None = Form(None, description="Optional JSON list of U# claim links."),
    attributed_quotes_json: str | None = Form(None, description="Optional JSON list of attributed quotes."),
    assessment_json: str | None = Form(None, description="Optional JSON assessment object for sensitivity delta."),
) -> ReferenceAuditReport:
    """Extract and verify references from an uploaded PDF with page/line provenance."""
    filename = (file.filename or "").strip()
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Uploaded file must be a PDF (.pdf).")

    claim_links = _parse_optional_json(claim_links_json, "claim_links_json", list)
    attributed_quotes = _parse_optional_json(attributed_quotes_json, "attributed_quotes_json", list)
    assessment = _parse_optional_json(assessment_json, "assessment_json", dict)

    content = await file.read()
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
            tmp_file.write(content)
            tmp_path = Path(tmp_file.name)

        refs = extract_references_from_pdf(tmp_path, use_llm_fallback=use_llm_fallback)
        verdicts = verify_references(
            refs,
            cache=_DEFAULT_CACHE if use_cache else None,
            use_cache=use_cache,
        )
    finally:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass

    return _build_report(
        refs,
        verdicts,
        claim_links=claim_links,
        attributed_quotes=attributed_quotes,
        assessment=assessment,
        exclude_unverified=exclude_unverified,
    )


@router.post("/sensitivity", response_model=SensitivityDelta)
def sensitivity(request: SensitivityRequest) -> SensitivityDelta:
    """Compute zero-LLM-call counterfactual Novelty & 5-axis Feasibility shifts."""
    return compute_evidence_sensitivity(
        request.assessment,
        request.verdicts,
        claim_integrity=request.claim_statuses,
        evidence_facts=request.evidence_facts,
        evidence_to_ref_map=request.evidence_to_ref_map,
        exclude_unverified=request.exclude_unverified,
    )
