"""Strictly additive Reference Integrity package (Steps 1–5)."""

from .cache import DEFAULT_REFERENCE_CACHE_DIR, ReferenceCache
from .extractor import extract_references_from_pdf, extract_references_from_text
from .misquotation import check_quote_fidelity, detect_misquotations, summarize_misquotations
from .propagation import propagate_claim_integrity, summarize_claim_integrity
from .router import AuditTextRequest, SensitivityRequest, audit_pdf_with_assessment, router
from .schemas import (
    AxisSensitivity,
    ClaimIntegrityResult,
    ClaimRefStatus,
    IntegrityReason,
    IntegrityVerdict,
    MisquotationFlag,
    MisquotationFlagType,
    ParsedReference,
    ReferenceAuditReport,
    ReferenceCheckResult,
    ScoreSnapshot,
    SensitivityDelta,
)
from .sensitivity import compute_evidence_sensitivity
from .verifier import verify_reference, verify_references

__all__ = [
    "AuditTextRequest",
    "AxisSensitivity",
    "ClaimIntegrityResult",
    "ClaimRefStatus",
    "DEFAULT_REFERENCE_CACHE_DIR",
    "IntegrityReason",
    "IntegrityVerdict",
    "MisquotationFlag",
    "MisquotationFlagType",
    "ParsedReference",
    "ReferenceAuditReport",
    "ReferenceCache",
    "ReferenceCheckResult",
    "ScoreSnapshot",
    "SensitivityDelta",
    "SensitivityRequest",
    "check_quote_fidelity",
    "compute_evidence_sensitivity",
    "detect_misquotations",
    "extract_references_from_pdf",
    "extract_references_from_text",
    "propagate_claim_integrity",
    "router",
    "summarize_claim_integrity",
    "summarize_misquotations",
    "verify_reference",
    "verify_references",
]
