"""Research Intelligence package for deterministic, evidence-backed analysis."""

from .adapter import analyze_saved_jsons, load_facts_json
from .claims import (
    VALID_CLAIM_TYPES,
    normalize_claim_record,
    normalize_claims_from_facts,
)
from .comparison import compare_normalized_claims
from .feasibility import assess_feasibility
from .gaps import identify_research_gaps
from .novelty import assess_novelty
from .pipeline import analyze_research
from .report_builder import build_research_report

__all__ = [
    "VALID_CLAIM_TYPES",
    "analyze_research",
    "analyze_saved_jsons",
    "assess_feasibility",
    "assess_novelty",
    "build_research_report",
    "compare_normalized_claims",
    "identify_research_gaps",
    "load_facts_json",
    "normalize_claim_record",
    "normalize_claims_from_facts",
]
