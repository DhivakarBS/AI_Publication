"""Normalize contributions and limitations from technical_extractor.py.

Produces a common, evidence-grounded structure using Python standard library
only. Does not invent missing fields or populate future_work.
"""

from typing import Any, Dict, List, Optional

VALID_CLAIM_TYPES = ("contribution", "limitation")


def _validate_page(page: Any) -> Optional[int]:
    """Return a valid 1-based page integer or None, raising on invalid values."""
    if page is None:
        return None
    if isinstance(page, bool) or not isinstance(page, int) or page < 1:
        raise ValueError(f"Invalid page number: {page!r}. Expected a positive int or None.")
    return page


def normalize_claim_record(record: Any, claim_type: str) -> Dict[str, Any]:
    """Normalize a single contribution or limitation dict into a common schema.

    Raises:
        TypeError: If ``record`` is not a dict.
        ValueError: If ``claim_type`` is unsupported, or required fields/page are invalid.
    """
    if claim_type not in VALID_CLAIM_TYPES:
        raise ValueError(
            f"Unsupported claim_type: {claim_type!r}. Expected one of {VALID_CLAIM_TYPES}."
        )
    if not isinstance(record, dict):
        raise TypeError(f"Expected claim record to be a dict, got {type(record).__name__}.")

    statement = record.get("statement")
    if not isinstance(statement, str) or not statement.strip():
        raise ValueError(f"{claim_type} record is missing a non-empty 'statement'.")

    evidence = record.get("evidence")
    if not isinstance(evidence, str) or not evidence.strip():
        raise ValueError(f"{claim_type} record is missing non-empty 'evidence'.")

    page = _validate_page(record.get("page"))

    section = record.get("section")
    if section is None:
        section_val = "unknown"
    elif isinstance(section, str):
        section_val = section.strip() or "unknown"
    else:
        raise ValueError(f"Invalid section value: {section!r}. Expected str or None.")

    return {
        "claim_type": claim_type,
        "statement": statement,
        "evidence": evidence,
        "page": page,
        "section": section_val,
    }


def normalize_claims_from_facts(facts: Any) -> Dict[str, List[Dict[str, Any]]]:
    """Normalize contributions and limitations from extract_technical_facts() output.

    Preserves exact ``statement``, ``evidence``, ``page``, and ``section`` values.
    Returns ``future_work`` as an empty list until a dedicated extractor is added.
    """
    if facts is None:
        return {"contributions": [], "limitations": [], "future_work": []}
    if not isinstance(facts, dict):
        raise TypeError(f"Expected facts to be a dict or None, got {type(facts).__name__}.")

    normalized_contributions: List[Dict[str, Any]] = []
    normalized_limitations: List[Dict[str, Any]] = []

    raw_contributions = facts.get("contributions", [])
    if raw_contributions is None:
        raw_contributions = []
    if not isinstance(raw_contributions, list):
        raise TypeError("Expected facts['contributions'] to be a list or None.")
    for item in raw_contributions:
        normalized_contributions.append(normalize_claim_record(item, "contribution"))

    raw_limitations = facts.get("limitations", [])
    if raw_limitations is None:
        raw_limitations = []
    if not isinstance(raw_limitations, list):
        raise TypeError("Expected facts['limitations'] to be a list or None.")
    for item in raw_limitations:
        normalized_limitations.append(normalize_claim_record(item, "limitation"))

    return {
        "contributions": normalized_contributions,
        "limitations": normalized_limitations,
        "future_work": [],
    }
