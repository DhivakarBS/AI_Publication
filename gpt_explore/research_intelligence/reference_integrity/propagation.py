"""Deterministic claim-level integrity status propagation (Step 2)."""

from __future__ import annotations

import re
from typing import Any, Mapping, Sequence

from .schemas import (
    ClaimIntegrityResult,
    ClaimRefStatus,
    IntegrityVerdict,
    ReferenceCheckResult,
)

_VERDICT_SEVERITY: dict[IntegrityVerdict, int] = {
    "verified": 0,
    "unverified": 1,
    "contaminated": 2,
}


def _normalize_doi(raw_doi: Any) -> str:
    text = str(raw_doi or "").strip().lower()
    if not text or text in {"null", "none", "n/a"}:
        return ""
    text = re.sub(r"^https?://(?:dx\.)?doi\.org/", "", text)
    text = re.sub(r"^doi:\s*", "", text)
    return text.strip().rstrip(".,;)")


def _get_field(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _worst_verdict(verdicts: Sequence[IntegrityVerdict]) -> IntegrityVerdict:
    if not verdicts:
        return "unverified"
    return max(verdicts, key=lambda v: _VERDICT_SEVERITY.get(v, 1))


def propagate_claim_integrity(
    claim_links: Sequence[Any],
    ref_results: Sequence[ReferenceCheckResult],
    *,
    evidence_facts: Sequence[Mapping[str, Any]] | None = None,
    evidence_to_ref_map: Mapping[str, str] | None = None,
) -> list[ClaimIntegrityResult]:
    """Deterministically propagate reference verdicts onto U# claims.

    Applies strict worst-case severity: ``contaminated > unverified > verified``.
    Accepts link objects (Pydantic models or dicts) containing ``claim_id`` and
    ``evidence_ids`` (and/or ``ref_ids``). Zero LLM calls.
    """
    results_by_id: dict[str, ReferenceCheckResult] = {}
    results_by_doi: dict[str, ReferenceCheckResult] = {}
    for res in ref_results or []:
        rid = str(res.ref_id).strip()
        if rid:
            results_by_id[rid] = res
        norm_doi = _normalize_doi(res.matched_doi)
        if norm_doi and norm_doi not in results_by_doi:
            results_by_doi[norm_doi] = res

    # Optional P# -> DOI lookup from evidence_facts so P# links can match R# verdicts via DOI.
    evidence_doi_by_id: dict[str, str] = {}
    for fact in evidence_facts or []:
        eid = str(fact.get("evidence_id") or "").strip()
        norm_doi = _normalize_doi(
            fact.get("doi") or fact.get("DOI") or fact.get("paper_doi")
        )
        if eid and norm_doi:
            evidence_doi_by_id[eid] = norm_doi

    explicit_map = {
        str(k).strip(): str(v).strip()
        for k, v in (evidence_to_ref_map or {}).items()
        if str(k).strip() and str(v).strip()
    }

    output: list[ClaimIntegrityResult] = []
    for link in claim_links or []:
        claim_id = str(_get_field(link, "claim_id", "") or "").strip()
        if not claim_id:
            continue

        raw_ids: list[str] = []
        for field_name in ("ref_ids", "linked_ref_ids", "evidence_ids"):
            vals = _get_field(link, field_name, None)
            if isinstance(vals, (list, tuple)):
                for item in vals:
                    cleaned = str(item or "").strip()
                    if cleaned and cleaned not in raw_ids:
                        raw_ids.append(cleaned)

        if not raw_ids:
            output.append(
                ClaimIntegrityResult(
                    claim_id=claim_id,
                    linked_ref_ids=[],
                    worst_verdict="unverified",
                    reasons=["no_linked_references"],
                    breakdown=[],
                )
            )
            continue

        breakdown: list[ClaimRefStatus] = []
        verified_ids: list[str] = []
        unverified_ids: list[str] = []
        contaminated_ids: list[str] = []
        reasons: list[str] = []
        seen_reasons: set[str] = set()

        def _add_reason(reason: str) -> None:
            if reason and reason not in seen_reasons:
                seen_reasons.add(reason)
                reasons.append(reason)

        for linked_id in raw_ids:
            matched: ReferenceCheckResult | None = None
            resolved_ref_id = ""
            note = ""

            if linked_id in results_by_id:
                matched = results_by_id[linked_id]
                resolved_ref_id = matched.ref_id
            elif linked_id in explicit_map and explicit_map[linked_id] in results_by_id:
                matched = results_by_id[explicit_map[linked_id]]
                resolved_ref_id = matched.ref_id
            elif linked_id in evidence_doi_by_id and evidence_doi_by_id[linked_id] in results_by_doi:
                matched = results_by_doi[evidence_doi_by_id[linked_id]]
                resolved_ref_id = matched.ref_id
                note = f"Matched via DOI {evidence_doi_by_id[linked_id]}"

            if matched is None:
                unverified_ids.append(linked_id)
                _add_reason("unknown_reference")
                breakdown.append(
                    ClaimRefStatus(
                        ref_id=linked_id,
                        resolved_ref_id="",
                        verdict="unverified",
                        reason="unknown_reference",
                        note=f"Reference ID '{linked_id}' was not found in verification results.",
                    )
                )
                continue

            if matched.verdict == "contaminated":
                contaminated_ids.append(linked_id)
            elif matched.verdict == "verified":
                verified_ids.append(linked_id)
            else:
                unverified_ids.append(linked_id)

            _add_reason(matched.reason)
            breakdown.append(
                ClaimRefStatus(
                    ref_id=linked_id,
                    resolved_ref_id=resolved_ref_id,
                    verdict=matched.verdict,
                    reason=matched.reason,
                    matched_doi=matched.matched_doi,
                    is_retracted=matched.is_retracted,
                    note=note,
                )
            )

        worst = _worst_verdict([row.verdict for row in breakdown])
        output.append(
            ClaimIntegrityResult(
                claim_id=claim_id,
                linked_ref_ids=raw_ids,
                worst_verdict=worst,
                reasons=reasons,
                verified_ref_ids=verified_ids,
                unverified_ref_ids=unverified_ids,
                contaminated_ref_ids=contaminated_ids,
                breakdown=breakdown,
            )
        )

    return output


def summarize_claim_integrity(
    results: Sequence[ClaimIntegrityResult],
) -> dict[str, int]:
    """Return aggregate counts per worst-case claim integrity verdict."""
    counts = {"total": len(results), "verified": 0, "unverified": 0, "contaminated": 0}
    for item in results:
        counts[item.worst_verdict] = counts.get(item.worst_verdict, 0) + 1
    return counts
