"""Deterministic zero-LLM-call evidence-sensitivity scoring (Step 3)."""

from __future__ import annotations

import re
from typing import Any, Mapping, Sequence

from .schemas import (
    AxisSensitivity,
    ClaimIntegrityResult,
    RatingLevel,
    ReferenceCheckResult,
    ScoreSnapshot,
    SensitivityDelta,
)

# Mirrors agent_nodes._reconcile_feasibility_score() rules verbatim (zero coupling edits).
_STANDARD_POINTS: dict[RatingLevel, int] = {"low": 3, "medium": 6, "high": 9}
_RISK_POINTS: dict[RatingLevel, int] = {"low": 9, "medium": 6, "high": 3}

_OVERLAP_WEIGHTS: dict[str, float] = {
    "direct_collision": 3.0,
    "partial_overlap": 1.5,
    "novel_adaptation": 0.0,
}


def _normalize_doi(raw_doi: Any) -> str:
    text = str(raw_doi or "").strip().lower()
    if not text or text in {"null", "none", "n/a"}:
        return ""
    text = re.sub(r"^https?://(?:dx\.)?doi\.org/", "", text)
    text = re.sub(r"^doi:\s*", "", text)
    return text.strip().rstrip(".,;)")


def _tier_for_novelty(score: int) -> str:
    if score >= 7:
        return "high"
    if score >= 4:
        return "moderate"
    return "low"


def _overall_for_feasibility(score: int) -> str:
    if score >= 8:
        return "high"
    if score >= 5:
        return "medium"
    return "low"


def _downgrade_rating(rating: RatingLevel, inverted: bool) -> RatingLevel:
    """Move a factor rating one step worse along its polarity."""
    if inverted:
        # technical_risk: low (best) -> medium -> high (worst)
        if rating == "low":
            return "medium"
        return "high"
    # positive axes: high (best) -> medium -> low (worst)
    if rating == "high":
        return "medium"
    return "low"


def _worst_rating(inverted: bool) -> RatingLevel:
    return "high" if inverted else "low"


def _build_excluded_sets(
    ref_results: Sequence[ReferenceCheckResult],
    *,
    exclude_unverified: bool,
    evidence_facts: Sequence[Mapping[str, Any]] | None = None,
    evidence_to_ref_map: Mapping[str, str] | None = None,
) -> tuple[list[str], set[str], set[str]]:
    """Return ``(ordered_removed_ref_ids, excluded_tokens_lower, excluded_dois)``."""
    target_verdicts = {"contaminated"}
    if exclude_unverified:
        target_verdicts.add("unverified")

    removed_ref_ids: list[str] = []
    excluded_ids: set[str] = set()
    excluded_dois: set[str] = set()
    for res in ref_results or []:
        if res.verdict in target_verdicts:
            rid = str(res.ref_id).strip()
            if rid and rid not in removed_ref_ids:
                removed_ref_ids.append(rid)
            if rid:
                excluded_ids.add(rid.lower())
            doi = _normalize_doi(res.matched_doi)
            if doi:
                excluded_dois.add(doi)

    # Expand excluded IDs across explicit P# -> R# map and DOI matches in evidence_facts.
    for ev_id, ref_id in (evidence_to_ref_map or {}).items():
        if str(ref_id or "").strip().lower() in excluded_ids:
            ev_clean = str(ev_id or "").strip().lower()
            if ev_clean:
                excluded_ids.add(ev_clean)

    for fact in evidence_facts or []:
        doi = _normalize_doi(fact.get("doi") or fact.get("DOI") or fact.get("paper_doi"))
        if doi and doi in excluded_dois:
            for key in ("evidence_id", "paper_id"):
                val = str(fact.get(key) or "").strip().lower()
                if val:
                    excluded_ids.add(val)

    return removed_ref_ids, excluded_ids, excluded_dois


def _is_excluded_id(
    raw_id: Any,
    excluded_ids: set[str],
    excluded_dois: set[str],
) -> bool:
    text = str(raw_id or "").strip()
    if not text:
        return False
    if text.lower() in excluded_ids:
        return True
    norm_doi = _normalize_doi(text)
    return bool(norm_doi and norm_doi in excluded_dois)


def compute_evidence_sensitivity(
    assessment: Mapping[str, Any],
    ref_results: Sequence[ReferenceCheckResult],
    *,
    claim_integrity: Sequence[ClaimIntegrityResult] | None = None,
    evidence_facts: Sequence[Mapping[str, Any]] | None = None,
    evidence_to_ref_map: Mapping[str, str] | None = None,
    exclude_unverified: bool = False,
) -> SensitivityDelta:
    """Compute zero-LLM-call counterfactual Novelty & 5-axis Feasibility shifts.

    Compares ``all_evidence`` against ``clean_only`` by removing ``contaminated``
    references (and ``unverified`` references when ``exclude_unverified=True``).
    Labels novelty shifts explicitly as ``deterministic_sensitivity_bound``.
    """
    novelty_block = dict(assessment.get("novelty_assessment") or assessment.get("novelty") or {})
    feasibility_block = dict(
        assessment.get("feasibility_assessment") or assessment.get("feasibility") or {}
    )
    claim_links = list(assessment.get("claim_evidence_links") or [])

    removed_ref_ids, excluded_ids, excluded_dois = _build_excluded_sets(
        ref_results,
        exclude_unverified=exclude_unverified,
        evidence_facts=evidence_facts,
        evidence_to_ref_map=evidence_to_ref_map,
    )

    target_verdicts = {"contaminated", "unverified"} if exclude_unverified else {"contaminated"}
    removed_claim_ids: list[str] = []
    if claim_integrity:
        for ci in claim_integrity:
            if ci.worst_verdict in target_verdicts:
                removed_claim_ids.append(ci.claim_id)

    # ---------------- 5-Axis Feasibility Sensitivity ----------------
    raw_factors = list(feasibility_block.get("factors") or [])
    axis_shifts: list[AxisSensitivity] = []
    all_points_list: list[int] = []
    clean_points_list: list[int] = []
    total_active_spans = 0
    clean_active_spans = 0

    for fac in raw_factors:
        if not isinstance(fac, Mapping):
            continue
        factor_name = str(fac.get("factor") or "").strip()
        all_rating_raw = str(fac.get("rating") or "medium").strip().lower()
        all_rating: RatingLevel = (
            all_rating_raw if all_rating_raw in ("low", "medium", "high") else "medium"  # type: ignore[assignment]
        )
        inverted = factor_name == "technical_risk"
        points_map = _RISK_POINTS if inverted else _STANDARD_POINTS

        spans = [s for s in (fac.get("supporting_spans") or []) if isinstance(s, Mapping)]
        total_spans = len(spans)
        removed_spans = 0
        for sp in spans:
            if str(sp.get("source") or "").strip().lower() == "evidence_paper":
                if _is_excluded_id(sp.get("ref_id"), excluded_ids, excluded_dois):
                    removed_spans += 1
        remaining_spans = total_spans - removed_spans
        total_active_spans += total_spans
        clean_active_spans += remaining_spans

        if removed_spans == 0:
            clean_rating: RatingLevel = all_rating
        elif remaining_spans == 0:
            clean_rating = _worst_rating(inverted)
        elif (removed_spans / float(total_spans)) >= 0.5:
            clean_rating = _downgrade_rating(all_rating, inverted)
        else:
            clean_rating = all_rating

        all_pts = points_map[all_rating]
        clean_pts = points_map[clean_rating]
        all_points_list.append(all_pts)
        clean_points_list.append(clean_pts)

        axis_shifts.append(
            AxisSensitivity(
                factor=factor_name,  # type: ignore[arg-type]
                all_rating=all_rating,
                clean_rating=clean_rating,
                all_points=all_pts,
                clean_points=clean_pts,
                delta_points=clean_pts - all_pts,
                total_spans=total_spans,
                removed_spans=removed_spans,
                remaining_spans=remaining_spans,
                inverted_polarity=inverted,
            )
        )

    base_feas = int(feasibility_block.get("feasibility_score") or 5)
    base_feas = max(1, min(10, base_feas))
    base_overall = str(feasibility_block.get("overall_feasibility") or _overall_for_feasibility(base_feas))
    missing_specs = list(feasibility_block.get("missing_specifications") or [])

    if base_overall == "insufficient_detail" and missing_specs:
        all_feas_score = base_feas
        clean_feas_score = base_feas
        all_feas_overall = "insufficient_detail"
        clean_feas_overall = "insufficient_detail"
    elif all_points_list:
        all_feas_score = max(1, min(10, int(round(sum(all_points_list) / float(len(all_points_list))))))
        clean_feas_score = max(1, min(10, int(round(sum(clean_points_list) / float(len(clean_points_list))))))
        all_feas_overall = _overall_for_feasibility(all_feas_score)
        clean_feas_overall = _overall_for_feasibility(clean_feas_score)
    else:
        all_feas_score = base_feas
        clean_feas_score = base_feas
        all_feas_overall = base_overall
        clean_feas_overall = base_overall

    # ---------------- Novelty Deterministic Sensitivity Bound ----------------
    base_novelty = max(1, min(10, int(novelty_block.get("novelty_score") or 5)))
    base_novelty_tier = str(novelty_block.get("novelty_tier") or _tier_for_novelty(base_novelty))

    overlaps = [o for o in (novelty_block.get("overlaps") or []) if isinstance(o, Mapping)]
    total_overlap_cits = 0
    clean_overlap_cits = 0
    rebound_points = 0.0

    for item in overlaps:
        severity = str(item.get("severity") or "").strip().lower()
        weight = _OVERLAP_WEIGHTS.get(severity, 0.0)
        cits = [c for c in (item.get("citations") or []) if isinstance(c, Mapping)]
        if not cits:
            continue
        total_overlap_cits += len(cits)
        removed_in_item = sum(
            1 for c in cits if _is_excluded_id(c.get("paper_id"), excluded_ids, excluded_dois)
        )
        kept_in_item = len(cits) - removed_in_item
        clean_overlap_cits += kept_in_item
        if removed_in_item > 0 and weight > 0.0:
            rebound_points += weight * (removed_in_item / float(len(cits)))

    # Fallback signal from claim_evidence_links if overlaps had zero removed citations.
    if rebound_points == 0.0 and claim_links and excluded_ids:
        for link in claim_links:
            if not isinstance(link, Mapping):
                continue
            rel = str(link.get("relation") or "").strip().lower()
            eids = [str(e or "").strip() for e in (link.get("evidence_ids") or []) if str(e or "").strip()]
            if rel == "overlaps" and eids:
                if all(_is_excluded_id(eid, excluded_ids, excluded_dois) for eid in eids):
                    rebound_points += 1.0

    novelty_shift = int(round(min(9.0, rebound_points))) if rebound_points > 0.0 else 0
    clean_novelty = max(1, min(10, base_novelty + novelty_shift))
    clean_novelty_tier = _tier_for_novelty(clean_novelty) if novelty_shift != 0 else base_novelty_tier

    notes = [
        "Novelty shift is a deterministic_sensitivity_bound computed from cached overlap citations (zero LLM calls)."
    ]
    if not removed_ref_ids:
        notes.append("No references matched the exclusion filter; all scores remain unchanged.")
    else:
        scope = "contaminated and unverified" if exclude_unverified else "contaminated"
        notes.append(f"Excluded {len(removed_ref_ids)} {scope} reference(s): {', '.join(removed_ref_ids)}.")

    all_snapshot = ScoreSnapshot(
        novelty_score=base_novelty,
        novelty_tier=base_novelty_tier,  # type: ignore[arg-type]
        feasibility_score=all_feas_score,
        overall_feasibility=all_feas_overall,  # type: ignore[arg-type]
        active_overlap_citations=total_overlap_cits,
        active_supporting_spans=total_active_spans,
    )
    clean_snapshot = ScoreSnapshot(
        novelty_score=clean_novelty,
        novelty_tier=clean_novelty_tier,  # type: ignore[arg-type]
        feasibility_score=clean_feas_score,
        overall_feasibility=clean_feas_overall,  # type: ignore[arg-type]
        active_overlap_citations=clean_overlap_cits,
        active_supporting_spans=clean_active_spans,
    )

    return SensitivityDelta(
        scoring_method="deterministic_sensitivity_bound",
        exclude_unverified=exclude_unverified,
        removed_ref_ids=removed_ref_ids,
        removed_claim_ids=removed_claim_ids,
        all_evidence=all_snapshot,
        clean_only=clean_snapshot,
        delta_novelty=clean_novelty - base_novelty,
        delta_feasibility=clean_feas_score - all_feas_score,
        axis_shifts=axis_shifts,
        notes=notes,
    )
