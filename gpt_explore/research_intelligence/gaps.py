"""Deterministic candidate research-gap identification.

Consumes normalized outputs from ``claims.py`` and ``comparison.py`` (and
optionally raw ``technical_extractor.py`` fact dicts for evaluation checks).
Every emitted gap includes traceable paper evidence and an explicit caveat
distinguishing recurring themes from confirmed research gaps.
"""

import re
from typing import Any, Dict, List, Optional, Set

from .comparison import _tokenize

_CLAIM_POSITIVE_CUES = re.compile(
    r"\b(?:outperforms?|superior|high\s+accuracy|real[-_\s]time|efficient|robust|generalizes?\s+well|state[-_\s]of[-_\s]the[-_\s]art|fast)\b",
    re.IGNORECASE,
)
_LIMITATION_NEGATIVE_CUES = re.compile(
    r"\b(?:fails?\s+to|struggles?\s+with|cannot|unable\s+to|poor|low\s+accuracy|high\s+computational\s+cost|slow|not\s+real[-_\s]time|limited\s+generalization|overfits?|degrades?)\b",
    re.IGNORECASE,
)
_SURVEY_CUES = re.compile(r"\b(?:survey|review|overview|tutorial|systematic\s+review)\b", re.IGNORECASE)
_NOVELTY_CAVEAT = (
    "Candidate signal derived only from the supplied papers; does not establish "
    "absolute novelty or a confirmed field-wide research gap."
)


def _confidence_for_papers(paper_count: int) -> str:
    if paper_count >= 3:
        return "high"
    if paper_count == 2:
        return "medium"
    return "low"


def _has_traceable_evidence(item: Dict[str, Any]) -> bool:
    ev = item.get("evidence")
    return isinstance(ev, str) and bool(ev.strip()) and bool(item.get("paper_id"))


def _make_gap(
    index: int,
    description: str,
    gap_type: str,
    evidence: List[Dict[str, Any]],
    caveat: str,
    confidence: Optional[str] = None,
) -> Dict[str, Any]:
    supporting_papers = sorted({e["paper_id"] for e in evidence})
    return {
        "gap_id": f"GAP_{index:03d}",
        "description": description,
        "gap_type": gap_type,
        "supporting_papers": supporting_papers,
        "evidence": evidence,
        "confidence": confidence or _confidence_for_papers(len(supporting_papers)),
        "caveat": caveat,
    }


def _detect_insufficient_evaluations(
    papers_claims: Dict[str, Dict[str, List[Dict[str, Any]]]],
    papers_facts: Optional[Dict[str, Dict[str, Any]]],
) -> List[Dict[str, Any]]:
    if not papers_facts:
        return []

    findings: List[Dict[str, Any]] = []
    for paper_id in sorted(papers_facts.keys()):
        facts = papers_facts.get(paper_id)
        if not isinstance(facts, dict):
            continue
        metrics = facts.get("metrics_and_results") or []
        confirmed = [m for m in metrics if isinstance(m, dict) and m.get("status") == "confirmed"]
        if confirmed:
            continue

        # Skip survey/review papers whose contribution explicitly frames them as surveys.
        contribs = (papers_claims.get(paper_id) or {}).get("contributions", [])
        if any(
            isinstance(c, dict) and _SURVEY_CUES.search(c.get("statement") or "")
            for c in contribs
        ):
            continue

        # Require traceable evidence from the paper before emitting a gap.
        evidence_items: List[Dict[str, Any]] = []
        for m in metrics:
            if isinstance(m, dict) and m.get("status") == "ambiguous":
                raw_text = m.get("raw_text") or ""
                if raw_text.strip():
                    evidence_items.append({
                        "paper_id": paper_id,
                        "statement": m.get("explanation") or "Ambiguous metric without confirmed value.",
                        "evidence": raw_text,
                        "page": m.get("page"),
                        "section": m.get("section") or "unknown",
                    })

        if not evidence_items:
            for contrib in (papers_claims.get(paper_id) or {}).get("contributions", []):
                if isinstance(contrib, dict) and _has_traceable_evidence({**contrib, "paper_id": paper_id}):
                    evidence_items.append({
                        "paper_id": paper_id,
                        "statement": contrib["statement"],
                        "evidence": contrib["evidence"],
                        "page": contrib.get("page"),
                        "section": contrib.get("section") or "unknown",
                    })
                    break

        if evidence_items:
            findings.append({
                "description": (
                    f"{paper_id} has traceable claims or ambiguous numbers but no confirmed "
                    "quantitative evaluation metrics extracted from prose."
                ),
                "evidence": evidence_items,
            })
    return findings


def _detect_claim_evidence_contradictions(
    papers_claims: Dict[str, Dict[str, List[Dict[str, Any]]]],
) -> List[Dict[str, Any]]:
    findings: List[Dict[str, Any]] = []
    for paper_id in sorted(papers_claims.keys()):
        claims = papers_claims.get(paper_id)
        if not isinstance(claims, dict):
            continue
        contributions = [c for c in claims.get("contributions", []) if isinstance(c, dict) and _has_traceable_evidence({**c, "paper_id": paper_id})]
        limitations = [l for l in claims.get("limitations", []) if isinstance(l, dict) and _has_traceable_evidence({**l, "paper_id": paper_id})]

        for contrib in contributions:
            c_stmt = contrib.get("statement", "")
            if not _CLAIM_POSITIVE_CUES.search(c_stmt):
                continue
            c_tokens: Set[str] = _tokenize(c_stmt)
            if not c_tokens:
                continue

            for lim in limitations:
                l_stmt = lim.get("statement", "")
                if not _LIMITATION_NEGATIVE_CUES.search(l_stmt):
                    continue
                shared = c_tokens & _tokenize(l_stmt)
                if shared:
                    findings.append({
                        "description": (
                            f"Potential tension in {paper_id} around {', '.join(sorted(shared)[:4])}: "
                            "positive contribution claim co-occurs with a qualifying limitation."
                        ),
                        "evidence": [
                            {
                                "paper_id": paper_id,
                                "statement": c_stmt,
                                "evidence": contrib["evidence"],
                                "page": contrib.get("page"),
                                "section": contrib.get("section") or "unknown",
                            },
                            {
                                "paper_id": paper_id,
                                "statement": l_stmt,
                                "evidence": lim["evidence"],
                                "page": lim.get("page"),
                                "section": lim.get("section") or "unknown",
                            },
                        ],
                    })
    return findings


def identify_research_gaps(
    comparison_result: Dict[str, Any],
    papers_claims: Optional[Dict[str, Dict[str, List[Dict[str, Any]]]]] = None,
    papers_facts: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Identify candidate research gaps with traceable evidence.

    Args:
        comparison_result: Output dict from ``compare_normalized_claims()``.
        papers_claims: Optional mapping ``paper_id -> normalized claims dict`` for
            contradiction and evaluation checks.
        papers_facts: Optional mapping ``paper_id -> extract_technical_facts()`` dict
            for missing/insufficient evaluation checks.

    Returns:
        Dict containing ``gaps`` (list of gap dicts), ``summary``, and ``caveat``.
    """
    if not isinstance(comparison_result, dict):
        raise TypeError(
            f"Expected comparison_result to be a dict, got {type(comparison_result).__name__}."
        )
    if papers_claims is not None and not isinstance(papers_claims, dict):
        raise TypeError(f"Expected papers_claims to be a dict or None, got {type(papers_claims).__name__}.")
    if papers_facts is not None and not isinstance(papers_facts, dict):
        raise TypeError(f"Expected papers_facts to be a dict or None, got {type(papers_facts).__name__}.")

    gaps: List[Dict[str, Any]] = []
    next_idx = 1

    # 1. Recurring limitation themes (distinguished from confirmed gaps)
    for theme in comparison_result.get("recurring_limitations", []) or []:
        if not isinstance(theme, dict):
            continue
        ev = [item for item in (theme.get("items") or []) if isinstance(item, dict) and _has_traceable_evidence(item)]
        if len({e["paper_id"] for e in ev}) < 2:
            continue
        keywords = ", ".join(theme.get("shared_keywords", [])[:5]) or "unspecified topic"
        gaps.append(_make_gap(
            index=next_idx,
            description=(
                f"Recurring limitation theme ({keywords}) reported across "
                f"{len({e['paper_id'] for e in ev})} papers; candidate gap requiring verification."
            ),
            gap_type="recurring_limitation",
            evidence=ev,
            caveat=(
                "Recurring limitation theme across multiple papers is a candidate signal, "
                "not a confirmed unresolved research gap. " + _NOVELTY_CAVEAT
            ),
        ))
        next_idx += 1

    # 2. Recurring future-work themes
    for theme in comparison_result.get("recurring_future_work", []) or []:
        if not isinstance(theme, dict):
            continue
        ev = [item for item in (theme.get("items") or []) if isinstance(item, dict) and _has_traceable_evidence(item)]
        if len({e["paper_id"] for e in ev}) < 2:
            continue
        keywords = ", ".join(theme.get("shared_keywords", [])[:5]) or "unspecified topic"
        gaps.append(_make_gap(
            index=next_idx,
            description=(
                f"Recurring future-work theme ({keywords}) suggested across "
                f"{len({e['paper_id'] for e in ev})} papers; candidate direction requiring verification."
            ),
            gap_type="future_work_theme",
            evidence=ev,
            caveat=(
                "Author-suggested future work may already be addressed outside the supplied corpus. "
                + _NOVELTY_CAVEAT
            ),
        ))
        next_idx += 1

    # 3. Missing or insufficient evaluations (only with traceable evidence)
    claims_map = papers_claims or {}
    for finding in _detect_insufficient_evaluations(claims_map, papers_facts):
        gaps.append(_make_gap(
            index=next_idx,
            description=finding["description"],
            gap_type="insufficient_evaluation",
            evidence=finding["evidence"],
            confidence="low",
            caveat=(
                "Prose-only metric extraction can miss results in tables or figures. "
                + _NOVELTY_CAVEAT
            ),
        ))
        next_idx += 1

    # 4. Claim-evidence contradictions / tensions (only when textually supported)
    for finding in _detect_claim_evidence_contradictions(claims_map):
        gaps.append(_make_gap(
            index=next_idx,
            description=finding["description"],
            gap_type="claim_evidence_contradiction",
            evidence=finding["evidence"],
            confidence="low",
            caveat=(
                "Lexical tension between a contribution and limitation requires human review "
                "to confirm whether it is a genuine contradiction or a scope caveat. "
                + _NOVELTY_CAVEAT
            ),
        ))
        next_idx += 1

    by_type: Dict[str, int] = {}
    for g in gaps:
        by_type[g["gap_type"]] = by_type.get(g["gap_type"], 0) + 1

    return {
        "gaps": gaps,
        "summary": {
            "total_gaps": len(gaps),
            "by_type": by_type,
        },
        "caveat": _NOVELTY_CAVEAT,
    }
