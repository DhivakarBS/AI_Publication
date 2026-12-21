"""End-to-end offline Research Intelligence pipeline.

Orchestrates:
1. claims.normalize_claims_from_facts
2. comparison.compare_normalized_claims
3. gaps.identify_research_gaps
4. novelty.assess_novelty (when proposed_idea is provided)
5. feasibility.assess_feasibility (when proposed_idea is provided)
"""

from typing import Any, Dict, List, Optional

from .claims import normalize_claims_from_facts
from .comparison import _validate_item, compare_normalized_claims
from .feasibility import assess_feasibility
from .gaps import identify_research_gaps
from .novelty import assess_novelty


def analyze_research(
    papers_claims: Dict[str, Dict[str, Any]],
    papers_facts: Optional[Dict[str, Dict[str, Any]]] = None,
    proposed_idea: Optional[str] = None,
) -> Dict[str, Any]:
    """Run the full deterministic Research Intelligence workflow over multiple papers."""
    if not isinstance(papers_claims, dict):
        raise TypeError(f"Expected papers_claims to be a dict, got {type(papers_claims).__name__}.")
    if papers_facts is not None and not isinstance(papers_facts, dict):
        raise TypeError(f"Expected papers_facts to be a dict or None, got {type(papers_facts).__name__}.")
    if proposed_idea is not None and not isinstance(proposed_idea, str):
        raise TypeError(f"Expected proposed_idea to be a str or None, got {type(proposed_idea).__name__}.")

    # 1. Normalize paper claims (preserving any validated future_work items).
    normalized_claims: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
    for paper_id in sorted(papers_claims.keys()):
        if not isinstance(paper_id, str) or not paper_id.strip():
            raise ValueError(f"Invalid paper_id: {paper_id!r}. Expected non-empty str.")
        raw = papers_claims[paper_id]
        norm = normalize_claims_from_facts(raw)
        if isinstance(raw, dict) and raw.get("future_work"):
            fw_items = raw["future_work"]
            if not isinstance(fw_items, list):
                raise TypeError(f"Expected list for {paper_id!r}['future_work'].")
            norm["future_work"] = [
                _validate_item(item, paper_id, "future_work") for item in fw_items
            ]
        normalized_claims[paper_id] = norm

    # 2. Cross-paper comparison.
    comparison_result = compare_normalized_claims(normalized_claims)

    # 3. Potential research-gap identification.
    gaps_result = identify_research_gaps(
        comparison_result,
        papers_claims=normalized_claims,
        papers_facts=papers_facts,
    )

    # 4. Novelty & feasibility assessment when a proposed idea is given.
    novelty_result: Optional[Dict[str, Any]] = None
    feasibility_result: Optional[Dict[str, Any]] = None
    has_idea = proposed_idea is not None and bool(proposed_idea.strip())
    if has_idea:
        novelty_result = assess_novelty(
            proposed_idea,
            papers_claims=normalized_claims,
            papers_facts=papers_facts,
            comparison_result=comparison_result,
        )
        feasibility_result = assess_feasibility(
            proposed_idea,
            papers_facts=papers_facts,
            papers_claims=normalized_claims,
            comparison_result=comparison_result,
        )

    return {
        "papers_analyzed": sorted(normalized_claims.keys()),
        "paper_count": len(normalized_claims),
        "proposed_idea": proposed_idea if has_idea else None,
        "normalized_claims": normalized_claims,
        "comparison": comparison_result,
        "research_gaps": gaps_result,
        "novelty": novelty_result,
        "feasibility": feasibility_result,
    }
