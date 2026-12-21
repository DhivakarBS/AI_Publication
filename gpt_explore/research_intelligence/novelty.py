"""Deterministic, conservative novelty-signal assessment.

Compares a proposed research idea against normalized paper claims, extracted
methods/techniques, and recurring limitation/future-work themes or gaps.
Python standard library only; never claims absolute novelty.
"""

from typing import Any, Dict, List, Optional, Set

from .comparison import _jaccard_similarity, _tokenize

_ABSOLUTE_NOVELTY_CAVEAT = (
    "Overlap signals cover only the supplied corpus and cannot establish "
    "absolute novelty or rule out prior work outside these papers."
)


def _extract_method_names(facts: Dict[str, Any]) -> Dict[str, List[str]]:
    """Collect algorithm and technique names from a technical_extractor facts dict."""
    algorithms: List[str] = []
    techniques: List[str] = []
    for alg in facts.get("algorithms") or []:
        if isinstance(alg, dict):
            name = alg.get("variant") or alg.get("name") or alg.get("family")
            if isinstance(name, str) and name.strip():
                algorithms.append(name.strip())
    for tech in facts.get("techniques_and_architectures") or []:
        if isinstance(tech, dict):
            name = tech.get("name")
            if isinstance(name, str) and name.strip():
                techniques.append(name.strip())
    if not algorithms and not techniques:
        for m in facts.get("methods_mentioned") or []:
            if isinstance(m, str) and m.strip():
                algorithms.append(m.strip())
    return {
        "algorithms": sorted(set(algorithms)),
        "techniques": sorted(set(techniques)),
    }


def _match_terms_in_idea(idea_lower: str, idea_tokens: Set[str], terms: List[str]) -> List[str]:
    matched: List[str] = []
    for term in terms:
        t_low = term.lower()
        t_tokens = _tokenize(term)
        if t_low in idea_lower or (t_tokens and t_tokens.issubset(idea_tokens)):
            matched.append(term)
    return matched


def _inconclusive_result(reason: str) -> Dict[str, Any]:
    return {
        "status": "inconclusive",
        "similarity_signals": {
            "max_claim_similarity": 0.0,
            "max_method_overlap_ratio": 0.0,
            "matched_theme_count": 0,
            "overall_overlap_score": 0.0,
        },
        "matching_papers": [],
        "distinguishing_aspects": [],
        "potential_novelty_indicators": [],
        "confidence": "inconclusive",
        "caveats": [reason, _ABSOLUTE_NOVELTY_CAVEAT],
    }


def assess_novelty(
    proposed_idea: str,
    papers_claims: Optional[Dict[str, Dict[str, List[Dict[str, Any]]]]] = None,
    papers_facts: Optional[Dict[str, Dict[str, Any]]] = None,
    comparison_result: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Assess conservative novelty/overlap signals for a proposed idea.

    Missing evidence (empty idea, or no claims/facts/comparison themes) returns
    an ``inconclusive`` result rather than assuming novelty.
    """
    if not isinstance(proposed_idea, str):
        raise TypeError(f"Expected proposed_idea to be a str, got {type(proposed_idea).__name__}.")
    if papers_claims is not None and not isinstance(papers_claims, dict):
        raise TypeError(f"Expected papers_claims to be a dict or None, got {type(papers_claims).__name__}.")
    if papers_facts is not None and not isinstance(papers_facts, dict):
        raise TypeError(f"Expected papers_facts to be a dict or None, got {type(papers_facts).__name__}.")
    if comparison_result is not None and not isinstance(comparison_result, dict):
        raise TypeError(f"Expected comparison_result to be a dict or None, got {type(comparison_result).__name__}.")

    if not proposed_idea.strip():
        return _inconclusive_result("Proposed idea is empty; cannot assess overlap.")

    idea_tokens = _tokenize(proposed_idea)
    if not idea_tokens:
        return _inconclusive_result("Proposed idea contains no meaningful content tokens.")

    claims_map = papers_claims or {}
    facts_map = papers_facts or {}
    comp_map = comparison_result or {}

    paper_ids = sorted(set(claims_map.keys()) | set(facts_map.keys()))
    has_claims = any(
        isinstance(claims_map.get(pid), dict)
        and any(claims_map[pid].get(k) for k in ("contributions", "limitations", "future_work"))
        for pid in claims_map
    )
    has_facts = any(
        isinstance(facts_map.get(pid), dict)
        and any(facts_map[pid].get(k) for k in ("algorithms", "techniques_and_architectures", "methods_mentioned"))
        for pid in facts_map
    )
    themes = (
        list(comp_map.get("recurring_limitations") or [])
        + list(comp_map.get("recurring_future_work") or [])
        + list(comp_map.get("gaps") or [])
    )
    if not has_claims and not has_facts and not themes:
        return _inconclusive_result(
            "Insufficient corpus evidence (no paper claims, methods, or themes supplied)."
        )

    idea_lower = proposed_idea.lower()
    matching_papers: List[Dict[str, Any]] = []
    corpus_tokens: Set[str] = set()
    max_claim_sim = 0.0
    max_method_ratio = 0.0

    for pid in paper_ids:
        paper_claims = claims_map.get(pid) if isinstance(claims_map.get(pid), dict) else {}
        paper_facts = facts_map.get(pid) if isinstance(facts_map.get(pid), dict) else {}

        best_sim = 0.0
        best_evidence: Optional[Dict[str, Any]] = None
        for cat in ("contributions", "limitations", "future_work"):
            for item in paper_claims.get(cat) or []:
                if not isinstance(item, dict):
                    continue
                stmt = item.get("statement") or ""
                ev = item.get("evidence") or ""
                if not stmt.strip() or not ev.strip():
                    continue
                stmt_tokens = _tokenize(stmt)
                corpus_tokens |= stmt_tokens
                sim = _jaccard_similarity(idea_tokens, stmt_tokens)
                if sim > best_sim:
                    best_sim = sim
                    best_evidence = {
                        "claim_type": item.get("claim_type") or cat,
                        "statement": stmt,
                        "evidence": ev,
                        "page": item.get("page"),
                        "section": item.get("section") or "unknown",
                    }

        methods = _extract_method_names(paper_facts)
        all_methods = methods["algorithms"] + methods["techniques"]
        for m in all_methods:
            corpus_tokens |= _tokenize(m)
        matched_algs = _match_terms_in_idea(idea_lower, idea_tokens, methods["algorithms"])
        matched_techs = _match_terms_in_idea(idea_lower, idea_tokens, methods["techniques"])
        method_ratio = (
            (len(matched_algs) + len(matched_techs)) / len(all_methods)
            if all_methods else 0.0
        )

        max_claim_sim = max(max_claim_sim, best_sim)
        max_method_ratio = max(max_method_ratio, method_ratio)

        if best_sim >= 0.15 or matched_algs or matched_techs:
            matching_papers.append({
                "paper_id": pid,
                "claim_similarity": round(best_sim, 4),
                "matched_methods": matched_algs,
                "matched_techniques": matched_techs,
                "evidence": best_evidence,
            })

    matching_papers.sort(
        key=lambda p: (
            -(p["claim_similarity"] + 0.1 * (len(p["matched_methods"]) + len(p["matched_techniques"]))),
            p["paper_id"],
        )
    )

    matched_themes: List[str] = []
    for theme in themes:
        if not isinstance(theme, dict):
            continue
        text = theme.get("representative_statement") or theme.get("description") or ""
        t_tokens = _tokenize(text) | set(theme.get("shared_keywords") or [])
        if _jaccard_similarity(idea_tokens, t_tokens) >= 0.2:
            matched_themes.append(theme.get("theme_id") or theme.get("gap_id") or "theme")

    overall_overlap = round(min(1.0, max(max_claim_sim, 0.5 * max_claim_sim + 0.5 * max_method_ratio)), 4)
    distinguishing = sorted(idea_tokens - corpus_tokens)

    indicators: List[str] = []
    if matched_themes:
        indicators.append(
            f"Aligns with {len(matched_themes)} recurring theme(s)/gap(s) in the supplied corpus ({', '.join(matched_themes[:5])})."
        )
    if distinguishing:
        indicators.append(
            f"Contains {len(distinguishing)} term(s) not seen in supplied claims/methods: {', '.join(distinguishing[:8])}."
        )

    if overall_overlap >= 0.5:
        status = "high_overlap_detected"
        confidence = "medium"
    elif overall_overlap >= 0.25 or matching_papers:
        status = "moderate_overlap_detected"
        confidence = "low"
    else:
        status = "low_overlap_in_corpus"
        confidence = "low"

    caveats = [_ABSOLUTE_NOVELTY_CAVEAT]
    if not has_claims or not has_facts:
        caveats.append("Partial evidence supplied (missing either claims or extracted methods).")
    if status == "low_overlap_in_corpus":
        caveats.append("Low overlap in a small corpus is not evidence of originality.")

    return {
        "status": status,
        "similarity_signals": {
            "max_claim_similarity": round(max_claim_sim, 4),
            "max_method_overlap_ratio": round(max_method_ratio, 4),
            "matched_theme_count": len(matched_themes),
            "overall_overlap_score": overall_overlap,
        },
        "matching_papers": matching_papers,
        "distinguishing_aspects": distinguishing,
        "potential_novelty_indicators": indicators,
        "confidence": confidence,
        "caveats": caveats,
    }
