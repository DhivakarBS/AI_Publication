"""Deterministic cross-paper comparison for normalized limitation and future-work claims.

Groups related statements across multiple papers using lightweight token Jaccard
similarity (Python standard library only). Preserves exact statement, evidence,
paper_id, page, and section provenance. Never labels recurring themes as
confirmed research gaps.
"""

import re
from typing import Any, Dict, List, Set

_STOPWORDS: Set[str] = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "by", "can",
    "could", "did", "do", "does", "for", "from", "further", "future", "had",
    "has", "have", "in", "into", "is", "it", "its", "may", "might", "more",
    "not", "of", "on", "or", "our", "should", "such", "than", "that", "the",
    "their", "these", "this", "those", "to", "use", "used", "using", "was",
    "we", "were", "which", "while", "will", "with", "work", "would",
}

_THEME_CATEGORIES = ("limitations", "future_work")
_CAVEAT = (
    "Recurring themes indicate similar wording across multiple papers only; "
    "they are candidate themes, not confirmed research gaps."
)


def _tokenize(text: str) -> Set[str]:
    """Extract normalized content tokens for lightweight similarity comparison."""
    # Preserve short-prefix hyphenated ML terms such as "q-learning" or "u-net".
    hyphenated = re.findall(r"\b[a-z0-9]+-[a-z0-9]+\b", text.lower())
    words = re.findall(r"[a-z0-9]+", text.lower())
    tokens = {w for w in words if len(w) > 2 and w not in _STOPWORDS}
    for term in hyphenated:
        left, right = term.split("-", 1)
        if len(left) <= 2 or len(right) <= 2:
            tokens.add(term)
            tokens.discard(right)
            tokens.discard(left)
    return tokens


def _jaccard_similarity(tokens_a: Set[str], tokens_b: Set[str]) -> float:
    """Compute Jaccard similarity between two token sets."""
    if not tokens_a or not tokens_b:
        return 0.0
    union = tokens_a | tokens_b
    return len(tokens_a & tokens_b) / len(union)


def _validate_item(item: Any, paper_id: str, category: str) -> Dict[str, Any]:
    """Validate and copy a single normalized claim item with paper_id attached."""
    if not isinstance(item, dict):
        raise TypeError(
            f"Expected dict in {paper_id!r}[{category!r}], got {type(item).__name__}."
        )
    statement = item.get("statement")
    if not isinstance(statement, str) or not statement.strip():
        raise ValueError(f"Item in {paper_id!r}[{category!r}] missing non-empty 'statement'.")
    evidence = item.get("evidence")
    if not isinstance(evidence, str) or not evidence.strip():
        raise ValueError(f"Item in {paper_id!r}[{category!r}] missing non-empty 'evidence'.")
    page = item.get("page")
    if page is not None and (isinstance(page, bool) or not isinstance(page, int) or page < 1):
        raise ValueError(f"Invalid page {page!r} in {paper_id!r}[{category!r}].")
    section = item.get("section")
    section_val = section if isinstance(section, str) and section.strip() else "unknown"

    return {
        "paper_id": paper_id,
        "claim_type": item.get("claim_type") or ("limitation" if category == "limitations" else "future_work"),
        "statement": statement,
        "evidence": evidence,
        "page": page,
        "section": section_val,
    }


def _cluster_statements(
    entries: List[Dict[str, Any]],
    similarity_threshold: float,
    min_papers: int,
) -> List[Dict[str, Any]]:
    """Greedily group related statements by token Jaccard similarity."""
    clusters: List[Dict[str, Any]] = []

    for entry in entries:
        tokens = _tokenize(entry["statement"])
        best_idx = -1
        best_sim = -1.0

        for idx, cluster in enumerate(clusters):
            sim = _jaccard_similarity(tokens, cluster["_tokens"])
            if sim >= similarity_threshold and sim > best_sim:
                best_sim = sim
                best_idx = idx

        if best_idx >= 0:
            clusters[best_idx]["items"].append(entry)
            clusters[best_idx]["_tokens"] |= tokens
        else:
            clusters.append({"_tokens": set(tokens), "items": [entry]})

    themes: List[Dict[str, Any]] = []
    for idx, cluster in enumerate(clusters, start=1):
        items = cluster["items"]
        paper_ids = sorted({item["paper_id"] for item in items})
        paper_count = len(paper_ids)
        is_recurring = paper_count >= min_papers
        themes.append({
            "theme_id": f"THEME_{idx:03d}",
            "status": "candidate_recurring_theme" if is_recurring else "single_paper_observation",
            "is_recurring": is_recurring,
            "paper_count": paper_count,
            "supporting_papers": paper_ids,
            "representative_statement": items[0]["statement"],
            "shared_keywords": sorted(cluster["_tokens"])[:10],
            "items": items,
        })

    themes.sort(key=lambda t: (-t["paper_count"], -len(t["items"]), t["theme_id"]))
    return themes


def compare_normalized_claims(
    papers_claims: Dict[str, Dict[str, List[Dict[str, Any]]]],
    similarity_threshold: float = 0.35,
    min_papers: int = 2,
) -> Dict[str, Any]:
    """Compare normalized claims across multiple papers.

    Args:
        papers_claims: Mapping ``paper_id -> {"limitations": [...], "future_work": [...], ...}``.
        similarity_threshold: Minimum Jaccard token similarity (0.0 < threshold <= 1.0) to group items.
        min_papers: Minimum distinct supporting papers for ``is_recurring = True`` (>= 2).

    Returns:
        Dict with ``limitation_themes``, ``future_work_themes``, ``recurring_limitations``,
        ``recurring_future_work``, ``papers_compared``, and an explicit ``caveat``.
    """
    if not isinstance(papers_claims, dict):
        raise TypeError(f"Expected papers_claims to be a dict, got {type(papers_claims).__name__}.")
    if isinstance(similarity_threshold, bool) or not (0.0 < similarity_threshold <= 1.0):
        raise ValueError("similarity_threshold must be a float in (0.0, 1.0].")
    if isinstance(min_papers, bool) or not isinstance(min_papers, int) or min_papers < 2:
        raise ValueError("min_papers must be an integer >= 2.")

    grouped_entries: Dict[str, List[Dict[str, Any]]] = {cat: [] for cat in _THEME_CATEGORIES}
    paper_ids = sorted(papers_claims.keys())

    for paper_id in paper_ids:
        if not isinstance(paper_id, str) or not paper_id.strip():
            raise ValueError(f"Invalid paper_id: {paper_id!r}. Expected non-empty str.")
        claims = papers_claims[paper_id]
        if not isinstance(claims, dict):
            raise TypeError(f"Expected dict of claims for paper {paper_id!r}, got {type(claims).__name__}.")

        for cat in _THEME_CATEGORIES:
            raw_items = claims.get(cat, [])
            if raw_items is None:
                continue
            if not isinstance(raw_items, list):
                raise TypeError(f"Expected list for {paper_id!r}[{cat!r}].")
            for item in raw_items:
                grouped_entries[cat].append(_validate_item(item, paper_id, cat))

    limitation_themes = _cluster_statements(
        grouped_entries["limitations"], similarity_threshold, min_papers
    )
    future_work_themes = _cluster_statements(
        grouped_entries["future_work"], similarity_threshold, min_papers
    )

    return {
        "papers_compared": paper_ids,
        "paper_count": len(paper_ids),
        "similarity_threshold": similarity_threshold,
        "min_papers_for_recurring": min_papers,
        "limitation_themes": limitation_themes,
        "future_work_themes": future_work_themes,
        "recurring_limitations": [t for t in limitation_themes if t["is_recurring"]],
        "recurring_future_work": [t for t in future_work_themes if t["is_recurring"]],
        "caveat": _CAVEAT,
    }
