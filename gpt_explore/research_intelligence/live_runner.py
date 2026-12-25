"""CLI and reusable runner connecting ChromaDB + OpenAlex retrieval to LLM assessments."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import sys
import time
from typing import Any

from .agent_nodes import assess_all_llm
from .fact_bridge import (
    DEFAULT_FACT_CACHE_DIR,
    collect_novelty_signals,
    extract_or_load_facts,
    format_facts_for_prompt,
    split_models_by_role,
)
from .report_builder import render_comparison_matrix
from .retrieval_engine import (
    RetrievalCache,
    bm25_search,
    diversify_evidence,
    reciprocal_rank_fusion,
    rerank_evidence,
)

BASE_DIR = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = BASE_DIR / "scripts"
VECTOR_DB_DIR = BASE_DIR / "storage" / "vector_db"
REPORTS_DIR = BASE_DIR / "storage" / "reports"

PREFERRED_COLLECTION = "ai_ml_papers_v2"
FALLBACK_COLLECTION = "ai_ml_papers"

# Lazy module-level singletons to avoid reloading heavy models on repeat API requests.
_EMBEDDING_SERVICE: Any = None
_CHROMA_CLIENT: Any = None
_VECTOR_SERVICE: Any = None
_RETRIEVAL_CACHE = RetrievalCache()


def _get_embedding_service() -> Any:
    global _EMBEDDING_SERVICE
    if _EMBEDDING_SERVICE is None:
        scripts_path = str(SCRIPTS_DIR)
        if scripts_path not in sys.path:
            sys.path.insert(0, scripts_path)
        from embedding_service import EmbeddingService

        _EMBEDDING_SERVICE = EmbeddingService()
    return _EMBEDDING_SERVICE


def _get_chroma_client(db_dir: Path = VECTOR_DB_DIR) -> Any:
    global _CHROMA_CLIENT
    if _CHROMA_CLIENT is None:
        import chromadb

        _CHROMA_CLIENT = chromadb.PersistentClient(path=str(db_dir))
    return _CHROMA_CLIENT


def _get_vector_service(db_dir: Path = VECTOR_DB_DIR) -> Any:
    global _VECTOR_SERVICE
    if _VECTOR_SERVICE is None:
        scripts_path = str(SCRIPTS_DIR)
        if scripts_path not in sys.path:
            sys.path.insert(0, scripts_path)
        from vector_service import VectorService

        _VECTOR_SERVICE = VectorService(str(db_dir))
    return _VECTOR_SERVICE


def _list_collection_names(db_dir: Path) -> list[str]:
    """Return existing ChromaDB collection names at ``db_dir``."""
    import chromadb

    client = chromadb.PersistentClient(path=str(db_dir))
    collections = client.list_collections()
    names: list[str] = []
    for col in collections:
        name = getattr(col, "name", col)
        if isinstance(name, str):
            names.append(name)
    return names


def resolve_collection_name(
    requested: str | None = None,
    db_dir: Path = VECTOR_DB_DIR,
) -> str:
    """Resolve the active ChromaDB collection with v2 -> v1 fallback."""
    if requested and requested.strip():
        return requested.strip()

    if not db_dir.exists():
        return FALLBACK_COLLECTION

    try:
        names = _list_collection_names(db_dir)
    except Exception:
        return FALLBACK_COLLECTION

    if PREFERRED_COLLECTION in names:
        return PREFERRED_COLLECTION
    return FALLBACK_COLLECTION


def retrieve_chromadb_evidence(
    idea: str,
    top_k: int = 8,
    collection: str | None = None,
) -> list[dict[str, Any]]:
    """Retrieve top-K relevant paper chunks from the local ChromaDB index."""
    if not VECTOR_DB_DIR.exists():
        print(f"[warn] ChromaDB directory not found at {VECTOR_DB_DIR}; skipping local retrieval.")
        return []

    scripts_path = str(SCRIPTS_DIR)
    if scripts_path not in sys.path:
        sys.path.insert(0, scripts_path)

    from embedding_service import EmbeddingService
    import chromadb

    active_collection = resolve_collection_name(collection, db_dir=VECTOR_DB_DIR)
    print(f"[info] Using ChromaDB collection: {active_collection}")

    embedding_service = _get_embedding_service()
    if active_collection == FALLBACK_COLLECTION:
        chroma_collection = _get_vector_service(VECTOR_DB_DIR).collection
    else:
        client = _get_chroma_client(VECTOR_DB_DIR)
        chroma_collection = client.get_or_create_collection(
            name=active_collection,
            metadata={"hnsw:space": "cosine"},
        )

    query_embedding = embedding_service.encode(idea)
    results = chroma_collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
    )

    documents = (results.get("documents") or [[]])[0]
    metadatas = (results.get("metadatas") or [[]])[0]
    distances = (results.get("distances") or [[]])[0]

    evidence: list[dict[str, Any]] = []
    for doc, meta, dist in zip(documents, metadatas, distances):
        meta = meta or {}
        paper_id = str(meta.get("paper_id") or "").strip()
        if not paper_id:
            continue
        page_raw = meta.get("page")
        page = int(page_raw) if isinstance(page_raw, (int, float)) else None
        evidence.append(
            {
                "paper_id": paper_id,
                "page": page,
                "chunk_id": meta.get("chunk_id"),
                "section": meta.get("section"),
                "source": "chromadb",
                "similarity": round((1.0 - float(dist)) * 100.0, 2),
                "text": doc,
            }
        )
    return evidence


def _reconstruct_abstract(inverted_index: dict[str, list[int]] | None) -> str:
    """Reconstruct plain-text abstract from OpenAlex abstract_inverted_index."""
    if not inverted_index:
        return ""
    positions: dict[int, str] = {}
    for word, indices in inverted_index.items():
        for idx in indices:
            positions[idx] = word
    return " ".join(positions[i] for i in sorted(positions))


_OPENALEX_FILLER_WORDS = frozenset(
    {
        "a", "an", "the", "and", "or", "but", "of", "in", "on", "at", "to",
        "for", "with", "by", "from", "as", "into", "over", "about", "is", "are",
        "was", "were", "be", "been", "this", "that", "these", "those", "it",
        "its", "their", "our", "we", "can", "may", "pdf", "assess", "uploaded",
        "upload", "paper", "file", "document", "draft", "manuscript",
    }
)


def _build_openalex_query(idea: str, max_chars: int = 120, max_words: int = 12) -> str:
    """Build a concise OpenAlex search query from a raw idea or title+abstract string."""
    collapsed = " ".join(str(idea or "").split())
    if not collapsed:
        return ""

    # Strip common document file extensions before sentence splitting (e.g., BioLens_Journal.pdf).
    collapsed = re.sub(r"\.(?:pdf|docx?|txt|tex)\b", " ", collapsed, flags=re.IGNORECASE)

    # Prefer the title / first sentence when the input contains a sentence break or is long.
    first_sentence = re.split(r"(?<=[.!?])\s+|\n+", collapsed, maxsplit=1)[0].strip()
    candidate = first_sentence if len(first_sentence) >= 4 else collapsed

    # Replace underscores, hyphens, and excess punctuation with spaces.
    cleaned = re.sub(r"[_-]+", " ", candidate)
    cleaned = re.sub(r"[^\w\s]", " ", cleaned)

    words = [
        w for w in cleaned.split()
        if w and w.lower() not in _OPENALEX_FILLER_WORDS
    ]
    if not words:
        words = [w for w in cleaned.split() if w and w.lower() != "pdf"]
    if len(words) > max_words:
        words = words[:max_words]
    query = " ".join(words).strip()

    if len(query) > max_chars:
        truncated = query[:max_chars].rstrip()
        if " " in truncated:
            truncated = truncated.rsplit(" ", 1)[0]
        query = truncated.strip() or query[:max_chars].strip()
    return query


def _fetch_openalex_works(
    query: str,
    max_results: int,
    api_key: str,
    mailto: str,
    user_agent: str,
) -> list[dict[str, Any]] | None:
    """Execute one OpenAlex works search; return list of works, or None on HTTP/network error."""
    params: dict[str, Any] = {
        "search": query,
        "per-page": max_results,
        "sort": "relevance_score:desc",
    }
    if api_key:
        params["api_key"] = api_key
    if mailto:
        params["mailto"] = mailto

    try:
        import requests

        response = requests.get(
            "https://api.openalex.org/works",
            params=params,
            headers={"User-Agent": user_agent},
            timeout=15,
        )
        if response.status_code != 200:
            print(
                f"[warn] OpenAlex returned HTTP {response.status_code} "
                f"(query_len={len(query)})."
            )
            return None
        payload = response.json()
    except Exception as exc:
        safe_err = re.sub(r"(api_key=)[^&\s'\"]+", r"\1***", str(exc))
        print(f"[warn] OpenAlex lookup skipped ({safe_err}; query_len={len(query)}).")
        return None

    return payload.get("results") or []


def retrieve_openalex_evidence(idea: str, max_results: int = 5) -> list[dict[str, Any]]:
    """Query the public OpenAlex API with a 24h TTL cache and graceful offline fallback."""
    query = _build_openalex_query(idea)
    if not query:
        print("[info] OpenAlex lookup skipped (empty query after trimming).")
        return []

    cached = _RETRIEVAL_CACHE.get("openalex", query, max_results)
    if cached is not None:
        return cached

    api_key = (os.getenv("OPENALEX_API_KEY") or "").strip()
    mailto = (os.getenv("OPENALEX_EMAIL") or "").strip()
    user_agent = f"ResearchHub/1.0 (mailto:{mailto})" if mailto else "ResearchHub/1.0"

    results = _fetch_openalex_works(query, max_results, api_key, mailto, user_agent)
    if results is None:
        return []

    if not results:
        print(f"[info] OpenAlex returned 0 results for query='{query}'.")
        words = query.split()
        if len(words) > 4:
            fallback_query = " ".join(words[:4])
            print(f"[info] Retrying OpenAlex with shorter query='{fallback_query}'.")
            results = _fetch_openalex_works(
                fallback_query, max_results, api_key, mailto, user_agent
            )
            if results is None:
                return []
            if not results:
                print(f"[info] OpenAlex returned 0 results for query='{fallback_query}'.")
                return []
        else:
            return []

    evidence: list[dict[str, Any]] = []
    for work in results:
        raw_id = str(work.get("id") or "").strip()
        paper_id = raw_id.rsplit("/", 1)[-1] if raw_id else ""
        if not paper_id:
            continue
        title = str(work.get("title") or "").strip()
        abstract = _reconstruct_abstract(work.get("abstract_inverted_index"))
        year = work.get("publication_year")
        combined_text = f"{title}. {abstract}".strip(". ")
        if not combined_text:
            continue
        evidence.append(
            {
                "paper_id": paper_id,
                "page": None,
                "title": title,
                "year": year,
                "doi": work.get("doi"),
                "source": "openalex",
                "text": combined_text,
            }
        )
    if evidence:
        _RETRIEVAL_CACHE.set("openalex", query, max_results, evidence)
    return evidence


def _to_dict(obj: Any) -> dict[str, Any]:
    if hasattr(obj, "model_dump"):
        return obj.model_dump()
    return dict(obj)


def _md_escape_cell(text: Any) -> str:
    return str(text if text is not None else "").replace("|", "\\|").replace("\n", " ").strip()


def _fmt_citation_badge(cit: dict[str, Any]) -> str:
    pid = cit.get("paper_id") or "unknown"
    stance = str(cit.get("stance") or "").strip().lower()
    if stance in {"supports", "contrasts", "mentions"}:
        return f"`{pid}` [{stance}]"
    return f"`{pid}`"


def build_llm_markdown_report(
    idea: str,
    provider: str,
    evidence: list[dict[str, Any]],
    novelty: Any,
    feasibility: Any,
    gaps: Any = None,
    comparison_matrix: list[dict[str, Any]] | None = None,
) -> str:
    """Render a clean, presentation-ready Markdown report from structured LLM assessments."""
    nov = _to_dict(novelty)
    fea = _to_dict(feasibility)
    gap = _to_dict(gaps) if gaps is not None else None

    lines: list[str] = [
        "# Research Intelligence — Assessment Report",
        "",
        "## Executive Summary",
        "",
        f"- **Proposed Idea:** {idea}",
        f"- **LLM Provider:** `{provider}`",
        f"- **Evidence Items Retrieved:** {len(evidence)}",
        f"- **Novelty Score:** **{nov['novelty_score']}/10** (`{nov['novelty_tier']}`)",
        f"- **Feasibility Score:** **{fea['feasibility_score']}/10** (`{fea['overall_feasibility']}`)",
    ]
    if gap is not None:
        lines.append(f"- **Gap Confidence:** `{gap['gap_confidence']}` ({len(gap.get('gaps') or [])} gap(s) identified)")
    lines.extend(
        [
            "",
            "## Novelty Assessment",
        "",
        f"**Core Verdict:** {nov['core_verdict']}",
        "",
        "### Overlap Matrix",
        "",
        "| Dimension | Severity | Explanation | Citations |",
        "| --- | --- | --- | --- |",
    ])

    overlaps = nov.get("overlaps") or []
    if overlaps:
        for item in overlaps:
            cids = ", ".join(_fmt_citation_badge(c) for c in (item.get("citations") or [])) or "—"
            lines.append(
                f"| `{_md_escape_cell(item.get('dimension'))}` "
                f"| `{_md_escape_cell(item.get('severity'))}` "
                f"| {_md_escape_cell(item.get('explanation'))} "
                f"| {cids} |"
            )
    else:
        lines.append("| — | — | No overlaps reported. | — |")

    lines.extend(["", "### Differentiators", ""])
    differentiators = nov.get("differentiators") or []
    lines.extend([f"- {d}" for d in differentiators] if differentiators else ["- None identified."])

    lines.extend(["", "### Positioning Suggestions", ""])
    suggestions = nov.get("positioning_suggestions") or []
    lines.extend([f"- {s}" for s in suggestions] if suggestions else ["- None provided."])

    lines.extend(["", "### Unverified Claims", ""])
    unverified = nov.get("unverified_claims") or []
    lines.extend([f"- {u}" for u in unverified] if unverified else ["- None flagged."])

    lines.extend(
        [
            "",
            "## Feasibility Assessment",
            "",
            f"- **Overall Verdict:** `{fea['overall_feasibility']}`",
            f"- **Estimated Compute:** {fea['estimated_compute']}",
            "",
            "### Missing Specifications",
            "",
        ]
    )
    missing = fea.get("missing_specifications") or []
    lines.extend([f"- {m}" for m in missing] if missing else ["- None identified."])

    lines.extend(
        [
            "",
            "### Feasibility Factors",
            "",
            "| Factor | Rating | Reasoning | Mitigation |",
            "| --- | --- | --- | --- |",
        ]
    )
    factors = fea.get("factors") or []
    if factors:
        for f in factors:
            lines.append(
                f"| `{_md_escape_cell(f.get('factor'))}` "
                f"| `{_md_escape_cell(f.get('rating'))}` "
                f"| {_md_escape_cell(f.get('reasoning'))} "
                f"| {_md_escape_cell(f.get('mitigation'))} |"
            )
    else:
        lines.append("| — | — | No factors reported. | — |")

    lines.extend(["", "### MVP Roadmap", ""])
    roadmap = fea.get("mvp_roadmap") or []
    lines.extend([f"{i}. {step}" for i, step in enumerate(roadmap, start=1)] if roadmap else ["- None provided."])

    if gap is not None:
        lines.extend(
            [
                "",
                "## Research Gaps",
                "",
                f"- **Gap Confidence:** `{gap['gap_confidence']}`",
                f"- **Summary:** {gap['summary']}",
                "",
                "| Gap Type | Severity | Title | Description | Suggested Direction | Citations |",
                "| --- | --- | --- | --- | --- | --- |",
            ]
        )
        gap_items = gap.get("gaps") or []
        if gap_items:
            for g in gap_items:
                cids = ", ".join(_fmt_citation_badge(c) for c in (g.get("citations") or [])) or "—"
                lines.append(
                    f"| `{_md_escape_cell(g.get('gap_type'))}` "
                    f"| `{_md_escape_cell(g.get('severity'))}` "
                    f"| {_md_escape_cell(g.get('title'))} "
                    f"| {_md_escape_cell(g.get('description'))} "
                    f"| {_md_escape_cell(g.get('suggested_direction'))} "
                    f"| {cids} |"
                )
        else:
            lines.append("| — | — | — | No evidence-grounded gaps identified. | — | — |")

        lines.extend(["", "### Corpus Blind Spots", ""])
        blind_spots = gap.get("corpus_blind_spots") or []
        lines.extend([f"- {b}" for b in blind_spots] if blind_spots else ["- None noted."])

    # Collect all verified grounded citations for the appendix.
    collected_citations: list[dict[str, Any]] = []
    seen_citations: set[tuple[str, Any, str]] = set()

    for item in overlaps:
        for c in item.get("citations") or []:
            key = (str(c.get("paper_id")), c.get("page"), str(c.get("evidence")))
            if key not in seen_citations:
                seen_citations.add(key)
                collected_citations.append(c)

    for c in fea.get("corpus_alignment_notes") or []:
        key = (str(c.get("paper_id")), c.get("page"), str(c.get("evidence")))
        if key not in seen_citations:
            seen_citations.add(key)
            collected_citations.append(c)

    if gap is not None:
        for g in gap.get("gaps") or []:
            for c in g.get("citations") or []:
                key = (str(c.get("paper_id")), c.get("page"), str(c.get("evidence")))
                if key not in seen_citations:
                    seen_citations.add(key)
                    collected_citations.append(c)

    if comparison_matrix:
        lines.extend(["", "## Paper Comparison Matrix", ""])
        lines.extend(render_comparison_matrix(comparison_matrix))

    lines.extend(
        [
            "",
            "## Grounded Citations Appendix",
            "",
            "| Paper ID | Page | Stance | Evidence |",
            "| --- | --- | --- | --- |",
        ]
    )
    if collected_citations:
        for c in collected_citations:
            page_str = str(c["page"]) if c.get("page") is not None else "N/A"
            stance_str = str(c.get("stance") or "mentions")
            lines.append(
                f"| `{_md_escape_cell(c.get('paper_id'))}` "
                f"| {page_str} "
                f"| `{_md_escape_cell(stance_str)}` "
                f"| {_md_escape_cell(c.get('evidence'))} |"
            )
    else:
        lines.append("| — | — | — | No verified citations recorded. |")

    return "\n".join(lines) + "\n"


def _is_placeholder_idea(idea: str) -> bool:
    """Return True when ``idea`` looks like a filename placeholder or is too short for retrieval."""
    stripped = " ".join(str(idea or "").split())
    if not stripped:
        return True
    if stripped.lower().startswith("assess uploaded paper:"):
        return True
    return len(stripped) < 40


def _extract_fact_values(items: Any, limit: int = 4) -> list[str]:
    """Pull up to ``limit`` unique non-empty value strings from extracted fact items."""
    values: list[str] = []
    seen: set[str] = set()
    for item in items or []:
        if isinstance(item, dict):
            raw = item.get("value")
        else:
            raw = item
        val = " ".join(str(raw or "").split()).strip()
        if not val:
            continue
        key = val.lower()
        if key in seen:
            continue
        seen.add(key)
        values.append(val)
        if len(values) >= limit:
            break
    return values


def _build_retrieval_query_from_facts(
    paper_facts: dict[str, Any] | None,
    model_roles: dict[str, list[dict[str, Any]]] | None = None,
    novelty_signals: dict[str, list[dict[str, Any]]] | None = None,
    max_chars: int = 320,
) -> str:
    """Build a concise retrieval query from extracted PDF facts for dense/BM25/OpenAlex/rerank."""
    if not isinstance(paper_facts, dict) or not paper_facts:
        return ""

    parts: list[str] = []

    for meta_key in ("title", "topic", "task", "problem"):
        raw = paper_facts.get(meta_key)
        if isinstance(raw, str):
            val = " ".join(raw.split()).strip()
            if val:
                parts.append(val)

    proposed_src = (
        (model_roles or {}).get("proposed")
        or (novelty_signals or {}).get("proposed")
        or paper_facts.get("models_methods")
    )
    proposed = _extract_fact_values(proposed_src, limit=4)
    if proposed:
        parts.append(", ".join(proposed))

    datasets_src = (novelty_signals or {}).get("datasets") or paper_facts.get("datasets")
    datasets = _extract_fact_values(datasets_src, limit=4)
    if datasets:
        parts.append(", ".join(datasets))

    contrib_src = (novelty_signals or {}).get("contributions") or paper_facts.get("contributions")
    contributions = _extract_fact_values(contrib_src, limit=2)
    if contributions:
        parts.append(". ".join(contributions))

    query = ". ".join(p.rstrip(".") for p in parts if p).strip()
    if len(query) > max_chars:
        truncated = query[:max_chars].rstrip()
        if " " in truncated:
            truncated = truncated.rsplit(" ", 1)[0]
        query = truncated.rstrip(".,;:") or query[:max_chars].strip()
    return query


def run_assessment(
    idea: str,
    top_k: int = 15,
    provider: str | None = None,
    collection: str | None = None,
    use_openalex: bool = True,
    max_per_paper: int = 2,
    pdf_path: str | None = None,
) -> dict[str, Any]:
    """Run hybrid retrieval (RRF + optional rerank + diversity cap) + single-call LLM assessment.

    When ``pdf_path`` is supplied, extracts (or loads cached) structured facts via
    ``extract_or_load_facts()`` and attaches ``paper_facts``, ``model_roles``, and
    ``novelty_signals`` to the output while staying fully backward-compatible for
    text-only callers.
    """
    provider_label = provider or os.getenv("LLM_PROVIDER") or "gemini"
    active_collection = resolve_collection_name(collection, db_dir=VECTOR_DB_DIR)
    candidate_k = max(top_k * 2, 25)

    paper_facts: dict[str, Any] | None = None
    model_roles: dict[str, list[dict[str, Any]]] | None = None
    novelty_signals: dict[str, list[dict[str, Any]]] | None = None
    paper_facts_context = ""
    if pdf_path:
        t_facts = time.perf_counter()
        paper_facts = extract_or_load_facts(
            pdf_path,
            provider=provider_label,
            cache_dir=str(DEFAULT_FACT_CACHE_DIR),
        )
        print(f"[timing] extract_or_load_facts: {time.perf_counter() - t_facts:.2f}s")
        model_roles = split_models_by_role(paper_facts)
        novelty_signals = collect_novelty_signals(paper_facts)
        paper_facts_context = format_facts_for_prompt(
            paper_facts,
            model_roles=model_roles,
            novelty_signals=novelty_signals,
        )

    retrieval_query = idea
    if paper_facts is not None and _is_placeholder_idea(idea):
        enriched_query = _build_retrieval_query_from_facts(
            paper_facts,
            model_roles=model_roles,
            novelty_signals=novelty_signals,
        )
        if enriched_query:
            retrieval_query = enriched_query
            print(
                f"[info] Using enriched retrieval query from extracted PDF facts "
                f"(len={len(retrieval_query)}): {retrieval_query}"
            )

    if not use_openalex:
        print("[warn] OpenAlex disabled — novelty score reflects local ChromaDB corpus only.")

    t_ret = time.perf_counter()
    local_evidence = retrieve_chromadb_evidence(
        retrieval_query, top_k=candidate_k, collection=active_collection
    )
    external_evidence = (
        retrieve_openalex_evidence(retrieval_query, max_results=5) if use_openalex else []
    )
    dense_candidates = local_evidence + external_evidence

    bm25_hits = bm25_search(retrieval_query, dense_candidates, top_k=len(dense_candidates))
    fused = reciprocal_rank_fusion(dense_candidates, bm25_hits)
    reranked = rerank_evidence(retrieval_query, fused, top_n=candidate_k)
    combined_evidence = diversify_evidence(reranked, top_k=top_k, max_per_paper=max_per_paper)
    print(f"[timing] retrieval: {time.perf_counter() - t_ret:.2f}s")

    print(
        f"[info] Retrieved {len(local_evidence)} ChromaDB candidate(s) "
        f"from '{active_collection}' + {len(external_evidence)} OpenAlex paper(s) "
        f"-> kept {len(combined_evidence)} diversified evidence item(s) (max_per_paper={max_per_paper})."
    )

    t_llm = time.perf_counter()
    combined = assess_all_llm(
        idea,
        combined_evidence,
        provider=provider,
        paper_facts_context=paper_facts_context,
    )
    print(f"[timing] assess_all_llm: {time.perf_counter() - t_llm:.2f}s")

    novelty_dict = combined.novelty.model_dump()
    feasibility_dict = combined.feasibility.model_dump()
    gaps_dict = combined.gaps.model_dump()
    matrix_rows = list(combined.comparison_matrix or [])
    markdown_report = build_llm_markdown_report(
        idea=idea,
        provider=provider_label,
        evidence=combined_evidence,
        novelty=novelty_dict,
        feasibility=feasibility_dict,
        gaps=gaps_dict,
        comparison_matrix=matrix_rows,
    )

    output: dict[str, Any] = {
        "idea": idea,
        "provider": provider_label,
        "active_collection": active_collection,
        "used_openalex": use_openalex,
        "retrieved_evidence": combined_evidence,
        "novelty_assessment": novelty_dict,
        "feasibility_assessment": feasibility_dict,
        "gaps": gaps_dict,
        "comparison_matrix": matrix_rows,
        "markdown_report": markdown_report,
    }
    if paper_facts is not None:
        output["paper_facts"] = paper_facts
        output["model_roles"] = model_roles
        output["novelty_signals"] = novelty_signals
    return output


def _print_summary(payload: dict[str, Any]) -> None:
    novelty = payload["novelty_assessment"]
    feasibility = payload["feasibility_assessment"]

    print("\n" + "=" * 72)
    print("RESEARCH INTELLIGENCE — LLM ASSESSMENT SUMMARY")
    print("=" * 72)
    print(f"Idea: {payload['idea']}")
    if not payload.get("used_openalex", True):
        print("[warn] OpenAlex disabled — novelty score reflects local ChromaDB corpus only.")
    print(
        f"Provider: {payload['provider']} | Collection: {payload['active_collection']} "
        f"| Evidence items: {len(payload['retrieved_evidence'])}"
    )

    print("\n--- NOVELTY ASSESSMENT ---")
    print(f"Score: {novelty['novelty_score']}/10 | Tier: {novelty['novelty_tier']}")
    print(f"Verdict: {novelty['core_verdict']}")
    if novelty["overlaps"]:
        print("Overlaps:")
        for item in novelty["overlaps"]:
            cids = ", ".join(c["paper_id"] for c in item["citations"]) or "none"
            print(f"  - [{item['dimension']}] ({item['severity']}) {item['explanation']} [citations: {cids}]")
    if novelty["differentiators"]:
        print("Differentiators:")
        for d in novelty["differentiators"]:
            print(f"  - {d}")
    if novelty["positioning_suggestions"]:
        print("Positioning Suggestions:")
        for s in novelty["positioning_suggestions"]:
            print(f"  - {s}")
    if novelty["unverified_claims"]:
        print("Unverified Claims:")
        for u in novelty["unverified_claims"]:
            print(f"  - {u}")

    print("\n--- FEASIBILITY ASSESSMENT ---")
    print(f"Score: {feasibility['feasibility_score']}/10 | Overall: {feasibility['overall_feasibility']}")
    print(f"Estimated Compute: {feasibility['estimated_compute']}")
    if feasibility["missing_specifications"]:
        print("Missing Specifications:")
        for m in feasibility["missing_specifications"]:
            print(f"  - {m}")
    if feasibility["factors"]:
        print("Factors:")
        for f in feasibility["factors"]:
            print(f"  - [{f['factor']}] ({f['rating']}) {f['reasoning']} | Mitigation: {f['mitigation']}")
    if feasibility["mvp_roadmap"]:
        print("MVP Roadmap:")
        for step in feasibility["mvp_roadmap"]:
            print(f"  - {step}")
    if feasibility["corpus_alignment_notes"]:
        print("Corpus Alignment Notes:")
        for note in feasibility["corpus_alignment_notes"]:
            print(f"  - [{note['paper_id']}] {note['evidence']}")

    gaps = payload.get("gaps")
    if gaps:
        print("\n--- RESEARCH GAPS ---")
        print(f"Confidence: {gaps['gap_confidence']} | Summary: {gaps['summary']}")
        for g in gaps.get("gaps") or []:
            cids = ", ".join(c["paper_id"] for c in (g.get("citations") or [])) or "none"
            print(f"  - [{g['gap_type']}] ({g['severity']}) {g['title']}: {g['description']} [citations: {cids}]")
        if gaps.get("corpus_blind_spots"):
            print("Corpus Blind Spots:")
            for b in gaps["corpus_blind_spots"]:
                print(f"  - {b}")
    print("=" * 72)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run LLM-backed novelty and feasibility assessment on a research idea."
    )
    parser.add_argument("--idea", required=True, help="Proposed research idea text.")
    parser.add_argument("--top-k", type=int, default=15, help="Number of diversified evidence items to keep.")
    parser.add_argument("--max-per-paper", type=int, default=2, help="Maximum chunks retained per paper_id.")
    parser.add_argument(
        "--provider",
        choices=["gemini", "groq", "ollama"],
        default=None,
        help="LLM provider override (defaults to LLM_PROVIDER env var or 'gemini').",
    )
    parser.add_argument(
        "--collection",
        default=None,
        help="ChromaDB collection override (defaults to ai_ml_papers_v2 if present, else ai_ml_papers).",
    )
    parser.add_argument(
        "--no-openalex",
        action="store_true",
        help="Skip external OpenAlex lookup and use ChromaDB evidence only.",
    )
    parser.add_argument(
        "--pdf",
        default=None,
        help="Optional PDF path to extract/load cached structured facts via fact_bridge.",
    )
    parser.add_argument(
        "--save",
        action="store_true",
        help="Save both JSON and Markdown reports under storage/reports/.",
    )
    args = parser.parse_args(argv)

    payload = run_assessment(
        idea=args.idea,
        top_k=args.top_k,
        provider=args.provider,
        collection=args.collection,
        use_openalex=not args.no_openalex,
        max_per_paper=args.max_per_paper,
        pdf_path=args.pdf,
    )

    _print_summary(payload)

    if args.save:
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        json_path = REPORTS_DIR / f"ri_assessment_{stamp}.json"
        md_path = REPORTS_DIR / f"ri_assessment_{stamp}.md"
        json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        md_path.write_text(payload["markdown_report"], encoding="utf-8")
        print(f"\n[saved] {json_path}")
        print(f"[saved] {md_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
