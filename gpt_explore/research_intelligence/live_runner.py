"""CLI and reusable runner connecting ChromaDB + OpenAlex retrieval to LLM assessments."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import threading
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
    warmup_reranker,
)

BASE_DIR = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = BASE_DIR / "scripts"
VECTOR_DB_DIR = BASE_DIR / "storage" / "vector_db"
REPORTS_DIR = BASE_DIR / "storage" / "reports"
CORPUS_METADATA_CSV = BASE_DIR / "dataset" / "metadata" / "papers.csv"

PREFERRED_COLLECTION = "ai_ml_papers_v2"
FALLBACK_COLLECTION = "ai_ml_papers"
RI_ASSESS_CACHE_VERSION = os.getenv("RI_ASSESS_CACHE_VERSION", "v9")
OPENALEX_LOW_RELEVANCE_THRESHOLD = 0.25
OPENALEX_SECOND_PASS_THRESHOLD = 0.30
SELF_MATCH_TITLE_JACCARD = 0.85
SELF_MATCH_SHINGLE_CONTAINMENT = 0.70
SELF_MATCH_SHINGLE_N = 5


def build_assessment_cache_key(
    mode: str,
    idea: str,
    provider: str | None = None,
    collection: str | None = None,
    use_openalex: bool = True,
    pdf_sha256: str | None = None,
    paper_id: str | None = None,
    cache_version: str | None = None,
) -> str:
    """Build a deterministic SHA-256 cache key for full assessment outputs."""
    norm_mode = (mode or "abstract_only").strip().lower()
    norm_idea = " ".join(str(idea or "").split()).strip().lower()
    # Ignore filename-only placeholder labels when caching PDF assessments so renames hit cache.
    if norm_mode == "full_pdf" and norm_idea.startswith("assess uploaded paper:"):
        norm_idea = ""
    identifier = (
        (pdf_sha256 or "").strip().lower()
        if norm_mode == "full_pdf" and pdf_sha256
        else (paper_id or "").strip() or norm_idea
    )
    resolved_provider = (provider or os.getenv("LLM_PROVIDER") or "gemini").strip().lower()
    resolved_collection = (collection or "").strip()
    version = (cache_version or RI_ASSESS_CACHE_VERSION).strip()
    raw = "|".join(
        [
            norm_mode,
            identifier,
            norm_idea,
            resolved_provider,
            resolved_collection,
            str(bool(use_openalex)).lower(),
            version,
        ]
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()

# Thread-safe module-level singletons to avoid reloading heavy models on repeat/concurrent requests.
_EMBEDDING_LOCK = threading.Lock()
_CHROMA_LOCK = threading.Lock()
_VECTOR_LOCK = threading.Lock()
_EMBEDDING_SERVICE: Any = None
_CHROMA_CLIENT: Any = None
_VECTOR_SERVICE: Any = None
_CORPUS_METADATA: dict[str, dict[str, Any]] | None = None
_RETRIEVAL_CACHE = RetrievalCache()


def _clean_metadata_value(value: Any) -> str:
    text = str(value if value is not None else "").strip()
    if not text or text.lower() in {"null", "none", "n/a", "nan"}:
        return ""
    return text


def _load_corpus_metadata(csv_path: Path | None = None) -> dict[str, dict[str, Any]]:
    """Load real paper metadata (title, year, doi, url) from papers.csv, cached per process."""
    global _CORPUS_METADATA
    use_cache = csv_path is None
    if use_cache and _CORPUS_METADATA is not None:
        return _CORPUS_METADATA

    target = CORPUS_METADATA_CSV if csv_path is None else Path(csv_path)
    loaded: dict[str, dict[str, Any]] = {}
    if target.is_file():
        try:
            with target.open("r", encoding="utf-8-sig", newline="") as fh:
                reader = csv.DictReader(fh)
                for row in reader:
                    paper_id = _clean_metadata_value(row.get("paper_id"))
                    if not paper_id:
                        continue
                    year_raw = _clean_metadata_value(row.get("year"))
                    year_val: int | str | None = (
                        int(year_raw) if year_raw.isdigit() else (year_raw or None)
                    )
                    doi = _clean_metadata_value(row.get("doi"))
                    url = _clean_metadata_value(row.get("openalex_id")) or doi
                    title = _clean_metadata_value(row.get("title"))
                    entry: dict[str, Any] = {}
                    if title:
                        entry["title"] = title
                    if year_val is not None:
                        entry["year"] = year_val
                    if doi:
                        entry["doi"] = doi
                    if url:
                        entry["url"] = url
                    if entry:
                        loaded[paper_id] = entry
        except Exception as exc:
            print(f"[warn] Could not read corpus metadata at {target}: {exc}")

    if use_cache:
        _CORPUS_METADATA = loaded
    return loaded


def _get_embedding_service() -> Any:
    """Thread-safe lazy singleton for EmbeddingService (SentenceTransformer)."""
    global _EMBEDDING_SERVICE
    if _EMBEDDING_SERVICE is not None:
        return _EMBEDDING_SERVICE

    with _EMBEDDING_LOCK:
        if _EMBEDDING_SERVICE is None:
            scripts_path = str(SCRIPTS_DIR)
            if scripts_path not in sys.path:
                sys.path.insert(0, scripts_path)
            from embedding_service import EmbeddingService

            _EMBEDDING_SERVICE = EmbeddingService()
    return _EMBEDDING_SERVICE


def _get_chroma_client(db_dir: Path = VECTOR_DB_DIR) -> Any:
    """Thread-safe lazy singleton for the persistent ChromaDB client."""
    global _CHROMA_CLIENT
    if _CHROMA_CLIENT is not None:
        return _CHROMA_CLIENT

    with _CHROMA_LOCK:
        if _CHROMA_CLIENT is None:
            import chromadb

            _CHROMA_CLIENT = chromadb.PersistentClient(path=str(db_dir))
    return _CHROMA_CLIENT


def _get_vector_service(db_dir: Path = VECTOR_DB_DIR) -> Any:
    """Thread-safe lazy singleton for VectorService."""
    global _VECTOR_SERVICE
    if _VECTOR_SERVICE is not None:
        return _VECTOR_SERVICE

    with _VECTOR_LOCK:
        if _VECTOR_SERVICE is None:
            scripts_path = str(SCRIPTS_DIR)
            if scripts_path not in sys.path:
                sys.path.insert(0, scripts_path)
            from vector_service import VectorService

            _VECTOR_SERVICE = VectorService(str(db_dir))
    return _VECTOR_SERVICE


def warmup_retrieval_models() -> dict[str, bool]:
    """Eagerly load the embedding and reranker singletons once at server startup."""
    status = {"embedding_loaded": False, "reranker_loaded": False}
    try:
        status["embedding_loaded"] = _get_embedding_service() is not None
    except Exception as exc:
        print(f"[warn] Embedding model warmup skipped ({exc}).")
    try:
        status["reranker_loaded"] = warmup_reranker()
    except Exception as exc:
        print(f"[warn] Reranker model warmup skipped ({exc}).")
    return status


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

    corpus_metadata = _load_corpus_metadata()
    evidence: list[dict[str, Any]] = []
    for doc, meta, dist in zip(documents, metadatas, distances):
        meta = meta or {}
        paper_id = str(meta.get("paper_id") or "").strip()
        if not paper_id:
            continue
        page_raw = meta.get("page") if meta.get("page") is not None else meta.get("page_number")
        page = int(page_raw) if isinstance(page_raw, (int, float)) else (int(str(page_raw).strip()) if str(page_raw or "").strip().isdigit() else None)
        fallback = corpus_metadata.get(paper_id, {})
        title = _clean_metadata_value(meta.get("title") or meta.get("paper_title")) or fallback.get("title", "")
        year_raw = meta.get("year")
        year: Any = None
        if isinstance(year_raw, (int, float)):
            year = int(year_raw)
        elif _clean_metadata_value(year_raw).isdigit():
            year = int(_clean_metadata_value(year_raw))
        else:
            year = fallback.get("year")
        doi = (
            _clean_metadata_value(meta.get("doi") or meta.get("DOI") or meta.get("paper_doi"))
            or fallback.get("doi", "")
        )
        url = (
            _clean_metadata_value(meta.get("url") or meta.get("landing_url"))
            or fallback.get("url", "")
        )
        item: dict[str, Any] = {
            "paper_id": paper_id,
            "page": page,
            "chunk_id": meta.get("chunk_id"),
            "section": meta.get("section"),
            "source": "chromadb",
            "similarity": round((1.0 - float(dist)) * 100.0, 2),
            "text": doc,
        }
        if title:
            item["title"] = title
        if year is not None:
            item["year"] = year
        if doi:
            item["doi"] = doi
        if url:
            item["url"] = url
        evidence.append(item)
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
        "was", "were", "be", "been", "being", "this", "that", "these", "those",
        "it", "its", "their", "our", "we", "you", "your", "only", "look", "once",
        "can", "may", "will", "using", "used", "use", "via", "based", "toward",
        "towards", "across", "within", "without", "between", "through", "such",
        "new", "novel", "proposed", "propose", "proposes", "present", "presents",
        "presented", "introduce", "introduces", "introduced", "demonstrate",
        "demonstrates", "evaluates", "evaluate", "evaluated", "method", "methods",
        "model", "models", "approach", "approaches", "framework", "frameworks",
        "system", "systems", "pipeline", "pipelines", "tool", "tools", "platform",
        "application", "applications", "study", "paper", "journal", "article",
        "conference", "proceedings", "preprint", "pdf", "assess", "uploaded",
        "upload", "file", "document", "draft", "manuscript", "automated",
        "automatic", "real", "time", "improved", "improve", "improves",
        "effective", "efficient", "comprehensive", "performance", "results",
        "result", "evaluation", "metric", "metrics", "dataset", "datasets",
        "benchmark", "benchmarks", "high", "low", "better", "state", "art",
        "survey", "review", "overview", "analysis", "learning", "neural",
        "network", "networks", "llm", "llms", "ai", "ml", "task", "tasks",
        "under", "above", "below", "during", "before", "after", "while",
        "problem", "problems", "score", "scores", "accuracy", "precision",
        "recall", "loss", "error", "f1", "auc", "rmse", "mae", "bleu", "rouge",
        "map", "iou", "experiment", "experiments", "experimental", "compared",
        "compare", "comparison", "baseline", "baselines", "achieve", "achieves",
        "achieved", "outperforms", "outperform", "significant", "significantly",
        "show", "shows", "shown", "large", "small", "fast", "general", "deep",
        "machine", "data", "first", "second", "third", "phase", "final", "research",
    }
)


def _is_bare_abbreviation(token: str) -> bool:
    """Return True for short all-caps abbreviations such as 'LLM', 'CNN', or 'API'."""
    return len(token) <= 4 and token.isupper() and token.isalpha()


def _extract_distinctive_phrases(
    text: str,
    excluded_tokens: set[str],
    max_phrase_len: int = 4,
    max_phrases: int = 3,
) -> list[str]:
    """Extract highest-information contiguous non-filler phrases domain-agnostically."""
    stripped = _strip_parenthetical_noise(text)
    segments = re.split(r"[,;:|/•\n]+|\.(?:\s+|$)", stripped)
    scored: list[tuple[int, int, str]] = []
    seen: set[str] = set()

    for seg_idx, seg in enumerate(segments):
        raw_words = re.findall(r"[A-Za-z0-9][A-Za-z0-9_-]*", seg)
        # Keep runs of non-filler words separated by stop/filler words.
        run: list[str] = []

        def _flush_run(tokens: list[str]) -> None:
            if not tokens:
                return
            for start in range(0, len(tokens)):
                window = tokens[start : start + max_phrase_len]
                if not window:
                    continue
                if len(window) == 1 and _is_bare_abbreviation(window[0]):
                    continue
                phrase = " ".join(window)
                key = phrase.lower()
                if key in seen:
                    continue
                seen.add(key)
                # Score multi-word specificity + informative token length.
                info_score = len(window) * 10 + sum(min(len(w), 12) for w in window)
                scored.append((info_score, -seg_idx, phrase))

        for w in raw_words:
            clean_w = w.strip("_-")
            low = clean_w.lower()
            if (
                len(clean_w) < 2
                or low.isdigit()
                or low in _OPENALEX_FILLER_WORDS
                or low in excluded_tokens
            ):
                _flush_run(run)
                run = []
                continue
            run.append(clean_w)
        _flush_run(run)

    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return [phrase for _, _, phrase in scored[:max_phrases]]


def _extract_named_entities(text: str, excluded_tokens: set[str], max_items: int = 3) -> list[str]:
    """Extract capitalized/named dataset, benchmark, or method tokens (excluding filler/brands).

    Ignores plain sentence-initial TitleCase words (e.g., 'Evaluated', 'Benchmarked')
    unless they contain internal capitals, digits, underscores, or hyphens.
    """
    stripped = _strip_parenthetical_noise(text)
    candidates: list[str] = []
    seen: set[str] = set()
    raw_matches = list(re.finditer(r"[A-Za-z][A-Za-z0-9_-]{1,28}", stripped))
    for idx, match in enumerate(raw_matches):
        tok = match.group(0).strip("_-")
        low = tok.lower()
        if not tok or low.isdigit() or low in _OPENALEX_FILLER_WORDS or low in excluded_tokens:
            continue
        has_special_shape = (
            any(ch.isupper() for ch in tok[1:])
            or any(ch.isdigit() for ch in tok)
            or "_" in tok
            or "-" in tok
        )
        is_mid_sentence_cap = idx > 0 and tok[0].isupper()
        if not (has_special_shape or is_mid_sentence_cap):
            continue
        if low in seen:
            continue
        seen.add(low)
        candidates.append(tok)
        if len(candidates) >= max_items:
            break
    return candidates


def _extract_claim_texts(
    paper_facts: dict[str, Any] | None,
    input_claims: list[dict[str, Any]] | None,
    category: str,
    fact_key: str,
) -> list[str]:
    """Collect text entries from both paper_facts[fact_key] and matching input_claims."""
    items: list[str] = []
    seen: set[str] = set()

    def _add(val: Any) -> None:
        raw = val.get("value") if isinstance(val, dict) else (val.get("text") if isinstance(val, dict) else val)
        text = " ".join(str(raw or "").split()).strip()
        if text and text.lower() not in seen:
            seen.add(text.lower())
            items.append(text)

    if isinstance(paper_facts, dict):
        for entry in paper_facts.get(fact_key) or []:
            _add(entry)
    for claim in input_claims or []:
        if isinstance(claim, dict) and str(claim.get("category") or "").strip().lower() == category:
            text = " ".join(str(claim.get("text") or "").split()).strip()
            if text and text.lower() not in seen:
                seen.add(text.lower())
                items.append(text)
    return items


def _strip_parenthetical_noise(text: str) -> str:
    """Remove file extensions, parenthetical acronym expansions, and numeric values."""
    cleaned = re.sub(r"\.(?:pdf|docx?|txt|tex)\b", " ", str(text or ""), flags=re.IGNORECASE)
    # Drop parenthetical groups like "(You Only Look Once)" or "(p. 4)".
    cleaned = re.sub(r"\([^)]*\)", " ", cleaned)
    cleaned = re.sub(r"\[[^\]]*\]", " ", cleaned)
    # Strip trailing metric scores such as ": 98.12%" or "= 0.87".
    cleaned = re.sub(r"[:=]\s*[\d.,]+%?", " ", cleaned)
    return cleaned


def _is_coined_brand_token(token: str) -> bool:
    """Return True only for CamelCase / coined identifiers like 'BioLens' or 'QuantaSim'."""
    if len(token) < 3 or token.isupper() or token.islower():
        return False
    # Mixed case with an internal capital (e.g., BioLens, QuantaSim, GraphRAG) — not plain TitleCase words.
    return bool(re.search(r"[a-z][A-Z]", token))


def _extract_brand_tokens(
    paper_facts: dict[str, Any] | None = None,
    fallback_query: str = "",
    raw_idea: str = "",
) -> set[str]:
    """Identify the uploaded paper's own coined project/brand prefix domain-agnostically.

    Never blacklists ordinary words from descriptive multi-word filenames such as
    'Phase 2 Plagiarism Detection in arXiv.pdf'.
    """
    brands: set[str] = set()

    for source_text in (raw_idea, fallback_query):
        text = " ".join(str(source_text or "").split()).strip()
        if not text:
            continue
        # Filename placeholder: only exclude coined CamelCase identifiers (e.g., 'BioLens')
        # and generic filename labels ('journal', 'draft', 'final'), never topic words!
        m_file = re.match(r"^assess\s+uploaded\s+paper\s*:\s*(.+)$", text, flags=re.IGNORECASE)
        if m_file:
            stem = re.sub(r"\.(?:pdf|docx?|txt|tex)\b", "", m_file.group(1), flags=re.IGNORECASE)
            file_tokens = re.findall(r"[A-Za-z0-9]+", stem)
            for tok in file_tokens:
                if _is_coined_brand_token(tok):
                    brands.add(tok.lower())
            continue
        # Title brand prefix before colon/dash: "QuantaSim: Subtitle..."
        m_prefix = re.match(r"^([A-Za-z][A-Za-z0-9_-]{2,24})\s*[:–—-]\s+", text)
        if m_prefix:
            for tok in re.findall(r"[A-Za-z0-9]+", m_prefix.group(1)):
                if len(tok) >= 3:
                    brands.add(tok.lower())

    if isinstance(paper_facts, dict):
        title = str(paper_facts.get("title") or "").strip()
        if title:
            m_title = re.match(r"^([A-Za-z][A-Za-z0-9_-]{2,24})\s*[:–—-]\s+", title)
            if m_title:
                for tok in re.findall(r"[A-Za-z0-9]+", m_title.group(1)):
                    if len(tok) >= 3:
                        brands.add(tok.lower())

    return brands


def _clean_keyword_tokens(text: str, excluded_tokens: set[str]) -> list[str]:
    """Return unique ordered technical keyword tokens stripped of noise and brand names."""
    stripped = _strip_parenthetical_noise(text)
    stripped = re.sub(r"[_-]+", " ", stripped)
    stripped = re.sub(r"[^\w\s]", " ", stripped)

    tokens: list[str] = []
    seen: set[str] = set()
    for raw_tok in stripped.split():
        tok = raw_tok.strip()
        low = tok.lower()
        if len(tok) < 2 or low.isdigit():
            continue
        if low in _OPENALEX_FILLER_WORDS or low in excluded_tokens:
            continue
        if low in seen:
            continue
        seen.add(low)
        tokens.append(tok)
    return tokens


def _join_unique_terms(groups: list[list[str]], min_terms: int = 2, max_terms: int = 6) -> str:
    """Assemble a concise multi-word OpenAlex query from ordered token groups.

    Deduplicates compound/hyphenated tokens (e.g., 'Multi-Scale' vs 'Multi' / 'Scale')
    and never returns a bare single-word abbreviation or single generic word.
    """
    picked: list[str] = []
    seen_whole: set[str] = set()
    seen_parts: set[str] = set()
    for group in groups:
        for tok in group:
            for piece in str(tok).split():
                clean = piece.strip()
                if not clean:
                    continue
                low = clean.lower()
                parts = re.findall(r"[a-z0-9]+", low)
                if not parts:
                    continue
                if low in seen_whole or all(p in seen_parts for p in parts):
                    continue
                seen_whole.add(low)
                seen_parts.update(parts)
                picked.append(clean)
                if len(picked) >= max_terms:
                    return " ".join(picked)
    if len(picked) < max(2, min_terms):
        return ""
    return " ".join(picked)


def build_openalex_queries(
    paper_facts: dict[str, Any] | None = None,
    fallback_query: str = "",
    model_roles: dict[str, list[dict[str, Any]]] | None = None,
    raw_idea: str = "",
    input_claims: list[dict[str, Any]] | None = None,
    max_queries: int = 4,
    max_chars: int = 120,
) -> list[str]:
    """Build 3-4 anchored, domain-agnostic OpenAlex queries strictly from paper facts/claims.

    Query slots:
      1. Title / Core Topic: longest high-information phrase(s) from title (or abstract lead sentence).
      2. Core Problem + Primary Contribution: top distinctive contribution phrase + task anchor.
      3. Named Datasets / Benchmarks + Task Anchor: never bare dataset names alone.
      4. Method + Task Anchor: distinctive method/architecture terms paired with the task anchor.

    Zero hardcoded domain terms, paper names, or datasets. Never emits a bare single-word
    abbreviation or standalone generic framing word as a query.
    """
    excluded = _extract_brand_tokens(
        paper_facts=paper_facts,
        fallback_query=fallback_query,
        raw_idea=raw_idea,
    )

    # Identify core topic source: title -> first sentence of abstract -> task/problem -> fallback.
    title_source = ""
    if isinstance(paper_facts, dict):
        title_source = str(paper_facts.get("title") or "").strip()
        if not title_source:
            abs_text = str(paper_facts.get("abstract") or "").strip()
            if abs_text:
                title_source = re.split(r"(?<=[.!?])\s+", abs_text, maxsplit=1)[0].strip()
        if not title_source:
            for key in ("task", "problem", "topic"):
                val = str(paper_facts.get(key) or "").strip()
                if val:
                    title_source = val
                    break
    if not title_source:
        contrib_pool = _extract_claim_texts(paper_facts, input_claims, "contribution", "contributions")
        if contrib_pool:
            title_source = contrib_pool[0]
    if not title_source:
        title_source = str(fallback_query or "").strip()

    title_phrases = _extract_distinctive_phrases(title_source, excluded, max_phrase_len=4, max_phrases=2)
    title_tokens = _clean_keyword_tokens(title_source, excluded)
    # Keep natural title word order for Q1 and pick the top 3 topic words as the anchor.
    task_anchor_tokens = title_tokens[:3]
    if not task_anchor_tokens:
        task_anchor_tokens = _clean_keyword_tokens(" ".join(title_phrases), excluded)[:3]

    # Collect structured texts for Contribution, Dataset, and Method slots.
    contrib_texts = _extract_claim_texts(paper_facts, input_claims, "contribution", "contributions")
    dataset_texts = _extract_claim_texts(paper_facts, input_claims, "dataset", "datasets")
    method_texts: list[str] = []
    seen_m: set[str] = set()
    for item in list((model_roles or {}).get("proposed") or []):
        val = " ".join(str((item.get("value") if isinstance(item, dict) else item) or "").split()).strip()
        if val and val.lower() not in seen_m:
            seen_m.add(val.lower())
            method_texts.append(val)
    for val in _extract_claim_texts(paper_facts, input_claims, "method", "models_methods"):
        if val.lower() not in seen_m:
            seen_m.add(val.lower())
            method_texts.append(val)

    candidates: list[str] = []

    # Query 1: Title / Core Topic (natural reading order of distinctive title terms, hyphenated preserved).
    raw_title_words = [
        w.strip("_-")
        for w in re.findall(r"[A-Za-z0-9][A-Za-z0-9_-]*", _strip_parenthetical_noise(title_source))
        if w.strip("_-")
    ]
    clean_title_words = [
        w for w in raw_title_words
        if len(w) >= 2
        and not w.lower().isdigit()
        and w.lower() not in _OPENALEX_FILLER_WORDS
        and w.lower() not in excluded
        and not _is_bare_abbreviation(w)
    ]
    if clean_title_words or title_phrases or title_tokens:
        q1 = _join_unique_terms(
            [clean_title_words[:6], title_tokens[:6], title_phrases],
            min_terms=2,
            max_terms=6,
        )
        if q1:
            candidates.append(q1)

    # Query 2: Core Problem + Primary Contribution (anchored with task phrase).
    if contrib_texts:
        contrib_phrases = _extract_distinctive_phrases(
            " ; ".join(contrib_texts[:2]),
            excluded,
            max_phrase_len=4,
            max_phrases=2,
        )
        contrib_tokens = _clean_keyword_tokens(
            contrib_phrases[0] if contrib_phrases else contrib_texts[0],
            excluded,
        )
        q2 = _join_unique_terms(
            [contrib_tokens[:3], task_anchor_tokens],
            min_terms=2,
            max_terms=6,
        )
        if q2:
            candidates.append(q2)

    # Query 3: Named Datasets / Benchmarks + Task Anchor (never bare dataset names alone).
    if dataset_texts and task_anchor_tokens:
        named_datasets: list[str] = []
        seen_ds: set[str] = set()
        for ds_text in dataset_texts:
            for ent in _extract_named_entities(ds_text, excluded, max_items=2):
                if ent.lower() not in seen_ds:
                    seen_ds.add(ent.lower())
                    named_datasets.append(ent)
            if len(named_datasets) >= 3:
                break
        if not named_datasets:
            # Fallback to multi-word dataset descriptor paired with task anchor.
            ds_phrases = _extract_distinctive_phrases(" ; ".join(dataset_texts[:2]), excluded, max_phrase_len=3, max_phrases=1)
            if ds_phrases:
                named_datasets = ds_phrases[0].split()[:2]
        if named_datasets:
            q3 = _join_unique_terms(
                [named_datasets[:3], task_anchor_tokens],
                min_terms=2,
                max_terms=6,
            )
            if q3:
                candidates.append(q3)

    # Query 4: Method + Task Anchor (never bare generic method words or abbreviations alone).
    if method_texts and task_anchor_tokens:
        method_terms: list[str] = []
        seen_mt: set[str] = set()
        for m_text in method_texts:
            for tok in _clean_keyword_tokens(m_text, excluded):
                low = tok.lower()
                if low in seen_mt or _is_bare_abbreviation(tok):
                    continue
                seen_mt.add(low)
                method_terms.append(tok)
                if len(method_terms) >= 3:
                    break
            if len(method_terms) >= 3:
                break
        if method_terms:
            q4 = _join_unique_terms(
                [method_terms[:3], task_anchor_tokens],
                min_terms=2,
                max_terms=6,
            )
            if q4:
                candidates.append(q4)

    # Fallback when called with only a raw query string (no structured facts/claims).
    if not candidates:
        fb_tokens = _clean_keyword_tokens(fallback_query, excluded)
        fb_q = _join_unique_terms([fb_tokens[:6]], min_terms=2, max_terms=6)
        if fb_q:
            candidates.append(fb_q)

    # Deduplicate and cap length cleanly.
    final_queries: list[str] = []
    seen_q: set[str] = set()
    for q in candidates:
        trimmed = q.strip()
        if len(trimmed) > max_chars:
            trimmed = trimmed[:max_chars].rsplit(" ", 1)[0].strip()
        words = trimmed.split()
        if len(words) < 2:
            continue
        key = trimmed.lower()
        if key in seen_q:
            continue
        seen_q.add(key)
        final_queries.append(trimmed)
        if len(final_queries) >= max_queries:
            break

    return final_queries


def _build_openalex_query(idea: str, max_chars: int = 120, max_words: int = 5) -> str:
    """Build a single concise OpenAlex search query from a raw idea string."""
    queries = build_openalex_queries(
        paper_facts=None,
        fallback_query=idea,
        raw_idea=idea,
        max_queries=1,
        max_chars=max_chars,
    )
    if queries:
        return " ".join(queries[0].split()[:max_words])
    return ""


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


def retrieve_openalex_evidence(
    idea: str,
    max_results: int = 5,
    paper_facts: dict[str, Any] | None = None,
    model_roles: dict[str, list[dict[str, Any]]] | None = None,
    raw_idea: str = "",
    input_claims: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Query OpenAlex using anchored domain-agnostic queries with 24h TTL cache and merge fallback."""
    queries = build_openalex_queries(
        paper_facts=paper_facts,
        fallback_query=idea,
        model_roles=model_roles,
        raw_idea=raw_idea or idea,
        input_claims=input_claims,
        max_queries=4,
    )
    if not queries:
        print("[info] OpenAlex lookup skipped (empty query after trimming).")
        return []

    cache_key = " | ".join(queries)
    cached = _RETRIEVAL_CACHE.get("openalex", cache_key, max_results)
    if cached is not None:
        return cached

    api_key = (os.getenv("OPENALEX_API_KEY") or "").strip()
    mailto = (os.getenv("OPENALEX_EMAIL") or "").strip()
    user_agent = f"ResearchHub/1.0 (mailto:{mailto})" if mailto else "ResearchHub/1.0"

    evidence: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    non_empty_queries = 0
    merge_threshold = min(max_results, 3)

    for idx, q in enumerate(queries, start=1):
        works = _fetch_openalex_works(q, max_results, api_key, mailto, user_agent)
        if works is None:
            print(f"[info] OpenAlex query {idx}/{len(queries)}='{q}' -> error")
            continue

        print(f"[info] OpenAlex query {idx}/{len(queries)}='{q}' -> {len(works)} results")
        if not works:
            continue

        non_empty_queries += 1
        for work in works:
            raw_id = str(work.get("id") or "").strip()
            paper_id = raw_id.rsplit("/", 1)[-1] if raw_id else ""
            if not paper_id or paper_id in seen_ids:
                continue
            title = str(work.get("title") or "").strip()
            abstract = _reconstruct_abstract(work.get("abstract_inverted_index"))
            year = work.get("publication_year")
            combined_text = f"{title}. {abstract}".strip(". ")
            if not combined_text:
                continue
            seen_ids.add(paper_id)
            doi = _clean_metadata_value(
                work.get("doi") or (work.get("ids") or {}).get("doi") or ""
            )
            primary_loc = work.get("primary_location") or {}
            url = _clean_metadata_value(
                primary_loc.get("landing_page_url") or raw_id
            )
            entry: dict[str, Any] = {
                "paper_id": paper_id,
                "page": None,
                "title": title,
                "year": year,
                "doi": doi,
                "source": "openalex",
                "text": combined_text,
            }
            if url:
                entry["url"] = url
            evidence.append(entry)
            if len(evidence) >= max_results:
                break

        # Stop once we have filled max_results or merged across 2 non-empty queries.
        # (If early queries return 0 results, automatically continues to Queries 3 and 4.)
        if len(evidence) >= max_results or non_empty_queries >= 2:
            break

    if evidence:
        _RETRIEVAL_CACHE.set("openalex", cache_key, max_results, evidence)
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


def _normalize_doi(raw_doi: Any) -> str:
    """Normalize DOI strings to bare lowercase '10.xxxx/...' format for comparison."""
    text = _clean_metadata_value(raw_doi).lower()
    if not text:
        return ""
    text = re.sub(r"^https?://(?:dx\.)?doi\.org/", "", text)
    text = re.sub(r"^doi:\s*", "", text)
    return text.strip().rstrip(".")


def _normalize_alnum_tokens(text: Any) -> list[str]:
    cleaned = re.sub(r"[^a-z0-9]+", " ", str(text or "").lower()).strip()
    return [tok for tok in cleaned.split() if tok]


def _word_shingles(tokens: list[str], n: int = SELF_MATCH_SHINGLE_N) -> set[tuple[str, ...]]:
    if len(tokens) < n:
        return set()
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def _extract_pdf_header_info(pdf_path: str | None, max_pages: int = 2) -> tuple[str, str, str]:
    """Read the first pages of an uploaded PDF to extract (raw_text, first_doi, candidate_title)."""
    if not pdf_path or not Path(pdf_path).is_file():
        return "", "", ""
    try:
        import fitz

        parts: list[str] = []
        with fitz.open(str(pdf_path)) as doc:
            for page_idx in range(min(max_pages, len(doc))):
                parts.append(doc[page_idx].get_text("text") or "")
        raw_text = "\n".join(parts).strip()
        doi_match = re.search(r"\b(10\.\d{4,9}/[^\s\"'<>)\],;]+)", raw_text)
        found_doi = _normalize_doi(doi_match.group(1)) if doi_match else ""
        first_line = ""
        for line in raw_text.splitlines():
            clean = " ".join(line.split()).strip()
            if len(clean) >= 12 and not re.match(r"^(?:arxiv:|https?://|doi:|proceedings)", clean, flags=re.IGNORECASE):
                first_line = clean
                break
        return raw_text, found_doi, first_line
    except Exception:
        return "", "", ""


def exclude_self_matches(
    candidates: list[dict[str, Any]],
    *,
    uploaded_paper_id: str | None = None,
    uploaded_doi: str | None = None,
    uploaded_title: str | None = None,
    uploaded_text: str | None = None,
    title_jaccard_threshold: float = SELF_MATCH_TITLE_JACCARD,
    shingle_threshold: float = SELF_MATCH_SHINGLE_CONTAINMENT,
    shingle_n: int = SELF_MATCH_SHINGLE_N,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Deterministically exclude retrieved candidates matching the uploaded paper itself.

    Checks three paper-agnostic rules:
      1. Exact paper_id or normalized DOI match.
      2. Normalized exact title match OR token Jaccard overlap >= 0.85.
      3. Candidate abstract/snippet 5-gram shingle containment >= 0.70 in uploaded text.
    """
    target_pid = _clean_metadata_value(uploaded_paper_id).lower()
    target_doi = _normalize_doi(uploaded_doi)
    title_tokens = [t for t in _normalize_alnum_tokens(uploaded_title) if len(t) >= 2]
    target_title_norm = " ".join(title_tokens)
    target_title_set = set(title_tokens)

    uploaded_tokens = _normalize_alnum_tokens(uploaded_text)
    uploaded_shingles = _word_shingles(uploaded_tokens, n=shingle_n)

    kept: list[dict[str, Any]] = []
    excluded_ids: list[str] = []
    seen_excluded: set[str] = set()

    for item in candidates or []:
        if not isinstance(item, dict):
            continue
        cand_pid = str(item.get("paper_id") or "").strip()
        is_self = False

        # Rule 1: exact paper_id or normalized DOI match
        if target_pid and cand_pid.lower() == target_pid:
            is_self = True
        if not is_self and target_doi:
            cand_doi = _normalize_doi(
                item.get("doi") or item.get("DOI") or item.get("paper_doi")
            )
            if cand_doi and cand_doi == target_doi:
                is_self = True

        # Rule 2: normalized exact title match OR token Jaccard overlap >= 0.85
        if not is_self and target_title_set:
            cand_title = item.get("title") or item.get("paper_title") or ""
            cand_title_tokens = [t for t in _normalize_alnum_tokens(cand_title) if len(t) >= 2]
            if cand_title_tokens:
                cand_title_norm = " ".join(cand_title_tokens)
                if cand_title_norm == target_title_norm:
                    is_self = True
                elif len(cand_title_tokens) >= 2 and len(target_title_set) >= 2:
                    cand_set = set(cand_title_tokens)
                    jaccard = len(cand_set & target_title_set) / float(len(cand_set | target_title_set))
                    if jaccard >= title_jaccard_threshold:
                        is_self = True

        # Rule 3: high 5-gram shingle containment (>= 0.70) inside uploaded text
        if not is_self and uploaded_shingles:
            cand_text = str(item.get("text") or item.get("evidence") or "")
            cand_tokens = _normalize_alnum_tokens(cand_text)
            cand_shingles = _word_shingles(cand_tokens, n=shingle_n)
            if len(cand_shingles) >= 10:
                containment = len(cand_shingles & uploaded_shingles) / float(len(cand_shingles))
                if containment >= shingle_threshold:
                    is_self = True

        if is_self:
            if cand_pid and cand_pid not in seen_excluded:
                seen_excluded.add(cand_pid)
                excluded_ids.append(cand_pid)
            continue
        kept.append(item)

    return kept, excluded_ids


def run_assessment(
    idea: str,
    top_k: int = 15,
    provider: str | None = None,
    collection: str | None = None,
    use_openalex: bool = True,
    max_per_paper: int = 2,
    pdf_path: str | None = None,
    paper_id: str | None = None,
    uploaded_doi: str | None = None,
    uploaded_title: str | None = None,
    uploaded_text: str | None = None,
    progress_callback: Any = None,
) -> dict[str, Any]:
    """Run hybrid retrieval (RRF + optional rerank + diversity cap) + single-call LLM assessment.

    When ``pdf_path`` is supplied, extracts (or loads cached) structured facts via
    ``extract_or_load_facts()`` and attaches ``paper_facts``, ``model_roles``, and
    ``novelty_signals`` to the output while staying fully backward-compatible for
    text-only callers.
    """
    def _emit(stage: str, status: str) -> None:
        if callable(progress_callback):
            try:
                progress_callback(stage, status)
            except Exception:
                pass

    provider_label = provider or os.getenv("LLM_PROVIDER") or "gemini"
    active_collection = resolve_collection_name(collection, db_dir=VECTOR_DB_DIR)
    candidate_k = max(top_k * 2, 25)

    paper_facts: dict[str, Any] | None = None
    model_roles: dict[str, list[dict[str, Any]]] | None = None
    novelty_signals: dict[str, list[dict[str, Any]]] | None = None
    paper_facts_context = ""
    if pdf_path:
        _emit("extract_facts", "running")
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
        _emit("extract_facts", "done")
    else:
        _emit("extract_facts", "done")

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

    # Fallback: if no paper_facts title exists and raw_idea is a descriptive filename
    # (like "Phase 2 Plagiarism Detection in arXiv.pdf"), ignore filler words and still keep it as a topic backup.
    _emit("retrieval", "running")
    t_ret = time.perf_counter()
    from .agent_nodes import build_input_claims

    pre_claims = build_input_claims(
        proposed_idea=idea,
        paper_facts=paper_facts,
        model_roles=model_roles,
    )
    local_evidence = retrieve_chromadb_evidence(
        retrieval_query, top_k=candidate_k, collection=active_collection
    )
    external_evidence = (
        retrieve_openalex_evidence(
            retrieval_query,
            max_results=5,
            paper_facts=paper_facts,
            model_roles=model_roles,
            raw_idea=idea,
            input_claims=pre_claims,
        )
        if use_openalex
        else []
    )
    dense_candidates = local_evidence + external_evidence

    bm25_hits = bm25_search(retrieval_query, dense_candidates, top_k=len(dense_candidates))
    fused = reciprocal_rank_fusion(dense_candidates, bm25_hits)
    reranked = rerank_evidence(retrieval_query, fused, top_n=candidate_k)

    # Second targeted claim-driven OpenAlex pass when initial OpenAlex hits are absent or weak (< 0.30).
    if use_openalex and pre_claims:
        init_oa = [it for it in reranked if str(it.get("source") or "").strip().lower() == "openalex"]
        init_oa_scores = [float(it["rerank_score"]) for it in init_oa if isinstance(it.get("rerank_score"), (int, float))]
        needs_second_pass = (not init_oa) or (bool(init_oa_scores) and max(init_oa_scores) < OPENALEX_SECOND_PASS_THRESHOLD)
        if needs_second_pass:
            existing_oa_ids = {str(it.get("paper_id") or "") for it in external_evidence}
            initial_q_set = {
                q.lower()
                for q in build_openalex_queries(
                    paper_facts=paper_facts,
                    fallback_query=retrieval_query,
                    model_roles=model_roles,
                    raw_idea=idea,
                    input_claims=pre_claims,
                    max_queries=4,
                )
            }
            claim_queries: list[str] = []
            excluded = _extract_brand_tokens(paper_facts=paper_facts, fallback_query=retrieval_query, raw_idea=idea)
            for claim in pre_claims:
                if claim.get("category") not in {"method", "contribution"}:
                    continue
                tokens = _clean_keyword_tokens(str(claim.get("text") or ""), excluded)
                q = _join_unique_terms([tokens[:5]], min_terms=2, max_terms=5)
                if q and q.lower() not in initial_q_set and q.lower() not in {x.lower() for x in claim_queries}:
                    claim_queries.append(q)
                if len(claim_queries) >= 2:
                    break

            if claim_queries:
                api_key = (os.getenv("OPENALEX_API_KEY") or "").strip()
                mailto = (os.getenv("OPENALEX_EMAIL") or "").strip()
                user_agent = f"ResearchHub/1.0 (mailto:{mailto})" if mailto else "ResearchHub/1.0"
                extra_oa: list[dict[str, Any]] = []
                for idx, cq in enumerate(claim_queries, start=1):
                    works = _fetch_openalex_works(cq, 5, api_key, mailto, user_agent)
                    if not works:
                        print(f"[info] OpenAlex claim-pass {idx}/{len(claim_queries)}='{cq}' -> 0 results")
                        continue
                    print(f"[info] OpenAlex claim-pass {idx}/{len(claim_queries)}='{cq}' -> {len(works)} results")
                    for work in works:
                        raw_id = str(work.get("id") or "").strip()
                        pid = raw_id.rsplit("/", 1)[-1] if raw_id else ""
                        if not pid or pid in existing_oa_ids:
                            continue
                        title = str(work.get("title") or "").strip()
                        abstract = _reconstruct_abstract(work.get("abstract_inverted_index"))
                        combined_text = f"{title}. {abstract}".strip(". ")
                        if not combined_text:
                            continue
                        existing_oa_ids.add(pid)
                        doi = _clean_metadata_value(work.get("doi") or (work.get("ids") or {}).get("doi") or "")
                        primary_loc = work.get("primary_location") or {}
                        url = _clean_metadata_value(primary_loc.get("landing_page_url") or raw_id)
                        item: dict[str, Any] = {
                            "paper_id": pid,
                            "page": None,
                            "title": title,
                            "year": work.get("publication_year"),
                            "doi": doi,
                            "source": "openalex",
                            "text": combined_text,
                        }
                        if url:
                            item["url"] = url
                        extra_oa.append(item)
                if extra_oa:
                    external_evidence = external_evidence + extra_oa
                    dense_candidates = local_evidence + external_evidence
                    bm25_hits = bm25_search(retrieval_query, dense_candidates, top_k=len(dense_candidates))
                    fused = reciprocal_rank_fusion(dense_candidates, bm25_hits)
                    reranked = rerank_evidence(retrieval_query, fused, top_n=candidate_k)

    # Gather self-exclusion reference signals (paper_id, DOI, title, text) without extra LLM calls.
    pdf_header_text, pdf_header_doi, pdf_header_title = _extract_pdf_header_info(pdf_path)
    self_title = (
        _clean_metadata_value(uploaded_title)
        or _clean_metadata_value((paper_facts or {}).get("title"))
        or pdf_header_title
    )
    if not self_title:
        m_file = re.match(r"^assess\s+uploaded\s+paper\s*:\s*(.+)$", str(idea or "").strip(), flags=re.IGNORECASE)
        if m_file:
            self_title = re.sub(r"\.(?:pdf|docx?|txt|tex)\b", "", m_file.group(1), flags=re.IGNORECASE).replace("_", " ").strip()
    self_doi = _clean_metadata_value(uploaded_doi) or _clean_metadata_value((paper_facts or {}).get("doi")) or pdf_header_doi
    self_text_parts = [
        str(uploaded_text or "").strip(),
        pdf_header_text,
    ]
    if isinstance(paper_facts, dict):
        for cat in ("contributions", "models_methods", "datasets", "metrics", "limitations"):
            for entry in paper_facts.get(cat) or []:
                if isinstance(entry, dict) and entry.get("evidence_quote"):
                    self_text_parts.append(str(entry["evidence_quote"]))
    self_text = "\n".join(p for p in self_text_parts if p).strip()

    # Deterministically exclude self-matches BEFORE diversification so all top_k slots hold distinct prior work.
    reranked, excluded_self_matches = exclude_self_matches(
        reranked,
        uploaded_paper_id=paper_id,
        uploaded_doi=self_doi,
        uploaded_title=self_title,
        uploaded_text=self_text,
    )
    self_exclusion_note = ""
    if excluded_self_matches:
        noun = "self-match" if len(excluded_self_matches) == 1 else "self-matches"
        self_exclusion_note = (
            f"Excluded {len(excluded_self_matches)} {noun} from retrieved evidence "
            f"to prevent circular evaluation ({', '.join(excluded_self_matches)})."
        )
        print(f"[info] {self_exclusion_note}")

    combined_evidence = diversify_evidence(reranked, top_k=top_k, max_per_paper=max_per_paper)
    print(f"[timing] retrieval: {time.perf_counter() - t_ret:.2f}s")
    _emit("retrieval", "done")

    low_relevance_note = ""
    if use_openalex:
        oa_items = [
            it for it in reranked if str(it.get("source") or "").strip().lower() == "openalex"
        ]
        oa_scores = [
            float(it["rerank_score"])
            for it in oa_items
            if isinstance(it.get("rerank_score"), (int, float))
        ]
        if not oa_items:
            low_relevance_note = (
                "Low-relevance OpenAlex retrieval warning: OpenAlex returned 0 candidate papers; "
                "U# <-> P# traceability reflects local ChromaDB corpus only."
            )
            print(f"[warn] {low_relevance_note}")
        elif oa_scores and max(oa_scores) < OPENALEX_LOW_RELEVANCE_THRESHOLD:
            best_oa = max(oa_scores)
            low_relevance_note = (
                f"Low-relevance OpenAlex retrieval warning: top reranked OpenAlex score ({best_oa:.2f}) "
                f"fell below {OPENALEX_LOW_RELEVANCE_THRESHOLD:.2f}; some U# <-> P# links may remain unverified."
            )
            print(f"[warn] {low_relevance_note}")

    print(
        f"[info] Retrieved {len(local_evidence)} ChromaDB candidate(s) "
        f"from '{active_collection}' + {len(external_evidence)} OpenAlex paper(s) "
        f"-> kept {len(combined_evidence)} diversified evidence item(s) (max_per_paper={max_per_paper})."
    )

    _emit("llm_assessment", "running")
    t_llm = time.perf_counter()
    combined = assess_all_llm(
        idea,
        combined_evidence,
        provider=provider,
        paper_facts_context=paper_facts_context,
        paper_facts=paper_facts,
        model_roles=model_roles,
        include_traceability=False,
    )
    _emit("llm_assessment", "done")
    claim_links_list: list[dict[str, Any]] = []
    traceability_summary = ""
    input_claims: list[dict[str, str]] = []
    evidence_facts: list[dict[str, Any]] = []
    if combined_evidence:
        _emit("claim_traceability", "running")
        try:
            from .agent_nodes import assess_claim_traceability_llm

            t_trace = time.perf_counter()
            trace_res, input_claims, evidence_facts = assess_claim_traceability_llm(
                proposed_idea=idea,
                retrieved_evidence=combined_evidence,
                provider=provider,
                paper_facts=paper_facts,
                model_roles=model_roles,
            )
            claim_links_list = [link.model_dump() for link in trace_res.claim_evidence_links]
            traceability_summary = trace_res.executive_summary
            summary_notes = [n for n in (self_exclusion_note, low_relevance_note) if n]
            if summary_notes:
                traceability_summary = " ".join([*summary_notes, traceability_summary]).strip()
            print(f"[timing] traceability: {time.perf_counter() - t_trace:.2f}s")
            _emit("claim_traceability", "done")
        except Exception as exc:
            print(f"[warn] Claim traceability skipped ({exc}).")
            traceability_summary = " ".join(n for n in (self_exclusion_note, low_relevance_note) if n)
            _emit("claim_traceability", "error")
    else:
        traceability_summary = " ".join(n for n in (self_exclusion_note, low_relevance_note) if n)
        _emit("claim_traceability", "done")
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
        "excluded_self_matches": excluded_self_matches,
        "retrieved_evidence": combined_evidence,
        "novelty_assessment": novelty_dict,
        "feasibility_assessment": feasibility_dict,
        "gaps": gaps_dict,
        "comparison_matrix": matrix_rows,
        "claim_evidence_links": claim_links_list,
        "traceability_summary": traceability_summary,
        "input_claims": input_claims,
        "evidence_facts": evidence_facts,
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
