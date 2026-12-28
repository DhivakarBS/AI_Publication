"""Hybrid retrieval engine: BM25 + Dense RRF, optional Cross-Encoder reranking, diversity cap, and TTL cache."""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import re
import threading
import time
from typing import Any

DEFAULT_CACHE_DIR = Path(__file__).resolve().parent.parent / "storage" / "cache"
DEFAULT_TTL_SECONDS = 24 * 3600
DEFAULT_RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

_RERANKER_LOCK = threading.Lock()
_RERANKER_MODEL: Any = None
_RERANKER_LOAD_FAILED = False


def _tokenize(text: str) -> list[str]:
    """Simple lowercase alphanumeric tokenizer for lexical BM25 scoring."""
    return re.findall(r"[a-z0-9]+", (text or "").lower())


def _item_text(item: dict[str, Any]) -> str:
    """Extract searchable text from an evidence dict."""
    val = item.get("evidence")
    if val is None:
        val = item.get("text")
    if val is None:
        val = item.get("title")
    return str(val or "")


def _item_key(item: dict[str, Any]) -> tuple[str, Any, str]:
    """Stable deduplication / RRF fusion key: (paper_id, page, evidence[:80])."""
    paper_id = str(item.get("paper_id") or "").strip()
    page = item.get("page")
    snippet = re.sub(r"\s+", " ", _item_text(item).strip())[:80]
    return (paper_id, page, snippet)


def bm25_search(query: str, items: list[dict[str, Any]], top_k: int = 25) -> list[dict[str, Any]]:
    """Rank ``items`` lexically against ``query`` using rank-bm25 (with pure-Python BM25 fallback)."""
    if not items or not (query or "").strip():
        return list(items[:top_k])

    tokenized_docs = [_tokenize(_item_text(item)) for item in items]
    tokenized_query = _tokenize(query)
    if not tokenized_query:
        return list(items[:top_k])

    scores: list[float]
    try:
        from rank_bm25 import BM25Okapi  # type: ignore[import-not-found]

        bm25 = BM25Okapi(tokenized_docs)
        raw_scores = bm25.get_scores(tokenized_query)
        scores = [float(s) for s in raw_scores]
    except Exception:
        # Pure-Python BM25Okapi fallback so hybrid retrieval never crashes without rank-bm25.
        k1 = 1.5
        b = 0.75
        n_docs = len(tokenized_docs)
        doc_lens = [len(d) for d in tokenized_docs]
        avg_dl = (sum(doc_lens) / n_docs) if n_docs else 1.0
        if avg_dl == 0:
            avg_dl = 1.0

        df: dict[str, int] = {}
        for doc in tokenized_docs:
            for term in set(doc):
                df[term] = df.get(term, 0) + 1

        scores = []
        for doc, dl in zip(tokenized_docs, doc_lens):
            tf_map: dict[str, int] = {}
            for term in doc:
                tf_map[term] = tf_map.get(term, 0) + 1
            score = 0.0
            for qterm in tokenized_query:
                tf = tf_map.get(qterm, 0)
                if tf == 0:
                    continue
                doc_freq = df.get(qterm, 0)
                idf = math.log(1.0 + (n_docs - doc_freq + 0.5) / (doc_freq + 0.5))
                denom = tf + k1 * (1.0 - b + b * (dl / avg_dl))
                score += idf * ((tf * (k1 + 1.0)) / denom)
            scores.append(score)

    ranked_indices = sorted(range(len(items)), key=lambda i: scores[i], reverse=True)
    results: list[dict[str, Any]] = []
    for idx in ranked_indices[:top_k]:
        enriched = dict(items[idx])
        enriched["bm25_score"] = round(scores[idx], 6)
        results.append(enriched)
    return results


def reciprocal_rank_fusion(
    dense_results: list[dict[str, Any]],
    bm25_results: list[dict[str, Any]],
    k: int = 60,
) -> list[dict[str, Any]]:
    """Merge dense and BM25 result lists via RRF score ``sum(1 / (k + rank))``."""
    fused_scores: dict[tuple[str, Any, str], float] = {}
    fused_items: dict[tuple[str, Any, str], dict[str, Any]] = {}

    for rank, item in enumerate(dense_results, start=1):
        key = _item_key(item)
        fused_scores[key] = fused_scores.get(key, 0.0) + (1.0 / (k + rank))
        if key not in fused_items:
            fused_items[key] = dict(item)

    for rank, item in enumerate(bm25_results, start=1):
        key = _item_key(item)
        fused_scores[key] = fused_scores.get(key, 0.0) + (1.0 / (k + rank))
        if key not in fused_items:
            fused_items[key] = dict(item)
        elif "bm25_score" in item and "bm25_score" not in fused_items[key]:
            fused_items[key]["bm25_score"] = item["bm25_score"]

    ordered_keys = sorted(fused_scores.keys(), key=lambda key: fused_scores[key], reverse=True)
    output: list[dict[str, Any]] = []
    for key in ordered_keys:
        entry = fused_items[key]
        entry["rrf_score"] = round(fused_scores[key], 8)
        output.append(entry)
    return output


def _get_reranker() -> Any:
    """Thread-safe lazy singleton for the cross-encoder reranker; return None if unavailable."""
    global _RERANKER_MODEL, _RERANKER_LOAD_FAILED
    if _RERANKER_LOAD_FAILED:
        return None
    if _RERANKER_MODEL is not None:
        return _RERANKER_MODEL

    with _RERANKER_LOCK:
        if _RERANKER_LOAD_FAILED:
            return None
        if _RERANKER_MODEL is not None:
            return _RERANKER_MODEL

        try:
            from sentence_transformers import CrossEncoder

            model_name = os.getenv("RI_RERANKER_MODEL", DEFAULT_RERANKER_MODEL)
            print(f"[info] Loading reranker model: {model_name}")
            _RERANKER_MODEL = CrossEncoder(model_name)
            print("[info] Reranker model loaded successfully.")
            return _RERANKER_MODEL
        except Exception as exc:
            print(f"[warn] Could not load reranker model ({exc}); falling back to RRF order.")
            _RERANKER_LOAD_FAILED = True
            return None


def warmup_reranker() -> bool:
    """Eagerly load the cross-encoder reranker once (e.g., at FastAPI startup)."""
    if os.getenv("RI_DISABLE_RERANK", "").strip() == "1":
        return False
    return _get_reranker() is not None


def rerank_evidence(
    query: str,
    items: list[dict[str, Any]],
    top_n: int = 15,
) -> list[dict[str, Any]]:
    """Rerank fused candidates with a cross-encoder, falling back cleanly to input order."""
    if not items:
        return []
    if os.getenv("RI_DISABLE_RERANK", "").strip() == "1":
        return list(items[:top_n])

    reranker = _get_reranker()
    if reranker is None:
        return list(items[:top_n])

    try:
        pairs = [(query, _item_text(item)) for item in items]
        scores = reranker.predict(pairs)
        scored = []
        for item, score in zip(items, scores):
            entry = dict(item)
            entry["rerank_score"] = round(float(score), 6)
            scored.append(entry)
        scored.sort(key=lambda x: x["rerank_score"], reverse=True)
        return scored[:top_n]
    except Exception:
        return list(items[:top_n])


def diversify_evidence(
    items: list[dict[str, Any]],
    top_k: int = 15,
    max_per_paper: int = 2,
) -> list[dict[str, Any]]:
    """Select up to ``top_k`` items capping hits per ``paper_id``, with a relevance-ordered fallback pass."""
    if top_k <= 0 or not items:
        return []

    cap = max(1, int(max_per_paper))
    selected: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    counts: dict[str, int] = {}

    for item in items:
        if len(selected) >= top_k:
            break
        paper_id = str(item.get("paper_id") or "").strip()
        seen = counts.get(paper_id, 0)
        if paper_id and seen < cap:
            selected.append(item)
            counts[paper_id] = seen + 1
        elif not paper_id:
            selected.append(item)
        else:
            skipped.append(item)

    # Fallback pass: if fewer than top_k items fit under the cap, fill remaining slots in order.
    if len(selected) < top_k and skipped:
        remaining = top_k - len(selected)
        selected.extend(skipped[:remaining])

    return selected


class RetrievalCache:
    """Simple JSON file TTL cache under ``storage/cache/`` keyed by SHA-256(source, query, max_results)."""

    def __init__(
        self,
        cache_dir: Path | str = DEFAULT_CACHE_DIR,
        ttl_seconds: int = DEFAULT_TTL_SECONDS,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.ttl_seconds = ttl_seconds

    @staticmethod
    def _make_key(source: str, query: str, max_results: int) -> str:
        payload = json.dumps(
            {
                "source": (source or "").strip().lower(),
                "query": re.sub(r"\s+", " ", (query or "").strip().lower()),
                "max_results": int(max_results),
            },
            sort_keys=True,
            ensure_ascii=False,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def _entry_path(self, key: str) -> Path:
        return self.cache_dir / f"{key}.json"

    def get(self, source: str, query: str, max_results: int) -> list[dict[str, Any]] | None:
        path = self._entry_path(self._make_key(source, query, max_results))
        if not path.is_file():
            return None
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
            created_at = float(record.get("created_at", 0.0))
            if (time.time() - created_at) > self.ttl_seconds:
                return None
            results = record.get("results")
            if isinstance(results, list):
                return results
        except Exception:
            return None
        return None

    def set(
        self,
        source: str,
        query: str,
        max_results: int,
        results: list[dict[str, Any]],
    ) -> None:
        try:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            key = self._make_key(source, query, max_results)
            record = {
                "created_at": time.time(),
                "source": source,
                "query": query,
                "max_results": int(max_results),
                "results": results,
            }
            self._entry_path(key).write_text(
                json.dumps(record, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
        except Exception:
            pass
