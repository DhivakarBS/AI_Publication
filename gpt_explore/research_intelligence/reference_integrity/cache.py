"""Isolated JSON TTL cache for Reference Integrity verification results."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import time
from typing import Any

from .schemas import ParsedReference, ReferenceCheckResult

DEFAULT_REFERENCE_CACHE_DIR = (
    Path(__file__).resolve().parents[2] / "storage" / "reference_cache"
)
DEFAULT_TTL_SECONDS = 7 * 24 * 3600


def _normalize_key_text(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def build_reference_cache_key(ref: ParsedReference) -> str:
    """Build a deterministic SHA-256 cache key including DOI, title, year, and first author.

    Including bibliographic fields ensures a real DOI paired with a mismatched title,
    year, or author never reuses the clean paper's cached 'verified' verdict.
    """
    norm_doi = re.sub(r"^https?://(?:dx\.)?doi\.org/", "", (ref.doi or "").strip().lower())
    norm_doi = re.sub(r"^doi:\s*", "", norm_doi).rstrip(".,;)]")
    payload = {
        "kind": "doi" if norm_doi else "meta",
        "doi": norm_doi,
        "title": _normalize_key_text(ref.title),
        "year": ref.year,
        "first_author": _normalize_key_text(ref.authors[0] if ref.authors else ""),
        "raw": _normalize_key_text(ref.raw_text)[:240] if not ref.title else "",
    }
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class ReferenceCache:
    """Simple JSON file TTL cache under ``gpt_explore/storage/reference_cache/``."""

    def __init__(
        self,
        cache_dir: Path | str = DEFAULT_REFERENCE_CACHE_DIR,
        ttl_seconds: int = DEFAULT_TTL_SECONDS,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.ttl_seconds = int(ttl_seconds)

    def _entry_path(self, key: str) -> Path:
        return self.cache_dir / f"{key}.json"

    def get(self, ref: ParsedReference) -> ReferenceCheckResult | None:
        key = build_reference_cache_key(ref)
        path = self._entry_path(key)
        if not path.is_file():
            return None
        try:
            record = json.loads(path.read_text(encoding="utf-8-sig"))
            created_at = float(record.get("created_at", 0.0))
            if self.ttl_seconds > 0 and (time.time() - created_at) > self.ttl_seconds:
                return None
            payload = record.get("result")
            if not isinstance(payload, dict):
                return None
            # Reuse cached lookup under the caller's current ref_id.
            merged = dict(payload)
            merged["ref_id"] = ref.ref_id
            merged["checked_from_cache"] = True
            return ReferenceCheckResult.model_validate(merged)
        except Exception:
            return None

    def set(self, ref: ParsedReference, result: ReferenceCheckResult) -> None:
        try:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            key = build_reference_cache_key(ref)
            record: dict[str, Any] = {
                "created_at": time.time(),
                "result": result.model_dump(exclude={"checked_from_cache"}),
            }
            self._entry_path(key).write_text(
                json.dumps(record, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
        except Exception:
            pass
