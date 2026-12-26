"""Bridge integrating finalized scripts/extract_technical_facts.py into research_intelligence/."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
from typing import Any

SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
DEFAULT_FACT_CACHE_DIR = Path(__file__).resolve().parent.parent / "storage" / "fact_cache"

_PROPOSED_SECTIONS = frozenset({"abstract", "methodology", "introduction"})


def _ensure_scripts_on_path() -> None:
    scripts_str = str(SCRIPTS_DIR)
    if scripts_str not in sys.path:
        sys.path.insert(0, scripts_str)


def _compute_pdf_sha256(pdf_path: Path) -> str:
    digest = hashlib.sha256()
    with pdf_path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def extract_or_load_facts(
    pdf_path: str,
    provider: str = "gemini",
    cache_dir: str = "storage/fact_cache",
    force_refresh: bool = False,
) -> dict[str, Any]:
    """Extract structured facts for ``pdf_path`` with SHA-256 JSON caching.

    Uses ``scripts/extract_technical_facts.py`` lazily without altering its
    function signatures or return schemas.
    """
    pdf = Path(pdf_path)
    if not pdf.is_file():
        raise FileNotFoundError(f"PDF file not found: {pdf}")

    sha256 = _compute_pdf_sha256(pdf)
    cache_root = Path(cache_dir)
    cache_file = cache_root / f"{sha256}.json"

    if not force_refresh and cache_file.is_file():
        return json.loads(cache_file.read_text(encoding="utf-8-sig"))

    _ensure_scripts_on_path()
    import extract_technical_facts as etf

    pages = etf.extract_structured_pages(str(pdf))
    filtered_pages = etf.filter_out_references(pages)
    facts = etf.extract_facts_llm(filtered_pages, provider=provider)

    cache_root.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(json.dumps(facts, indent=2, ensure_ascii=False), encoding="utf-8")
    return facts


def split_models_by_role(facts: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """Separate ``models_methods`` into ``proposed`` and ``baselines`` by canonical section."""
    proposed: list[dict[str, Any]] = []
    baselines: list[dict[str, Any]] = []

    for item in (facts or {}).get("models_methods") or []:
        if not isinstance(item, dict):
            continue
        section = str(item.get("section") or "").strip().lower()
        if section in _PROPOSED_SECTIONS:
            proposed.append(item)
        else:
            baselines.append(item)

    return {
        "proposed": proposed,
        "baselines": baselines,
    }


def collect_limitations(facts_list: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate ``limitations`` across papers preserving verbatim quote, page, and section."""
    aggregated: list[dict[str, Any]] = []
    for facts in facts_list or []:
        if not isinstance(facts, dict):
            continue
        paper_id = facts.get("paper_id")
        for item in facts.get("limitations") or []:
            if not isinstance(item, dict):
                continue
            entry: dict[str, Any] = {
                "value": item.get("value"),
                "evidence_quote": item.get("evidence_quote"),
                "page_number": item.get("page_number"),
                "section": item.get("section"),
            }
            if paper_id is not None:
                entry["paper_id"] = paper_id
            aggregated.append(entry)
    return aggregated


def collect_novelty_signals(facts: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """Return contributions, proposed models/methods, datasets, and metrics for novelty assessment."""
    roles = split_models_by_role(facts)
    return {
        "contributions": list((facts or {}).get("contributions") or []),
        "proposed": roles["proposed"],
        "datasets": list((facts or {}).get("datasets") or []),
        "metrics": list((facts or {}).get("metrics") or []),
    }


def _fmt_fact_bullet(item: dict[str, Any], include_loc: bool = True, max_quote_chars: int = 320) -> str:
    value = str(item.get("value") or "").strip()
    if not value:
        return ""
    if not include_loc:
        return f"- {value}"
    section = str(item.get("section") or "unknown").strip()
    page = item.get("page_number")
    loc = f"{section}, p.{page}" if page is not None else section
    raw_quote = " ".join(str(item.get("evidence_quote") or "").split()).strip()
    if raw_quote:
        if max_quote_chars > 0 and len(raw_quote) > max_quote_chars:
            raw_quote = raw_quote[:max_quote_chars].rstrip()
        return f'- {value} ({loc}) | quote: "{raw_quote}"'
    return f"- {value} ({loc})"


def format_facts_for_prompt(
    paper_facts: dict[str, Any] | None,
    model_roles: dict[str, list[dict[str, Any]]] | None = None,
    novelty_signals: dict[str, list[dict[str, Any]]] | None = None,
) -> str:
    """Render compact, token-friendly bullet summary of extracted PDF facts for LLM prompts."""
    if not isinstance(paper_facts, dict) or not paper_facts:
        return ""

    roles = model_roles if isinstance(model_roles, dict) else split_models_by_role(paper_facts)
    signals = (
        novelty_signals
        if isinstance(novelty_signals, dict)
        else collect_novelty_signals(paper_facts)
    )

    sections: list[tuple[str, list[dict[str, Any]]]] = [
        ("Proposed / Extracted Models & Methods", roles.get("proposed") or []),
        ("Baselines Compared", roles.get("baselines") or []),
        ("Datasets & Benchmarks", signals.get("datasets") or []),
        ("Key Metrics", signals.get("metrics") or []),
        ("Stated Contributions", signals.get("contributions") or []),
        ("Author-Stated Limitations", list(paper_facts.get("limitations") or [])),
    ]

    lines: list[str] = []
    for title, items in sections:
        bullets = [
            b
            for item in items
            if isinstance(item, dict) and (b := _fmt_fact_bullet(item))
        ]
        if not bullets:
            continue
        lines.append(f"### {title}")
        lines.extend(bullets)
        lines.append("")

    return "\n".join(lines).strip()
