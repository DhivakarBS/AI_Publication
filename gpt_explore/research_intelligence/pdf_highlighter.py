"""Color-coded PyMuPDF PDF evidence highlighter for grounded research citations."""

from __future__ import annotations

from pathlib import Path
import re
from typing import Any

import pymupdf as fitz

HIGHLIGHT_COLORS: dict[str, tuple[float, float, float]] = {
    "novelty": (1.0, 1.0, 0.0),      # Yellow
    "feasibility": (0.4, 0.9, 0.4),  # Green
    "gap": (1.0, 0.5, 0.5),          # Pink / Red
}


def _normalize_quote(text: str) -> str:
    """Collapse line breaks and excessive whitespace for reliable PDF text search."""
    cleaned = re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", str(text or ""))
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned.strip()


def _parse_page_index(raw_page: Any, num_pages: int) -> int | None:
    """Convert 1-based page number to 0-based index when valid and in bounds."""
    if raw_page is None or isinstance(raw_page, bool):
        return None
    if isinstance(raw_page, str):
        val = raw_page.strip()
        if not val or val.upper() == "N/A":
            return None
        try:
            page_num = int(val)
        except ValueError:
            return None
    elif isinstance(raw_page, (int, float)):
        page_num = int(raw_page)
    else:
        return None

    idx = page_num - 1
    if 0 <= idx < num_pages:
        return idx
    return None


def _search_page_for_quote(page: fitz.Page, normalized_quote: str) -> list[Any]:
    """Search a page with ``quads=True``, retrying with the first 10-12 words if needed."""
    if not normalized_quote:
        return []

    primary = normalized_quote[:180]
    quads = page.search_for(primary, quads=True)
    if quads:
        return quads

    words = normalized_quote.split()
    if len(words) > 12:
        fallback_12 = " ".join(words[:12])
        quads = page.search_for(fallback_12, quads=True)
        if quads:
            return quads
    if len(words) > 10:
        fallback_10 = " ".join(words[:10])
        quads = page.search_for(fallback_10, quads=True)
        if quads:
            return quads

    return []


def highlight_pdf_evidence(
    input_pdf: str | Path,
    output_pdf: str | Path,
    highlights: list[dict[str, Any]],
) -> dict[str, Any]:
    """Annotate ``input_pdf`` with color-coded highlights and popup notes, saving to ``output_pdf``."""
    in_path = Path(input_pdf)
    out_path = Path(output_pdf)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    total = len(highlights)
    matched = 0
    missed = 0

    with fitz.open(str(in_path)) as doc:
        num_pages = len(doc)

        for item in highlights:
            quote = _normalize_quote(item.get("evidence") or item.get("quote") or "")
            if not quote:
                missed += 1
                continue

            category = str(item.get("category") or "novelty").strip().lower()
            color = HIGHLIGHT_COLORS.get(category, HIGHLIGHT_COLORS["novelty"])
            note = str(item.get("note") or quote[:300]).strip()
            stance = str(item.get("stance") or "").strip().lower()
            title = category.upper() if not stance else f"{category.upper()} [{stance}]"

            target_idx = _parse_page_index(item.get("page"), num_pages)
            candidate_indices = [target_idx] if target_idx is not None else list(range(num_pages))

            found_page: fitz.Page | None = None
            found_quads: list[Any] = []
            for idx in candidate_indices:
                page = doc[idx]
                quads = _search_page_for_quote(page, quote)
                if quads:
                    found_page = page
                    found_quads = quads
                    break

            if found_page is None and target_idx is not None:
                # If the hint page missed, scan remaining pages as a fallback.
                for idx in range(num_pages):
                    if idx == target_idx:
                        continue
                    page = doc[idx]
                    quads = _search_page_for_quote(page, quote)
                    if quads:
                        found_page = page
                        found_quads = quads
                        break

            if found_page is not None and found_quads:
                annot = found_page.add_highlight_annot(found_quads)
                annot.set_colors(stroke=color)
                annot.set_info(title=title, content=note)
                annot.update()
                matched += 1
            else:
                missed += 1

        doc.save(str(out_path), garbage=3, deflate=True)

    return {
        "output_pdf": str(out_path),
        "total": total,
        "matched": matched,
        "missed": missed,
    }


def extract_highlights_from_assessment(
    assessment_json: dict[str, Any],
    paper_id: str,
) -> list[dict[str, Any]]:
    """Collect novelty, feasibility, and gap highlight entries for ``paper_id`` from an assessment dict."""
    target_id = (paper_id or "").strip()
    if not target_id or not isinstance(assessment_json, dict):
        return []

    highlights: list[dict[str, Any]] = []
    seen: set[tuple[str, Any, str]] = set()

    def _add(category: str, citation: dict[str, Any], context_note: str = "") -> None:
        cid = str(citation.get("paper_id") or "").strip()
        if cid != target_id:
            return
        evidence = str(citation.get("evidence") or "").strip()
        if not evidence:
            return
        page = citation.get("page")
        key = (category, page, evidence)
        if key in seen:
            return
        seen.add(key)
        note_parts = [p for p in [context_note, str(citation.get("stance_reason") or "").strip(), evidence] if p]
        highlights.append(
            {
                "category": category,
                "page": page,
                "evidence": evidence,
                "stance": citation.get("stance") or "mentions",
                "note": " — ".join(note_parts[:2]) if len(note_parts) >= 2 else note_parts[0],
            }
        )

    novelty = assessment_json.get("novelty_assessment") or assessment_json.get("novelty") or {}
    for overlap in novelty.get("overlaps") or []:
        if not isinstance(overlap, dict):
            continue
        ctx = f"{overlap.get('dimension', 'overlap')} ({overlap.get('severity', 'unknown')})"
        for cit in overlap.get("citations") or []:
            if isinstance(cit, dict):
                _add("novelty", cit, ctx)

    feasibility = assessment_json.get("feasibility_assessment") or assessment_json.get("feasibility") or {}
    for cit in feasibility.get("corpus_alignment_notes") or []:
        if isinstance(cit, dict):
            _add("feasibility", cit, "Corpus alignment")

    gaps_block = assessment_json.get("gaps") or {}
    for gap in gaps_block.get("gaps") or []:
        if not isinstance(gap, dict):
            continue
        ctx = f"{gap.get('gap_type', 'gap')}: {gap.get('title', '')}".strip(": ")
        for cit in gap.get("citations") or []:
            if isinstance(cit, dict):
                _add("gap", cit, ctx)

    return highlights
