"""
extract_technical_facts.py
--------------------------
Format-agnostic, layout-aware PDF parser and hybrid technical fact extractor
supporting IEEE, ACM, Springer, arXiv, single- or multi-column academic papers.

Pipeline:
1. Primary parser: ``pymupdf4llm.to_markdown(pdf_path, page_chunks=True)`` when installed.
2. Automatic fallback: PyMuPDF ``get_text("dict")`` with document-wide body-font
   baseline, column-aware reading order, ligature/soft-hyphen/mojibake cleanup,
   equation preservation, and ``page.find_tables()`` Markdown conversion.
3. Semantic heading normalization mapping arbitrary venue headings (e.g.,
   "Proposed Architecture", "Empirical Evaluation", "Threats to Validity")
   to canonical categories while preserving ``raw_heading``.
4. Hybrid fact extraction:
   - ``extract_facts_heuristic(pages)``: deterministic offline extractor.
   - ``extract_facts_llm(sections, provider="gemini")``: optional Pydantic-validated
     LLM extractor using ``research_intelligence.llm_client`` lazily.

Usage:
    python extract_technical_facts.py <path_to_paper.pdf>
    python extract_technical_facts.py <path_to_paper.pdf> --json
    python extract_technical_facts.py <path_to_paper.pdf> --mode llm --provider gemini
    python extract_technical_facts.py <path_to_paper.pdf> --save
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import re
import statistics
import sys
from typing import Any, Dict, List, Optional, Tuple

from pydantic import BaseModel, ConfigDict, Field
import pymupdf

from technical_extractor import extract_technical_facts


# ============================================================
# PYDANTIC SCHEMAS FOR OPTIONAL LLM EXTRACTION
# ============================================================

class ExtractedFactItem(BaseModel):
    """A single grounded fact extracted from a research paper."""

    model_config = ConfigDict(extra="forbid")

    value: str = Field(..., min_length=1, description="Concise normalized fact value.")
    section: str = Field(default="unknown", description="Canonical or raw section name.")
    page_number: int | None = Field(default=None, description="1-based page number when known.")
    evidence_quote: str = Field(..., min_length=1, description="Verbatim supporting quote from the text.")


class StructuredPaperFacts(BaseModel):
    """Domain-agnostic structured technical facts schema for LLM extraction."""

    model_config = ConfigDict(extra="forbid")

    datasets: list[ExtractedFactItem] = Field(default_factory=list)
    models_methods: list[ExtractedFactItem] = Field(default_factory=list)
    metrics: list[ExtractedFactItem] = Field(default_factory=list)
    contributions: list[ExtractedFactItem] = Field(default_factory=list)
    limitations: list[ExtractedFactItem] = Field(default_factory=list)


# ============================================================
# NORMALIZATION & MOJIBAKE CLEANUP
# ============================================================

_MOJIBAKE_REPLACEMENTS: Tuple[Tuple[str, str], ...] = (
    ("â€¢", "•"),
    ("â€“", "–"),
    ("â€”", "—"),
    ("â€˜", "'"),
    ("â€™", "'"),
    ("â€œ", '"'),
    ("â€\x9d", '"'),
    ("â€¦", "..."),
    ("Â\xa0", " "),
    ("Â ", " "),
)

_CHAR_TRANSLATION = str.maketrans(
    {
        "\ufb00": "ff",
        "\ufb01": "fi",
        "\ufb02": "fl",
        "\ufb03": "ffi",
        "\ufb04": "ffl",
        "\u00ad": "",     # soft hyphen
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u00a0": " ",
    }
)

_MATH_SYMBOL_RE = re.compile(
    r"[∑∫∏√≤≥≠≈∈∉∀∃∂∇λθαβγδεμσπφωψΩΔ±×÷·→←↔≡∞⊂⊆∪∩ˆ~^]"
    r"|[\U0001d400-\U0001d7ff]"
    r"|\\(?:sum|frac|int|prod|sqrt|arg|min|max|mathcal|mathbb|text)\b"
)


def is_equation_block(text: str) -> bool:
    """Heuristically identify math-heavy blocks so normalization preserves formulas."""
    raw = (text or "").strip()
    if not raw or len(raw) < 4:
        return False

    math_hits = len(_MATH_SYMBOL_RE.findall(raw))
    op_hits = len(re.findall(r"[=+\-*/<>]", raw))
    has_eq_number = bool(re.search(r"\(\s*\d{1,3}\s*\)\s*$", raw))
    alpha_words = len(re.findall(r"\b[A-Za-z]{3,}\b", raw))

    if math_hits >= 3 and math_hits >= alpha_words * 0.25:
        return True
    if has_eq_number and (math_hits >= 1 or op_hits >= 2) and alpha_words <= 15:
        return True
    if re.search(r"\b(?:P|E|L)\s*\([^)]{2,}\)\s*=", raw):
        return True
    return False


def normalize_text(text: str, preserve_math: bool = False) -> str:
    """Normalize ligatures, soft hyphens, quotes, mojibake, and (for prose) hyphenation."""
    if not text:
        return ""

    cleaned = text
    for bad, good in _MOJIBAKE_REPLACEMENTS:
        if bad in cleaned:
            cleaned = cleaned.replace(bad, good)
    cleaned = cleaned.translate(_CHAR_TRANSLATION)

    if preserve_math:
        cleaned = re.sub(r"[ \t]+", " ", cleaned)
        return cleaned.strip()

    cleaned = re.sub(r"([A-Za-z])-\s*\n\s*([A-Za-z])", r"\1\2", cleaned)
    cleaned = re.sub(r"([A-Za-z])-\s+([a-z])", r"\1\2", cleaned)
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


# ============================================================
# SEMANTIC HEADING NORMALIZATION
# ============================================================

# Ordered by specificity so e.g. "limitations and future work" hits "limitations" before "future_work".
CANONICAL_SECTION_ALIASES: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("references", ("references", "bibliography", "works cited", "literature cited")),
    ("appendix", ("appendix", "appendices", "supplementary material", "supplementary")),
    ("acknowledgments", ("acknowledgments", "acknowledgements", "funding")),
    ("broader_impact", ("broader impact", "ethics statement", "societal impact")),
    ("abstract", ("abstract", "synopsis", "executive summary")),
    ("limitations", ("threats to validity", "limitation", "limitations", "weaknesses", "drawbacks")),
    ("future_work", ("future work", "future direction", "future directions", "open problem", "open challenge", "roadmap")),
    ("conclusion", ("concluding remarks", "conclusion", "conclusions", "closing remarks")),
    ("related_work", ("related work", "prior art", "prior work", "previous work", "existing work", "literature review", "literature survey", "background and context", "background")),
    ("results", ("experimental result", "main result", "empirical findings", "results", "result", "findings", "performance analysis")),
    ("discussion", ("discussion", "error analysis", "implications", "interpretation")),
    ("experiments", ("experimental setup", "experimental setting", "experimental design", "empirical evaluation", "empirical study", "experiments", "experiment", "implementation detail", "implementation", "evaluation", "ablation study", "ablation")),
    ("dataset", ("data collection", "data description", "data source", "dataset", "datasets", "benchmark corpus", "corpus")),
    ("methodology", ("proposed architecture", "proposed method", "proposed approach", "proposed framework", "proposed model", "our approach", "system design", "system architecture", "system model", "materials and methods", "problem formulation", "methodology", "methods", "method", "architecture", "framework", "approach")),
    ("introduction", ("introduction", "overview", "motivation")),
)

_EXACT_ALIAS_MAP: Dict[str, str] = {
    alias: canonical
    for canonical, aliases in CANONICAL_SECTION_ALIASES
    for alias in aliases
}

# Keyword-stem fallback rules (ordered by specificity).
_STEM_SECTION_RULES: Tuple[Tuple[str, str], ...] = (
    ("references", r"\b(?:refer\w*|bibliograph\w*|works?\s+cited|literature\s+cited)\b"),
    ("appendix", r"\b(?:append\w*|supplement\w*)\b"),
    ("acknowledgments", r"\b(?:acknowledg\w*|funding)\b"),
    ("broader_impact", r"\b(?:broader\s+impact|ethic\w*|societal\s+impact)\b"),
    ("limitations", r"\b(?:limit\w*|threat\w*|weakness\w*|drawback\w*)\b"),
    ("future_work", r"\b(?:future\w*|open\s+(?:problem|challenge)\w*)\b"),
    ("conclusion", r"\b(?:conclu\w*|closing\s+remark\w*)\b"),
    ("related_work", r"\b(?:relat\w*|prior\w*|backgr\w*|literature\w*)\b"),
    ("introduction", r"\b(?:intro\w*|motiv\w*|overview)\b"),
    ("experiments", r"\b(?:ablat\w*|experim\w*|evaluat\w*|empirical\w*)\b"),
    ("results", r"\b(?:result\w*|finding\w*)\b"),
    ("discussion", r"\b(?:discuss\w*|analysis|implicat\w*|interpret\w*)\b"),
    ("dataset", r"\b(?:dataset\w*|corpus|data\s+collection|data\s+description)\b"),
    ("methodology", r"\b(?:method\w*|approach\w*|architect\w*|framework\w*|system\w*|design\w*|model\w*|algorithm\w*)\b"),
    ("abstract", r"\b(?:abstract|synopsis|summary)\b"),
)

_LEADING_NUM_RE = re.compile(r"^(?:(?:\d+(?:\.\d+)*|[IVXLCDM]+|[A-Z])\.?\s+)+")


def _clean_heading_text(raw_heading: str) -> str:
    """Strip Markdown symbols, numbering/Roman prefixes, trailing punctuation, and extra spaces."""
    cleaned = normalize_text(raw_heading, preserve_math=False).replace("\n", " ").strip()
    if not cleaned:
        return ""
    cleaned = re.sub(r"^#{1,6}\s+", "", cleaned)
    cleaned = re.sub(r"[*`]+", "", cleaned)
    cleaned = re.sub(r"__+", "", cleaned)
    cleaned = cleaned.strip("_").strip()
    cleaned = re.sub(r"\s*[:.\-—]+\s*$", "", cleaned).strip()
    cleaned = _LEADING_NUM_RE.sub("", cleaned).strip()
    cleaned = cleaned.strip("_").strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned


def normalize_section_heading(raw_heading: str) -> str:
    """Multi-tier canonicalizer mapping arbitrary headings to canonical buckets or a clean slug."""
    cleaned = _clean_heading_text(raw_heading)
    if not cleaned:
        return "unknown"
    lower = cleaned.lower()

    # Tier 1: exact normalized dictionary match (fast path).
    exact = _EXACT_ALIAS_MAP.get(lower)
    if exact:
        return exact

    # Tier 2: broad alias substring / regex keyword-stem matching.
    for canonical, aliases in CANONICAL_SECTION_ALIASES:
        for alias in aliases:
            if re.search(rf"\b{re.escape(alias)}\b", lower) and len(lower.split()) <= 8:
                return canonical

    for canonical, pattern in _STEM_SECTION_RULES:
        if re.search(pattern, lower) and len(lower.split()) <= 8:
            return canonical

    # Tier 3: preserve cleaned lowercase slug instead of collapsing to "unknown".
    slug = re.sub(r"[^a-z0-9]+", "_", lower).strip("_")
    return slug or "unknown"


def normalize_heading(raw_heading: str) -> Optional[str]:
    """Map an arbitrary academic heading title to a canonical section category (None if invalid)."""
    cleaned = normalize_text(raw_heading, preserve_math=False).replace("\n", " ").strip()
    if not cleaned or len(cleaned) > 100 or cleaned.endswith((",", ";")):
        return None
    canonical = _clean_heading_text(cleaned)
    if not canonical or len(canonical) < 3:
        return None
    result = normalize_section_heading(cleaned)
    return None if result == "unknown" else result


def detect_section_heading(
    text: str,
    font_size: float = 0.0,
    body_font_size: float = 0.0,
    is_bold: bool = False,
) -> Optional[str]:
    """Classify a candidate heading using document-relative font/weight cues + semantic aliases."""
    cleaned = normalize_text(text, preserve_math=False).replace("\n", " ").strip()
    if not cleaned or len(cleaned) > 100:
        return None

    is_visually_heading = (
        body_font_size <= 0.0
        or font_size >= body_font_size * 1.05
        or is_bold
        or bool(re.match(r"^(?:\d+(?:\.\d+)*|[IVXLCDM]+)\.?\s+[A-Za-z]", cleaned))
        or cleaned.isupper()
    )
    if not is_visually_heading:
        return None

    return normalize_heading(cleaned)


def _split_inline_heading(block_text: str, font_size: float, body_font_size: float, is_bold: bool) -> Optional[Tuple[str, str, str]]:
    """Split a block whose leading heading is merged on the same line (e.g. ``1 INTRODUCTION In NLP...``)."""
    match = re.match(
        r"^(?P<head>(?:\d+(?:\.\d+)*|[IVXLCDM]+)\.?\s+[A-Z][A-Z\s&/\-]{2,45}?)(?=\s+[A-Z][a-z])(?P<rest>\s+.+)$",
        block_text.strip(),
        flags=re.DOTALL,
    )
    if not match:
        return None
    head_raw = match.group("head").strip()
    canonical = normalize_heading(head_raw)
    if not canonical:
        return None
    if body_font_size > 0 and font_size < body_font_size * 1.02 and not is_bold:
        return None
    return head_raw, canonical, match.group("rest").strip()


# ============================================================
# TABLE EXTRACTION & BBOX HELPERS
# ============================================================

def _bbox_overlaps(
    b1: Tuple[float, float, float, float],
    b2: Tuple[float, float, float, float],
    threshold: float = 0.35,
) -> bool:
    """Return True if the intersection covers >= ``threshold`` of ``b1``'s area."""
    x0 = max(b1[0], b2[0])
    y0 = max(b1[1], b2[1])
    x1 = min(b1[2], b2[2])
    y1 = min(b1[3], b2[3])
    if x1 <= x0 or y1 <= y0:
        return False
    inter_area = (x1 - x0) * (y1 - y0)
    b1_area = max((b1[2] - b1[0]) * (b1[3] - b1[1]), 1e-6)
    return (inter_area / b1_area) >= threshold


def table_to_markdown(rows: List[List[Any]]) -> str:
    """Convert a 2D list of extracted table cells into a clean Markdown table."""
    if not rows:
        return ""

    cleaned_rows: List[List[str]] = []
    for row in rows:
        if not row:
            continue
        cells = [
            normalize_text(str(cell if cell is not None else ""), preserve_math=False)
            .replace("\n", " ")
            .replace("|", "\\|")
            .strip()
            for cell in row
        ]
        if any(cells):
            cleaned_rows.append(cells)

    if not cleaned_rows:
        return ""

    max_cols = max(len(r) for r in cleaned_rows)
    padded = [r + [""] * (max_cols - len(r)) for r in cleaned_rows]

    header = padded[0]
    separator = ["---"] * max_cols
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(separator) + " |",
    ]
    for row in padded[1:]:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def _extract_page_tables(page: pymupdf.Page) -> List[Dict[str, Any]]:
    """Extract tables via PyMuPDF ``page.find_tables()`` as Markdown + bounding boxes."""
    extracted: List[Dict[str, Any]] = []
    try:
        finder = page.find_tables()
        tables = getattr(finder, "tables", None) or []
    except Exception:
        return extracted

    for tbl in tables:
        try:
            raw_rows = tbl.extract()
            md = table_to_markdown(raw_rows)
            if not md:
                continue
            bbox = tuple(float(v) for v in tbl.bbox)
            extracted.append(
                {
                    "type": "table",
                    "bbox": bbox,
                    "text": md,
                    "markdown": md,
                    "rows": len(raw_rows),
                    "font_size": 0.0,
                    "is_bold": False,
                }
            )
        except Exception:
            continue
    return extracted


# ============================================================
# COLUMN-AWARE READING ORDER
# ============================================================

def order_blocks_reading_order(
    blocks: List[Dict[str, Any]],
    page_width: float,
) -> List[Dict[str, Any]]:
    """Order page blocks into natural reading order (full-width bands, then left col, then right col)."""
    if not blocks:
        return []
    if page_width <= 0:
        return sorted(blocks, key=lambda b: (b["bbox"][1], b["bbox"][0]))

    mid_x = page_width / 2.0
    wide_threshold = page_width * 0.55

    def _is_full_width(b: Dict[str, Any]) -> bool:
        x0, _, x1, _ = b["bbox"]
        return (x1 - x0) >= wide_threshold or (x0 < mid_x * 0.85 and x1 > mid_x * 1.15)

    sorted_y = sorted(blocks, key=lambda b: (b["bbox"][1], b["bbox"][0]))
    left_narrow = [b for b in sorted_y if not _is_full_width(b) and ((b["bbox"][0] + b["bbox"][2]) / 2.0) < mid_x]
    right_narrow = [b for b in sorted_y if not _is_full_width(b) and ((b["bbox"][0] + b["bbox"][2]) / 2.0) >= mid_x]
    if not left_narrow or not right_narrow:
        return sorted_y

    ordered: List[Dict[str, Any]] = []
    current_band: List[Dict[str, Any]] = []

    def _flush_band(band: List[Dict[str, Any]]) -> None:
        if not band:
            return
        left = [b for b in band if ((b["bbox"][0] + b["bbox"][2]) / 2.0) < mid_x]
        right = [b for b in band if ((b["bbox"][0] + b["bbox"][2]) / 2.0) >= mid_x]
        left.sort(key=lambda b: (b["bbox"][1], b["bbox"][0]))
        right.sort(key=lambda b: (b["bbox"][1], b["bbox"][0]))
        ordered.extend(left)
        ordered.extend(right)

    for block in sorted_y:
        if _is_full_width(block):
            _flush_band(current_band)
            current_band = []
            ordered.append(block)
        else:
            current_band.append(block)

    _flush_band(current_band)
    return ordered


def _extract_dict_text_blocks(page: pymupdf.Page) -> Tuple[List[Dict[str, Any]], List[float]]:
    """Extract prose blocks with bbox, font size, bold metadata, and raw span sizes."""
    raw_dict = page.get_text("dict") or {}
    raw_blocks = raw_dict.get("blocks") or []

    span_sizes_page: List[float] = []
    blocks: List[Dict[str, Any]] = []

    for blk in raw_blocks:
        if blk.get("type") != 0:
            continue
        bbox = tuple(float(v) for v in blk.get("bbox", (0.0, 0.0, 0.0, 0.0)))
        lines_text: List[str] = []
        span_sizes: List[float] = []
        bold_chars = 0
        total_chars = 0

        for line in blk.get("lines") or []:
            spans = line.get("spans") or []
            if not spans:
                continue
            parts: List[str] = []
            for span in spans:
                stxt = span.get("text") or ""
                if not stxt:
                    continue
                parts.append(stxt)
                sz = float(span.get("size") or 0.0)
                if sz > 0:
                    span_sizes.append(sz)
                    if stxt.strip():
                        span_sizes_page.append(sz)
                flags = int(span.get("flags") or 0)
                font_name = str(span.get("font") or "").lower()
                is_span_bold = bool(flags & 16) or "bold" in font_name or "medi" in font_name
                nchars = len(stxt.strip())
                total_chars += nchars
                if is_span_bold:
                    bold_chars += nchars
            line_str = "".join(parts).strip()
            if line_str:
                lines_text.append(line_str)

        joined = "\n".join(lines_text).strip()
        if not joined:
            continue

        blocks.append(
            {
                "type": "text",
                "bbox": bbox,
                "text": joined,
                "font_size": max(span_sizes) if span_sizes else 0.0,
                "is_bold": total_chars > 0 and (bold_chars / total_chars) >= 0.7,
            }
        )

    return blocks, span_sizes_page


# ============================================================
# PRIMARY PARSER (pymupdf4llm) + FALLBACK PARSER (PyMuPDF dict)
# ============================================================

def _extract_markdown_tables_from_text(md_text: str) -> List[str]:
    """Detect contiguous GFM table blocks inside Markdown output."""
    tables: List[str] = []
    current: List[str] = []
    for line in md_text.splitlines():
        if line.strip().startswith("|") and line.strip().endswith("|"):
            current.append(line.strip())
        else:
            if len(current) >= 3 and any("---" in c for c in current[1:2]):
                tables.append("\n".join(current))
            current = []
    if len(current) >= 3 and any("---" in c for c in current[1:2]):
        tables.append("\n".join(current))
    return tables


def _extract_with_pymupdf4llm(pdf_path: str) -> Optional[List[Dict[str, Any]]]:
    """Use ``pymupdf4llm`` with ``page_chunks=True`` when installed; return None otherwise."""
    try:
        import pymupdf4llm  # type: ignore[import-not-found]
    except ImportError:
        return None

    chunks = pymupdf4llm.to_markdown(pdf_path, page_chunks=True)
    if not isinstance(chunks, list):
        return None

    pages: List[Dict[str, Any]] = []
    current_section = "unknown"

    for idx, chunk in enumerate(chunks, start=1):
        meta = chunk.get("metadata") or {}
        page_number = int(meta.get("page") or idx)
        raw_md = str(chunk.get("text") or "").strip()
        if not raw_md:
            continue

        page_tables = _extract_markdown_tables_from_text(raw_md)
        page_equations: List[str] = []
        structured_blocks: List[Dict[str, Any]] = []
        detected_headings: List[Dict[str, Any]] = []
        page_sections_map: Dict[str, List[str]] = {}
        page_text_parts: List[str] = []

        for para in re.split(r"\n\s*\n", raw_md):
            para = para.strip()
            if not para:
                continue

            heading_match = re.match(r"^(#{1,6})\s+(.+)$", para)
            if heading_match:
                raw_heading = heading_match.group(2).replace("**", "").strip()
                raw_heading = re.sub(r"^\*+|\*+$", "", raw_heading).strip()
                canonical_match = normalize_heading(raw_heading)
                canonical = canonical_match or current_section
                if canonical_match:
                    current_section = canonical
                    detected_headings.append(
                        {
                            "raw_heading": raw_heading,
                            "canonical_section": canonical,
                            "page_number": page_number,
                        }
                    )
                page_text_parts.append(raw_heading)
                structured_blocks.append(
                    {
                        "type": "heading",
                        "page_number": page_number,
                        "section": current_section,
                        "raw_heading": raw_heading,
                        "text": raw_heading,
                    }
                )
                continue

            if para.startswith("|") and "---" in para:
                page_text_parts.append(para)
                structured_blocks.append(
                    {
                        "type": "table",
                        "page_number": page_number,
                        "section": current_section,
                        "text": para,
                    }
                )
                page_sections_map.setdefault(current_section, []).append(para)
                continue

            eq = is_equation_block(para)
            cleaned = normalize_text(para, preserve_math=eq)
            if not cleaned:
                continue
            if eq:
                page_equations.append(cleaned)
            effective_section = (
                "abstract"
                if (page_number == 1 and current_section == "unknown")
                else current_section
            )
            page_text_parts.append(cleaned)
            structured_blocks.append(
                {
                    "type": "equation" if eq else "prose",
                    "page_number": page_number,
                    "section": effective_section,
                    "text": cleaned,
                }
            )
            page_sections_map.setdefault(effective_section, []).append(cleaned)

        combined_text = "\n\n".join(page_text_parts).strip()
        if combined_text:
            pages.append(
                {
                    "page": page_number,
                    "parser": "pymupdf4llm",
                    "text": combined_text,
                    "tables": page_tables,
                    "equations": page_equations,
                    "detected_headings": detected_headings,
                    "sections": {k: "\n\n".join(v) for k, v in page_sections_map.items()},
                    "blocks": structured_blocks,
                }
            )
    return pages


def _extract_with_pymupdf_dict(pdf_path: str) -> List[Dict[str, Any]]:
    """Fallback layout-aware parser using PyMuPDF ``get_text('dict')`` and document-wide font baseline."""
    raw_pages: List[Tuple[int, float, List[Dict[str, Any]], List[Dict[str, Any]]]] = []
    all_doc_sizes: List[float] = []

    with pymupdf.open(pdf_path) as doc:
        for page_number, page in enumerate(doc, start=1):
            page_width = float(page.rect.width or 0.0)
            tables = _extract_page_tables(page)
            table_bboxes = [t["bbox"] for t in tables]
            raw_blocks, page_sizes = _extract_dict_text_blocks(page)
            all_doc_sizes.extend(page_sizes)

            prose_blocks = [
                blk
                for blk in raw_blocks
                if not any(_bbox_overlaps(blk["bbox"], tb) for tb in table_bboxes)
            ]
            raw_pages.append((page_number, page_width, prose_blocks, tables))

    doc_body_font_size = float(statistics.median(all_doc_sizes)) if all_doc_sizes else 0.0

    pages: List[Dict[str, Any]] = []
    current_section = "unknown"

    for page_number, page_width, prose_blocks, tables in raw_pages:
        ordered_blocks = order_blocks_reading_order(prose_blocks + tables, page_width)

        structured_blocks: List[Dict[str, Any]] = []
        page_tables: List[str] = []
        page_equations: List[str] = []
        detected_headings: List[Dict[str, Any]] = []
        page_sections_map: Dict[str, List[str]] = {}
        page_text_parts: List[str] = []

        for blk in ordered_blocks:
            if blk["type"] == "table":
                md = blk["markdown"]
                page_tables.append(md)
                page_text_parts.append(md)
                structured_blocks.append(
                    {
                        "type": "table",
                        "page_number": page_number,
                        "section": current_section,
                        "text": md,
                    }
                )
                page_sections_map.setdefault(current_section, []).append(md)
                continue

            raw_text = blk["text"]
            detected = detect_section_heading(
                raw_text,
                font_size=blk["font_size"],
                body_font_size=doc_body_font_size,
                is_bold=blk["is_bold"],
            )
            if detected:
                raw_heading = normalize_text(raw_text, preserve_math=False).replace("\n", " ").strip()
                current_section = detected
                detected_headings.append(
                    {
                        "raw_heading": raw_heading,
                        "canonical_section": detected,
                        "page_number": page_number,
                    }
                )
                page_text_parts.append(raw_heading)
                structured_blocks.append(
                    {
                        "type": "heading",
                        "page_number": page_number,
                        "section": current_section,
                        "raw_heading": raw_heading,
                        "text": raw_heading,
                    }
                )
                continue

            # Split inline same-line heading merged into start of a paragraph block (e.g. ACM PDFs).
            inline_split = _split_inline_heading(raw_text, blk["font_size"], doc_body_font_size, blk["is_bold"])
            if inline_split:
                raw_heading, canonical, remainder = inline_split
                current_section = canonical
                detected_headings.append(
                    {
                        "raw_heading": raw_heading,
                        "canonical_section": canonical,
                        "page_number": page_number,
                    }
                )
                page_text_parts.append(raw_heading)
                structured_blocks.append(
                    {
                        "type": "heading",
                        "page_number": page_number,
                        "section": current_section,
                        "raw_heading": raw_heading,
                        "text": raw_heading,
                    }
                )
                raw_text = remainder

            # Split heading occupying the first line of a multi-line block.
            lines_in_blk = raw_text.splitlines()
            if len(lines_in_blk) > 1:
                first_line = lines_in_blk[0].strip()
                first_detected = detect_section_heading(
                    first_line,
                    font_size=blk["font_size"],
                    body_font_size=doc_body_font_size,
                    is_bold=blk["is_bold"],
                )
                if first_detected:
                    raw_heading = normalize_text(first_line, preserve_math=False).strip()
                    current_section = first_detected
                    detected_headings.append(
                        {
                            "raw_heading": raw_heading,
                            "canonical_section": first_detected,
                            "page_number": page_number,
                        }
                    )
                    page_text_parts.append(raw_heading)
                    structured_blocks.append(
                        {
                            "type": "heading",
                            "page_number": page_number,
                            "section": current_section,
                            "raw_heading": raw_heading,
                            "text": raw_heading,
                        }
                    )
                    raw_text = "\n".join(lines_in_blk[1:]).strip()
                    if not raw_text:
                        continue

            eq = is_equation_block(raw_text)
            cleaned = normalize_text(raw_text, preserve_math=eq)
            if not cleaned:
                continue

            if eq:
                page_equations.append(cleaned)
            effective_section = (
                "abstract"
                if (page_number == 1 and current_section == "unknown")
                else current_section
            )
            page_text_parts.append(cleaned)
            structured_blocks.append(
                {
                    "type": "equation" if eq else "prose",
                    "page_number": page_number,
                    "section": effective_section,
                    "text": cleaned,
                }
            )
            page_sections_map.setdefault(effective_section, []).append(cleaned)

        combined_text = "\n\n".join(page_text_parts).strip()
        if combined_text:
            pages.append(
                {
                    "page": page_number,
                    "parser": "pymupdf_dict",
                    "body_font_size": round(doc_body_font_size, 2),
                    "text": combined_text,
                    "tables": page_tables,
                    "equations": page_equations,
                    "detected_headings": detected_headings,
                    "sections": {k: "\n\n".join(v) for k, v in page_sections_map.items()},
                    "blocks": structured_blocks,
                }
            )

    return pages


def extract_structured_pages(pdf_path: str) -> List[Dict[str, Any]]:
    """Extract layout-aware pages using ``pymupdf4llm`` when installed, else PyMuPDF dict fallback."""
    llm_pages = _extract_with_pymupdf4llm(pdf_path)
    if llm_pages is not None:
        return llm_pages
    return _extract_with_pymupdf_dict(pdf_path)


def extract_pages(pdf_path: str) -> List[Dict[str, Any]]:
    """Backward-compatible wrapper around ``extract_structured_pages()``."""
    return extract_structured_pages(pdf_path)


def filter_out_references(pages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Exclude ``references`` blocks from pages before running technical fact extraction."""
    filtered: List[Dict[str, Any]] = []
    for page in pages:
        blocks = page.get("blocks")
        if not blocks:
            filtered.append(page)
            continue
        kept_blocks = [b for b in blocks if b.get("section") != "references"]
        if not kept_blocks:
            continue
        kept_text = "\n\n".join(b["text"] for b in kept_blocks if b.get("text"))
        if not kept_text.strip():
            continue
        updated = dict(page)
        updated["text"] = kept_text
        updated["blocks"] = kept_blocks
        filtered.append(updated)
    return filtered


# ============================================================
# HYBRID FACT EXTRACTION (HEURISTIC + OPTIONAL LLM)
# ============================================================

def extract_facts_heuristic(pages: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Run the deterministic offline extractor with references cleanly excluded."""
    facts_pages = filter_out_references(pages)
    return extract_technical_facts(pages=facts_pages)


def extract_facts_llm(
    sections: List[Dict[str, Any]] | Dict[str, Any],
    provider: str = "gemini",
) -> Dict[str, Any]:
    """Extract domain-agnostic facts using an LLM and strict Pydantic structured output.

    Uses lazy import of ``research_intelligence.llm_client.invoke_structured`` so
    this script stays usable offline without LangChain or API keys installed.
    """
    repo_root = str(Path(__file__).resolve().parent.parent)
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)

    from research_intelligence.llm_client import invoke_structured

    system_prompt = (
        "You are a precise scientific information extractor. Given structured sections "
        "from an academic paper, extract verbatim-grounded items for: datasets, "
        "models_methods, metrics, contributions, and limitations.\n"
        "Strict rules:\n"
        "- `section`: MUST be one of the canonical lowercase keys: "
        "`abstract`, `introduction`, `related_work`, `methodology`, `experiments`, "
        "`results`, `discussion`, `limitations`, `conclusion`, `appendix` "
        "(or a clean lowercase slug if none match). Never copy raw Roman numerals or uppercase headings.\n"
        "- `metrics`: Whenever a metric has an associated score/value in text or tables "
        "(e.g., \"Validation Accuracy: 98.12%\", \"F1: 87.4\", \"BLEU: 28.4\"), extract the "
        "metric name TOGETHER with its value — not just the bare metric name. Include "
        "domain-specific evaluation indices/scores (e.g., \"Water Quality Index (WQI)\") when "
        "used to evaluate system output.\n"
        "- `limitations`: Extract limitations, constraints, failure modes, assumptions, or "
        "unaddressed scope of THIS paper's proposed method or experiments—including capabilities "
        "explicitly deferred to future work. Do NOT extract problems or weaknesses of "
        "prior/traditional methods mentioned only as motivation in the Abstract or Introduction.\n"
        "- `models_methods`: Extract the paper's proposed model(s)/framework(s)/pipeline(s) "
        "and key experimental baselines that are actually evaluated or directly compared. "
        "Do NOT extract unrelated methods mentioned only in passing in Related Work.\n"
        "- Every item MUST include a concise `value`, canonical `section`, accurate 1-based "
        "`page_number` (when known, else null), and an exact verbatim `evidence_quote` copied "
        "from the input text. Do NOT invent facts not present in the text."
    )
    user_prompt = json.dumps(sections, indent=2, ensure_ascii=False)
    result = invoke_structured(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        schema=StructuredPaperFacts,
        provider=provider,
    )
    dumped = result.model_dump()
    for category in ("datasets", "models_methods", "metrics", "contributions", "limitations"):
        for item in dumped.get(category) or []:
            if not isinstance(item, dict):
                continue
            normalized_section = normalize_section_heading(str(item.get("section") or ""))
            if item.get("page_number") == 1 and normalized_section == "unknown":
                normalized_section = "abstract"
            item["section"] = normalized_section
    return dumped


# ============================================================
# FORMATTED DISPLAY & SAVE
# ============================================================

def section_header(title: str) -> None:
    print("\n" + "=" * 60)
    print(f"  {title}")
    print("=" * 60)


def display_report(facts: dict, pdf_name: str) -> None:
    print("\n" + "=" * 60)
    print("   TECHNICAL FACT EXTRACTION REPORT")
    print("=" * 60)
    print(f"  File : {pdf_name}")
    print(f"  Time : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    section_header("ALGORITHMS & MODEL VARIANTS")
    algorithms = facts.get("algorithms", [])
    if not algorithms:
        print("  (none detected)")
    else:
        for alg in algorithms:
            name = alg.get("name", "?")
            pages = alg.get("pages") or ([alg.get("page")] if alg.get("page") else [])
            print(f"  * {name}  -- page(s) {', '.join(str(p) for p in pages if p) or '?'}")

    section_header("DATASETS")
    datasets = facts.get("datasets", [])
    if not datasets:
        print("  (none detected)")
    else:
        for ds in datasets:
            print(f"  * {ds.get('name', '?')}")

    section_header("METRICS & RESULTS")
    metrics = facts.get("metrics_and_results", [])
    if not metrics:
        print("  (none detected)")
    else:
        for m in metrics:
            print(f"  * {m.get('metric_name', '?')}: {m.get('raw_value', '?')}{m.get('unit') or ''} (p.{m.get('page', '?')})")

    section_header("SUMMARY COUNTS")
    print(f"  Algorithms detected     : {len(algorithms)}")
    print(f"  Techniques detected     : {len(facts.get('techniques_and_architectures', []))}")
    print(f"  Datasets detected       : {len(datasets)}")
    print(f"  Contributions detected  : {len(facts.get('contributions', []))}")
    print(f"  Limitations detected    : {len(facts.get('limitations', []))}")
    print("=" * 60)


def save_json(facts: dict, pdf_path: str) -> str:
    pdf = Path(pdf_path)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_dir = pdf.parent.parent / "dataset" / "metadata" / "review_reports"
    if not report_dir.exists():
        report_dir = pdf.parent
    report_dir.mkdir(parents=True, exist_ok=True)
    out_path = report_dir / f"technical_facts_{pdf.stem}_{timestamp}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(facts, f, indent=2, ensure_ascii=False)
    return str(out_path)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Format-agnostic PDF technical fact extractor (hybrid heuristic + optional LLM)."
    )
    parser.add_argument("pdf", help="Path to the input PDF file.")
    parser.add_argument("--mode", choices=["heuristic", "llm", "auto"], default="heuristic")
    parser.add_argument("--provider", default="gemini", help="LLM provider when --mode llm.")
    parser.add_argument("--json", action="store_true", dest="raw_json", help="Print raw JSON output.")
    parser.add_argument("--save", action="store_true", help="Save extracted facts as JSON.")
    args = parser.parse_args()

    pdf_path = args.pdf.strip().strip('"')
    if not os.path.isfile(pdf_path) or not pdf_path.lower().endswith(".pdf"):
        print(f"Error: Valid PDF file not found -- {pdf_path}")
        sys.exit(1)

    pages = extract_pages(pdf_path)
    if not pages:
        print("Error: No text could be extracted.")
        sys.exit(1)

    if args.mode == "llm":
        facts = extract_facts_llm(filter_out_references(pages), provider=args.provider)
    else:
        facts = extract_facts_heuristic(pages)

    if args.raw_json:
        print(json.dumps(facts, indent=2, ensure_ascii=False))
    else:
        display_report(facts, os.path.basename(pdf_path))

    if args.save:
        saved_path = save_json(facts, pdf_path)
        print(f"\nJSON report saved to:\n  {saved_path}")


if __name__ == "__main__":
    main()
