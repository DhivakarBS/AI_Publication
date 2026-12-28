"""Deterministic PyMuPDF reference extractor preserving page and line provenance."""

from __future__ import annotations

from pathlib import Path
import re
from typing import Any

import pymupdf as fitz

from .schemas import ParsedReference

_LIGATURE_MAP = str.maketrans(
    {
        "\ufb00": "ff",
        "\ufb01": "fi",
        "\ufb02": "fl",
        "\ufb03": "ffi",
        "\ufb04": "ffl",
        "\u00ad": "",
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": "-",
    }
)

_REF_HEADING_RE = re.compile(
    r"^\s*(?:[#*_`]+\s*)*(?:(?:\d+|[IVXLCM]+)\.?\s+)?"
    r"(?:references|bibliography|works\s+cited|literature\s+cited)\s*[:.]?\s*(?:[*_`]+)?\s*$",
    re.IGNORECASE,
)

_STOP_HEADING_RE = re.compile(
    r"^\s*(?:[#*_`]+\s*)*(?:(?:[A-Z]|\d+|[IVXLCM]+)\.?\s+)?"
    r"(?:appendix|appendices|supplementary(?:\s+material|\s+information)?|"
    r"acknowledg(?:e)?ments|ethics\s+statement|broader\s+impact)\s*[:.]?\s*(?:[*_`]+)?\s*$",
    re.IGNORECASE,
)

_NUMBERED_START_RE = re.compile(r"^\s*(?:\[(\d{1,4})\]|(\d{1,4})[\.\)]|[•\-\*])\s+")
_LEADING_MARKER_STRIP_RE = re.compile(r"^\s*(?:\[\d+\]|\d+[\.\)]\s+|[•\-\*]\s+)\s*")
_AUTHOR_YEAR_START_RE = re.compile(
    r"^\s*[A-Z][A-Za-z'`\-]{1,28}(?:,\s+[A-Z]\.|(?:\s+[A-Z]\.){1,2}|\s+(?:and|&)\s+[A-Z]|\s+et\s+al\.).{0,120}\b(?:19|20)\d{2}[a-z]?\b"
)

_DOI_RE = re.compile(r"(?:https?://(?:dx\.)?doi\.org/|doi:\s*)?(10\.\d{4,9}/[^\s\"'<>\[\]{};,]+)", re.IGNORECASE)
_WRAPPED_DOI_RE = re.compile(r"(10\.\d{4,9}/[^\s]*[-/])\s+([A-Za-z0-9._()/:-]+)")
_WRAPPED_URL_RE = re.compile(r"(https?://[^\s]*[-/])\s+([A-Za-z0-9._/?#&=:%-]+)", re.IGNORECASE)
_ORG_YEAR_START_RE = re.compile(r"^\s*[A-Z][^.\n]{2,90}\(\d{4}[a-z]?\)[.,]")
_PREV_ENTRY_END_RE = re.compile(
    r"(?:[.!?]|https?://\S+|\bwww\.\S+|\bpp?\.\s*\d+(?:\s*[-–]\s*\d+)?|\b\d{1,5}\s*[-–]\s*\d{1,5})\s*$",
    re.IGNORECASE,
)
_ARXIV_RE = re.compile(r"\barxiv\s*:\s*(\d{4}\.\d{4,5}(?:v\d+)?)\b", re.IGNORECASE)
_YEAR_RE = re.compile(r"\b((?:19|20)\d{2})[a-z]?\b")
_QUOTED_TITLE_RE = re.compile(r'"([^"]{10,260})"')


_ACCESS_METADATA_RE = re.compile(
    r"(?:\[\s*online\s*\]\.?\s*)?"
    r"(?:last\s+accessed|accessed\s+on|accessed\s*:|retrieved\s+from|"
    r"available\s+at\s*:?|available\s*:|online\s*:)\s*.*$",
    re.IGNORECASE,
)
_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_HYPHEN_WRAP_SPACE_RE = re.compile(r"([A-Za-z])-\s+([a-z])")
_INITIAL_RE = re.compile(r"\b[A-Z]\.")
_VENUE_PATTERN_RE = re.compile(
    r"(?:^\s*in\s*:|\bproceedings\s+of\b|\bproc\.\s|\bvol\.\s*\d|\bno\.\s*\d|"
    r"\bpp?\.\s*\d|\bissue\s+\d|\bpages?\s+\d|\bed(?:s)?\.\s|\barxiv\s*:|"
    r"\bisbn\b|\bissn\b|\blncs\b|\bdoi\s*:|\b\d+\s*\(\s*\d+\s*\)|"
    r"\b\d{1,5}\s*[-–]\s*\d{1,5}\b\s*$)",
    re.IGNORECASE,
)
_DATE_ONLY_RE = re.compile(
    r"^[\s(),.:;\-–]*"
    r"(?:(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?\s+)?"
    r"(?:\d{1,2}[,.\s]+)?"
    r"(?:19|20)\d{2}[a-z]?"
    r"(?:[,\s]+(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?(?:\s+\d{1,2})?)?"
    r"[\s(),.:;\-–]*$",
    re.IGNORECASE,
)
_MONTH_RE = re.compile(
    r"\b(?:january|february|march|april|may|june|july|august|september|october|november|december|"
    r"jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec)\b",
    re.IGNORECASE,
)


def _clean_text(text: str) -> str:
    cleaned = (text or "").translate(_LIGATURE_MAP)
    cleaned = re.sub(r"-\s*\r?\n\s*", "", cleaned)
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    return cleaned.strip()


def _rejoin_wrapped_identifiers(text: str) -> str:
    """Rejoin line-wrapped DOIs and URLs broken across '-' or '/' boundaries."""
    out = text
    for _ in range(3):
        updated = _WRAPPED_DOI_RE.sub(r"\1\2", out)
        updated = _WRAPPED_URL_RE.sub(r"\1\2", updated)
        if updated == out:
            break
        out = updated
    return out


def _clean_reference_block(text: str) -> str:
    """Normalize a full reference string before segmenting titles/authors.

    Rejoins line-wrapped DOIs/URLs and mid-word line-wrap hyphens, and strips trailing
    access/retrieval metadata, bare URLs, and DOIs so they can never be picked as titles.
    """
    cleaned = (text or "").translate(_LIGATURE_MAP)
    cleaned = re.sub(r"[\r\n]+", " ", cleaned)
    # Rejoin wrapped DOIs/URLs BEFORE collapsing hyphen-space-lowercase so DOI hyphens stay intact.
    cleaned = _rejoin_wrapped_identifiers(cleaned)
    cleaned = _HYPHEN_WRAP_SPACE_RE.sub(r"\1\2", cleaned)
    cleaned = _ACCESS_METADATA_RE.sub(" ", cleaned)
    cleaned = _DOI_RE.sub(" ", cleaned)
    cleaned = _URL_RE.sub(" ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned.strip()


def _is_author_like_segment(seg: str) -> bool:
    s = seg.strip()
    if not s:
        return True
    if re.match(r"^(?:and|&|et\s+al\.?)\b", s, re.IGNORECASE):
        return True
    if re.search(r"\bet\s+al\.?$", s, re.IGNORECASE) and len(_INITIAL_RE.findall(s)) >= 1:
        return True
    initials = _INITIAL_RE.findall(s)
    words = s.split()
    if len(initials) >= 2 and (len(initials) / float(max(1, len(words)))) >= 0.25:
        return True
    # Multiple "Surname, I." pairs (e.g., "Smith, J., Lee, K.")
    if len(re.findall(r"[A-Z][a-z'`\-]+,\s+[A-Z]\.", s)) >= 1 and len(words) <= 14:
        return True
    return False


def _is_venue_like_segment(seg: str) -> bool:
    s = seg.strip()
    if not s:
        return True
    if _VENUE_PATTERN_RE.search(s):
        return True
    # Short bibliographic tag ending in numeric year/volume only (e.g., "NeurIPS 2020").
    words = s.split()
    if len(words) <= 4 and re.search(r"\b(?:19|20)\d{2}\b", s) and not re.search(r"[a-z]{5,}\s+[a-z]{5,}", s):
        return True
    return False


def _is_date_or_access_segment(seg: str) -> bool:
    s = seg.strip()
    if not s:
        return True
    if _DATE_ONLY_RE.match(s):
        return True
    if re.search(r"\b(?:last\s+accessed|accessed\s+on|retrieved\s+from|available\s+at)\b", s, re.IGNORECASE):
        return True
    return False


def is_plausible_scholarly_title(title: str | None) -> bool:
    """Return True if ``title`` looks like a real scholarly title (not author/venue/date noise)."""
    s = " ".join(str(title or "").split()).strip(" .,;:'\"()")
    if len(s) < 10:
        return False
    if _is_author_like_segment(s) or _is_venue_like_segment(s) or _is_date_or_access_segment(s):
        return False
    if _DOI_RE.search(s) or _URL_RE.search(s):
        return False
    alpha_words = [w for w in re.findall(r"[A-Za-z][A-Za-z'\-]*", s) if len(w) >= 2]
    if len(alpha_words) < 3:
        return False
    alpha_chars = sum(1 for ch in s if ch.isalpha())
    if (alpha_chars / float(len(s))) < 0.55:
        return False
    return True


def _normalize_doi(raw_doi: str) -> str:
    doi = (raw_doi or "").strip().rstrip(".,;)]")
    doi = re.sub(r"^https?://(?:dx\.)?doi\.org/", "", doi, flags=re.IGNORECASE)
    doi = re.sub(r"^doi:\s*", "", doi, flags=re.IGNORECASE)
    return doi.strip()


def _extract_authors(raw_text: str) -> list[str]:
    """Extract leading author surnames conservatively before year or quoted title."""
    head = raw_text
    head = _LEADING_MARKER_STRIP_RE.sub("", head)
    year_match = re.search(r"\(\s*(?:19|20)\d{2}[a-z]?\s*\)", head)
    if year_match:
        head = head[: year_match.start()]
    else:
        quote_match = _QUOTED_TITLE_RE.search(head)
        if quote_match:
            head = head[: quote_match.start()]
        else:
            first_period = re.search(r"(?<=[a-z]{2})\.\s+[A-Z]", head)
            if first_period:
                head = head[: first_period.start()]

    head = re.sub(r"\bet\s+al\.?", "", head, flags=re.IGNORECASE)
    head = re.sub(r"\band\b", ",", head, flags=re.IGNORECASE)
    head = head.replace("&", ",")

    authors: list[str] = []
    seen: set[str] = set()
    for part in head.split(","):
        cleaned = re.sub(r"\b[A-Z]\.?(?=\s|$)", "", part).strip(" .;:()")
        cleaned = " ".join(cleaned.split())
        if len(cleaned) < 2 or len(cleaned) > 40 or any(ch.isdigit() for ch in cleaned):
            continue
        low = cleaned.lower()
        if low in seen:
            continue
        seen.add(low)
        authors.append(cleaned)
        if len(authors) >= 6:
            break
    return authors


def _split_reference_segments(body: str) -> list[str]:
    """Split a cleaned reference into candidate title/metadata segments across styles."""
    # Replace structural year boundaries like "(2020).", "2020.", "2020, Mar." with a sentinel.
    marked = re.sub(
        r"\(\s*(?:19|20)\d{2}[a-z]?(?:,\s*[A-Za-z]+\.?(?:\s+\d{1,2})?)?\s*\)\s*[.:]?",
        " || ",
        body,
    )
    marked = re.sub(
        r"(?<=\s)(?:19|20)\d{2}[a-z]?(?:,\s*[A-Za-z]+\.?(?:\s+\d{1,2})?)?\s*[.,;:]\s+",
        " || ",
        marked,
    )
    # Springer/LNCS "Author, A.: Title." colon delimiter after an author initial.
    marked = re.sub(r"(?<=[A-Z]\.)\s*:\s+", " || ", marked)
    # Generic "In:" / "In Proceedings" / trailing "pp. 1-40" or "vol. 3" boundary before venue/pages.
    marked = re.sub(
        r"\.\s+(?=[Ii]n\s*:|[Ii]n\s+[Pp]roceedings\b|[Pp]roceedings\s+of\b|(?:pp?|vol|no|issue)\.\s*\d)",
        " || ",
        marked,
        flags=re.IGNORECASE,
    )
    # Semicolons and sentence periods NOT immediately preceded by a single capital initial or 'al'/'pp'/'vol'/'no'/'eds'.
    marked = re.sub(r";\s+", " || ", marked)
    marked = re.sub(
        r"(?<!\b[A-Z])(?<!\bal)(?<!\bpp)(?<!\bvol)(?<!\bno)(?<!\bed)(?<!\beds)(?<!\bproc)(?<!\bfig)(?<!\bet)\.\s+(?=[A-Z0-9])",
        " || ",
        marked,
    )
    return [seg.strip(" .,;:") for seg in marked.split("||") if seg.strip(" .,;:")]


def _score_title_segment(seg: str, idx: int, total: int) -> float:
    """Score a candidate segment higher when it resembles a real academic title."""
    s = seg.strip(" .,;:")
    if not s or len(s) < 10:
        return -100.0
    if _is_author_like_segment(s) or _is_date_or_access_segment(s):
        return -80.0
    if _is_venue_like_segment(s):
        return -60.0

    words = s.split()
    n_words = len(words)
    alpha_chars = sum(1 for ch in s if ch.isalpha())
    alpha_ratio = alpha_chars / float(max(1, len(s)))
    if alpha_ratio < 0.55 or n_words < 2:
        return -40.0

    score = 0.0
    # Sweet-spot title length: 4-22 words (still accepts 3-30 words).
    if 4 <= n_words <= 22:
        score += 35.0
    elif 3 <= n_words <= 30:
        score += 22.0
    else:
        score -= 10.0

    score += alpha_ratio * 20.0
    # Reward informative word length and penalize excess digits/punctuation.
    digit_ratio = sum(1 for ch in s if ch.isdigit()) / float(max(1, len(s)))
    score -= digit_ratio * 40.0
    if len(_INITIAL_RE.findall(s)) > 0:
        score -= 15.0 * len(_INITIAL_RE.findall(s))
    if _MONTH_RE.search(s) and n_words <= 4:
        score -= 20.0

    # Slight preference for early-middle segments right after the author/year block.
    if idx == 0 and total > 1:
        score -= 5.0
    elif idx == 1:
        score += 6.0
    elif idx == 2:
        score += 3.0

    return score


def _extract_title(raw_text: str) -> str:
    """Extract the most likely paper title across IEEE, APA, Springer/LNCS, ACM, Vancouver, and web styles."""
    cleaned = _clean_reference_block(raw_text)
    body = _LEADING_MARKER_STRIP_RE.sub("", cleaned).strip()
    if not body:
        return ""

    # 1. Quoted titles (IEEE / ACM style) take priority when they pass sanity checks.
    for match in _QUOTED_TITLE_RE.finditer(body):
        candidate = " ".join(match.group(1).split()).strip(" .,;:")
        if is_plausible_scholarly_title(candidate):
            return candidate

    # 2. Score structural segments across APA, Springer/LNCS, ACM, Vancouver, and web styles.
    segments = _split_reference_segments(body)
    best_seg = ""
    best_score = -1e9
    for idx, seg in enumerate(segments):
        sc = _score_title_segment(seg, idx, len(segments))
        if sc > best_score:
            best_score = sc
            best_seg = seg

    if best_seg and best_score > 0.0:
        return best_seg.strip(" .,;:")

    # 3. Fallback: first segment that isn't empty/date/URL (verifier's sanity guard protects against false positives).
    for seg in segments:
        if len(seg) >= 8 and not _is_date_or_access_segment(seg):
            return seg.strip(" .,;:")
    return body[:220].strip(" .,;:")


def _parse_entry(
    ref_id: str,
    lines: list[tuple[int | None, int | None, str]],
) -> ParsedReference | None:
    if not lines:
        return None
    joined = " ".join(text for _, _, text in lines if text).translate(_LIGATURE_MAP)
    joined = re.sub(r"[\r\n]+", " ", joined)
    # Rejoin wrapped DOIs and URLs BEFORE mid-word hyphen removal so DOI hyphens stay intact.
    joined = _rejoin_wrapped_identifiers(joined)
    joined = _HYPHEN_WRAP_SPACE_RE.sub(r"\1\2", joined)
    joined = re.sub(r"\s+", " ", joined).strip()
    if len(joined) < 8:
        return None

    # Prefer the starting page and line span from that page.
    first_page = next((p for p, _, _ in lines if p is not None), None)
    same_page_lines = [ln for p, ln, _ in lines if p == first_page and ln is not None]
    line_start = min(same_page_lines) if same_page_lines else None
    line_end = max(same_page_lines) if same_page_lines else None

    doi_match = _DOI_RE.search(joined)
    doi = _normalize_doi(doi_match.group(1)) if doi_match else ""

    arxiv_match = _ARXIV_RE.search(joined)
    arxiv_id = arxiv_match.group(1) if arxiv_match else ""

    year_matches = _YEAR_RE.findall(joined)
    year = int(year_matches[0]) if year_matches else None

    title = _extract_title(joined)
    authors = _extract_authors(joined)

    return ParsedReference(
        ref_id=ref_id,
        raw_text=joined,
        page=first_page,
        line_start=line_start,
        line_end=line_end,
        doi=doi,
        arxiv_id=arxiv_id,
        title=title,
        authors=authors,
        year=year,
    )


def _group_reference_lines(
    tagged_lines: list[tuple[int | None, int | None, str]],
) -> list[ParsedReference]:
    """Group tagged (page, line_no, text) tuples inside a References section into entries."""
    entries: list[list[tuple[int | None, int | None, str]]] = []
    current: list[tuple[int | None, int | None, str]] = []
    saw_numbered = any(_NUMBERED_START_RE.match(text) for _, _, text in tagged_lines if text)

    def _flush() -> None:
        nonlocal current
        if current:
            entries.append(current)
            current = []

    for page_no, line_no, raw_line in tagged_lines:
        line = _clean_text(raw_line)
        if not line:
            if not saw_numbered:
                _flush()
            continue

        if _STOP_HEADING_RE.match(line):
            _flush()
            break

        # Skip lone page numbers inside reference sections.
        if line.isdigit() and len(line) <= 4:
            continue

        is_new_entry = False
        if _NUMBERED_START_RE.match(line):
            is_new_entry = True
        elif not saw_numbered and _AUTHOR_YEAR_START_RE.match(line):
            is_new_entry = True
        elif (
            not saw_numbered
            and current
            and _ORG_YEAR_START_RE.match(line)
            and _PREV_ENTRY_END_RE.search(current[-1][2])
        ):
            is_new_entry = True

        if is_new_entry and current:
            _flush()
        current.append((page_no, line_no, line))

    _flush()

    parsed: list[ParsedReference] = []
    for chunk in entries:
        ref = _parse_entry(f"R{len(parsed) + 1}", chunk)
        if ref is not None:
            parsed.append(ref)
    return parsed


def extract_references_from_text(
    text: str,
    page: int | None = None,
    require_heading: bool = False,
) -> list[ParsedReference]:
    """Extract structured references from plain text (preserving 1-based line numbers)."""
    raw_lines = (text or "").splitlines()
    start_idx = 0
    found_heading = False
    for idx, line in enumerate(raw_lines):
        if _REF_HEADING_RE.match(_clean_text(line)):
            start_idx = idx + 1
            found_heading = True
            break

    if require_heading and not found_heading:
        return []

    tagged: list[tuple[int | None, int | None, str]] = [
        (page, line_idx + 1, line)
        for line_idx, line in enumerate(raw_lines[start_idx:], start=start_idx)
    ]
    return _group_reference_lines(tagged)


def _page_lines_column_aware(page_obj: Any, page_no: int) -> list[tuple[int, int, str]]:
    """Read a PyMuPDF page in column-aware order and attach 1-based line numbers."""
    blocks = page_obj.get_text("blocks") or []
    text_blocks = [b for b in blocks if len(b) >= 5 and str(b[4] or "").strip()]
    if not text_blocks:
        return []

    page_width = float(page_obj.rect.width or 612.0)
    mid_x = page_width * 0.5
    left_blocks = [b for b in text_blocks if float(b[2]) <= mid_x + 25.0]
    right_blocks = [b for b in text_blocks if float(b[0]) >= mid_x - 25.0]
    is_two_column = len(left_blocks) >= 2 and len(right_blocks) >= 2

    if is_two_column:
        full_width = [b for b in text_blocks if b not in left_blocks and b not in right_blocks]
        full_width.sort(key=lambda b: (round(float(b[1]), 1), float(b[0])))
        left_blocks.sort(key=lambda b: (round(float(b[1]), 1), float(b[0])))
        right_blocks.sort(key=lambda b: (round(float(b[1]), 1), float(b[0])))
        ordered_blocks = full_width + left_blocks + right_blocks
    else:
        ordered_blocks = sorted(text_blocks, key=lambda b: (round(float(b[1]), 1), float(b[0])))

    tagged: list[tuple[int, int, str]] = []
    line_no = 0
    for block in ordered_blocks:
        for raw_line in str(block[4]).splitlines():
            line_no += 1
            tagged.append((page_no, line_no, raw_line))
    return tagged


def extract_references_from_pdf(
    pdf_path: str | Path,
    use_llm_fallback: bool = False,
    provider: str | None = None,
) -> list[ParsedReference]:
    """Extract references from a PDF file with exact 1-based page and line provenance."""
    path = Path(pdf_path)
    if not path.is_file():
        return []

    all_lines: list[tuple[int, int, str]] = []
    with fitz.open(str(path)) as doc:
        for idx in range(len(doc)):
            all_lines.extend(_page_lines_column_aware(doc[idx], page_no=idx + 1))

    # Locate the last top-level References heading to avoid matching TOC lines.
    ref_start: int | None = None
    for idx, (_, _, raw_line) in enumerate(all_lines):
        if _REF_HEADING_RE.match(_clean_text(raw_line)):
            ref_start = idx + 1

    if ref_start is None:
        return []

    parsed = _group_reference_lines(all_lines[ref_start:])

    if use_llm_fallback and any(not r.title and not r.doi for r in parsed):
        try:
            from pydantic import BaseModel, ConfigDict, Field
            from ..llm_client import invoke_structured

            class _RefFix(BaseModel):
                model_config = ConfigDict(extra="forbid")
                title: str = Field(default="")
                year: int | None = Field(default=None)
                authors: list[str] = Field(default_factory=list)
                doi: str = Field(default="")

            fixed: list[ParsedReference] = []
            for ref in parsed:
                if ref.title or ref.doi:
                    fixed.append(ref)
                    continue
                res = invoke_structured(
                    system_prompt="Extract title, year, authors, and DOI from a single bibliographic reference line.",
                    user_prompt=ref.raw_text,
                    schema=_RefFix,
                    provider=provider,
                )
                fixed.append(
                    ref.model_copy(
                        update={
                            "title": res.title or ref.title,
                            "year": res.year if res.year is not None else ref.year,
                            "authors": res.authors or ref.authors,
                            "doi": _normalize_doi(res.doi) if res.doi else ref.doi,
                        }
                    )
                )
            return fixed
        except Exception:
            return parsed

    return parsed
