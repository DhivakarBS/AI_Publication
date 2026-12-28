"""Deterministic misquotation and quote-distortion detection (Step 4)."""

from __future__ import annotations

from difflib import SequenceMatcher
import re
from typing import Any, Mapping, Sequence

from .schemas import MisquotationFlag, MisquotationFlagType, ReferenceCheckResult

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

_NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)?%?")
_MINOR_PARAPHRASE_THRESHOLD = 0.80
_DISTORTED_THRESHOLD = 0.45


def _normalize_for_compare(text: str) -> str:
    s = str(text or "").translate(_LIGATURE_MAP)
    s = re.sub(r"-\s*\r?\n\s*", "", s)
    s = s.lower()
    # Keep decimal points / percent signs inside numbers while normalizing punctuation to spaces.
    s = re.sub(r"(?<!\d)[^\w\s%]+|[^\w\s%.]+(?!\d)", " ", s)
    s = re.sub(r"\s+", " ", s)
    return s.strip()


def _tokenize_content(norm_text: str) -> list[str]:
    return [tok for tok in norm_text.split() if tok]


def _extract_numbers(text: str) -> set[str]:
    return {m.replace(",", "") for m in _NUMBER_RE.findall(str(text or ""))}


def _best_sliding_window(
    norm_quote: str,
    raw_source: str,
) -> tuple[float, float, str]:
    """Return ``(best_ratio, best_containment, best_raw_snippet)`` against ``raw_source``."""
    raw_words = str(raw_source or "").split()
    quote_tokens = _tokenize_content(norm_quote)
    if not raw_words or not quote_tokens:
        return 0.0, 0.0, ""

    q_len = len(quote_tokens)
    q_set = set(quote_tokens)

    # Check whole source when it is short relative to the quote.
    if len(raw_words) <= q_len + 4:
        norm_full = _normalize_for_compare(raw_source)
        ratio = SequenceMatcher(None, norm_quote, norm_full).ratio()
        src_set = set(_tokenize_content(norm_full))
        containment = len(q_set & src_set) / float(len(q_set))
        return round(ratio, 4), round(containment, 4), " ".join(raw_words).strip()

    best_ratio = 0.0
    best_containment = 0.0
    best_snippet = ""
    # Evaluate windows slightly shorter, equal, and slightly longer than the quote.
    win_sizes = sorted({max(1, q_len - 2), q_len, min(len(raw_words), q_len + 3)})
    for win in win_sizes:
        if win > len(raw_words):
            continue
        for start in range(0, len(raw_words) - win + 1):
            candidate_raw = " ".join(raw_words[start : start + win])
            norm_cand = _normalize_for_compare(candidate_raw)
            if not norm_cand:
                continue
            cand_set = set(_tokenize_content(norm_cand))
            containment = len(q_set & cand_set) / float(len(q_set))
            ratio = SequenceMatcher(None, norm_quote, norm_cand).ratio()
            # Prefer higher SequenceMatcher ratio, breaking ties by token containment.
            if (ratio > best_ratio) or (ratio == best_ratio and containment > best_containment):
                best_ratio = ratio
                best_containment = containment
                best_snippet = candidate_raw.strip()

    return round(best_ratio, 4), round(best_containment, 4), best_snippet


def check_quote_fidelity(
    cited_ref_id: str,
    attributed_quote: str,
    source_text: str | None,
    *,
    page: int | None = None,
    line_start: int | None = None,
    line_end: int | None = None,
) -> MisquotationFlag:
    """Deterministically compare one attributed manuscript quote against source text."""
    cleaned_quote = " ".join(str(attributed_quote or "").split()).strip()
    cleaned_ref = str(cited_ref_id or "").strip() or "unknown"
    raw_source = str(source_text or "").strip()

    if not raw_source:
        return MisquotationFlag(
            cited_ref_id=cleaned_ref,
            attributed_quote=cleaned_quote or "(empty quote)",
            best_source_snippet="",
            similarity_score=None,
            token_containment=None,
            flag_type="source_text_unavailable",
            page=page,
            line_start=line_start,
            line_end=line_end,
            note="No source abstract or text available to verify quote fidelity.",
        )

    norm_quote = _normalize_for_compare(cleaned_quote)
    norm_source = _normalize_for_compare(raw_source)
    if not norm_quote:
        return MisquotationFlag(
            cited_ref_id=cleaned_ref,
            attributed_quote=cleaned_quote or "(empty quote)",
            best_source_snippet="",
            similarity_score=0.0,
            token_containment=0.0,
            flag_type="unmatched",
            page=page,
            line_start=line_start,
            line_end=line_end,
            note="Attributed quote is empty after normalization.",
        )

    # 1. Exact normalized substring check.
    if norm_quote in norm_source:
        return MisquotationFlag(
            cited_ref_id=cleaned_ref,
            attributed_quote=cleaned_quote,
            best_source_snippet=cleaned_quote,
            similarity_score=1.0,
            token_containment=1.0,
            flag_type="exact",
            page=page,
            line_start=line_start,
            line_end=line_end,
            note="Exact normalized substring match found in source text.",
        )

    # 2. Sliding-window fuzzy ratio + token containment.
    ratio, containment, best_snippet = _best_sliding_window(norm_quote, raw_source)
    quote_nums = _extract_numbers(cleaned_quote)
    source_nums = _extract_numbers(best_snippet or raw_source)
    missing_nums = sorted(quote_nums - source_nums)

    flag_type: MisquotationFlagType
    note = ""
    if missing_nums and ratio >= _DISTORTED_THRESHOLD:
        flag_type = "distorted"
        note = f"Numeric value(s) absent from matched source snippet: {', '.join(missing_nums)}."
    elif ratio >= _MINOR_PARAPHRASE_THRESHOLD:
        flag_type = "minor_paraphrase"
        note = f"High lexical similarity ({ratio:.2f}) with minor wording variation."
    elif ratio >= _DISTORTED_THRESHOLD:
        flag_type = "distorted"
        note = f"Partial similarity ({ratio:.2f}); wording or meaning appears altered."
    else:
        flag_type = "unmatched"
        note = f"Low similarity ({ratio:.2f}); quote does not match the cited source text."

    return MisquotationFlag(
        cited_ref_id=cleaned_ref,
        attributed_quote=cleaned_quote,
        best_source_snippet=best_snippet,
        similarity_score=ratio,
        token_containment=containment,
        flag_type=flag_type,
        page=page,
        line_start=line_start,
        line_end=line_end,
        note=note,
    )


def detect_misquotations(
    attributed_quotes: Sequence[Mapping[str, Any]],
    ref_results: Sequence[ReferenceCheckResult] | None = None,
    *,
    source_texts_by_ref: Mapping[str, str] | None = None,
) -> list[MisquotationFlag]:
    """Check a batch of attributed quotes against verified abstracts or supplied source texts.

    Each item in ``attributed_quotes`` may supply ``cited_ref_id`` (or ``ref_id``),
    ``quote`` (or ``attributed_quote``), and optional ``page``, ``line_start``, ``line_end``.
    """
    texts: dict[str, str] = {}
    for res in ref_results or []:
        rid = str(res.ref_id).strip()
        if rid and (res.abstract or "").strip():
            texts[rid] = res.abstract.strip()
    for key, val in (source_texts_by_ref or {}).items():
        cleaned_key = str(key or "").strip()
        cleaned_val = str(val or "").strip()
        if cleaned_key and cleaned_val:
            texts[cleaned_key] = cleaned_val

    flags: list[MisquotationFlag] = []
    for entry in attributed_quotes or []:
        if not isinstance(entry, Mapping):
            continue
        cited_id = str(entry.get("cited_ref_id") or entry.get("ref_id") or "").strip()
        quote_text = str(entry.get("attributed_quote") or entry.get("quote") or "").strip()
        if not cited_id or not quote_text:
            continue
        flags.append(
            check_quote_fidelity(
                cited_ref_id=cited_id,
                attributed_quote=quote_text,
                source_text=texts.get(cited_id),
                page=entry.get("page"),
                line_start=entry.get("line_start"),
                line_end=entry.get("line_end"),
            )
        )
    return flags


def summarize_misquotations(flags: Sequence[MisquotationFlag]) -> dict[str, int]:
    """Return aggregate counts per misquotation flag type."""
    counts = {
        "total": len(flags),
        "exact": 0,
        "minor_paraphrase": 0,
        "distorted": 0,
        "unmatched": 0,
        "source_text_unavailable": 0,
    }
    for f in flags:
        counts[f.flag_type] = counts.get(f.flag_type, 0) + 1
    return counts
