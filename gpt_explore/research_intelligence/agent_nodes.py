"""LLM-backed novelty and feasibility assessment nodes with citation verification."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import os
import re
import time
from typing import Any

from .llm_client import invoke_structured
from .schemas import (
    ClaimEvidenceLink,
    ClaimTraceabilityAssessment,
    CombinedResearchAssessment,
    FeasibilityAssessment,
    GapAssessment,
    GroundedCitation,
    NoveltyAssessment,
    VerbatimSpan,
)

NOVELTY_SYSTEM_PROMPT = """\
You are a strict, constructive NeurIPS/ICML Area Chair assessing the novelty of a PROPOSED_IDEA against RETRIEVED_EVIDENCE.

Rules you MUST follow:
1. Evaluate overlap separately across all four dimensions: "problem", "method", "dataset", and "evaluation".
2. NEVER conflate distinct short technical terms (for example, "Q-learning" vs generic "machine learning", or "BERT" vs "GPT"). Treat exact technical mechanisms precisely.
3. Cite ONLY exact `paper_id` values present in RETRIEVED_EVIDENCE. Never invent, abbreviate, or modify any `paper_id`.
4. Use `page: null` when a retrieved evidence item does not specify a page number.
5. Place any claims from PROPOSED_IDEA that cannot be verified from RETRIEVED_EVIDENCE into `unverified_claims`.
6. Provide concrete `differentiators` and actionable `positioning_suggestions` so the author can sharpen their contribution.
7. When UPLOADED_PAPER_FACTS is provided, compare the uploaded paper's stated `contributions` and `proposed` models/methods directly against RETRIEVED_EVIDENCE to identify overlaps, collisions, and genuine differentiation. Weigh UPLOADED_PAPER_FACTS strictly for what the *uploaded paper* claims vs. what is already present in RETRIEVED_EVIDENCE — NEVER assume that absence of the original proposal paper in the retrieved chunk list means the method is brand new.
8. Strict prior-art calibration rule: If ANY retrieved evidence item already names, cites, or applies the proposed core method as an established technique (even as a downstream tool rather than the original proposal), the core method is NOT novel. Classify that method overlap as `direct_collision` (explaining it as established prior-art usage — NOT `novel_adaptation`), and cap `novelty_tier` at "low" or "moderate" (`novelty_score` <= 6, never 9-10/10) unless the idea introduces a genuinely distinct architectural modification beyond the cited method.
"""

FEASIBILITY_SYSTEM_PROMPT = """\
You are an objective, domain-agnostic technical peer reviewer and systems feasibility auditor evaluating the execution feasibility of a PROPOSED_IDEA using UPLOADED_PAPER_FACTS (when provided) and RETRIEVED_EVIDENCE for prior-work context.

Rules you MUST follow:
1. Judge the feasibility of the PROPOSED_IDEA itself — NOT merely the feasibility of the reference papers in RETRIEVED_EVIDENCE.
2. Evaluate strictly within the domain of the paper or idea. Adapt resource, data, hardware, and validation mitigations to that domain (do NOT default to unrelated domain-specific techniques).
3. Evaluate all five required factors exactly once:
   - "methodological_viability": whether the chosen methodology, experimental design, or analytical framework is sound, coherent, and appropriate for the stated problem (`high` = well-suited, coherent, and grounded in prior work or solid assumptions / favorable; `low` = unsound, mismatched, or fragile methodology / unfavorable).
   - "data_availability": availability, accessibility, and quality of required data, samples, materials, or inputs (`high` = readily available / favorable, `low` = scarce or unavailable / unfavorable).
   - "compute_realism": realism of compute, equipment, lab, runtime, or operational resource demands (`high` = realistic / favorable, `low` = prohibitive / unfavorable).
   - "technical_risk": **INVERTED POLARITY** — `low` = manageable risk / favorable; `medium` = moderate risk needing mitigation; `high` = severe, unmitigated risk / unfavorable.
   - "evaluation_clarity": clarity and rigor of validation methodology, baselines, controls, or evaluation metrics (`high` = clear & rigorous / favorable, `low` = vague or missing / unfavorable).
4. Score anchors for `feasibility_score` (1–10) and `overall_feasibility`:
   - `8–10` (`high`): Core method, data/resources, compute/execution, and evaluation are all realistic and clearly grounded in UPLOADED_PAPER_FACTS or RETRIEVED_EVIDENCE.
   - `5–7` (`medium`): Achievable with moderate engineering, resource, or validation adjustments; at least one factor needs mitigation.
   - `1–4` (`low`): Major blockers (unavailable data/materials, prohibitive cost/hardware, severe unmitigated technical risk, or missing evaluation plan).
   - `insufficient_detail`: Use ONLY when *both* PROPOSED_IDEA **and** UPLOADED_PAPER_FACTS lack concrete method, data, or evaluation specifications. NEVER trigger `insufficient_detail` solely because PROPOSED_IDEA says `"Assess uploaded paper: <filename>"` when UPLOADED_PAPER_FACTS is present.
5. When UPLOADED_PAPER_FACTS is provided, evaluate realism and evaluation clarity using the paper's actual `datasets`, `metrics`, `models_methods`, and `baselines` — do NOT flag them as `missing_specifications` if they are already present in UPLOADED_PAPER_FACTS.
6. Penalize unrealistic resource or private-data demands and provide concrete, domain-appropriate mitigations for every factor.
7. Ground `corpus_alignment_notes` strictly in exact `paper_id` values present in VALID_PAPER_IDS. Never invent, abbreviate, or modify any `paper_id`.
8. For each factor's `supporting_spans`, copy 1–2 short **exact verbatim substrings** (never paraphrased) directly from UPLOADED_PAPER_FACTS (`source: "uploaded_pdf"`, `ref_id: "uploaded_pdf"`) or RETRIEVED_EVIDENCE (`source: "evidence_paper"`, `ref_id: "<exact paper_id>"`), with accurate `page` (or `null`) and `section`. Unverified or paraphrased quotes will be stripped automatically.
9. Provide a realistic `estimated_compute` summary (or domain-appropriate resource estimate) and a step-by-step `mvp_roadmap`.
"""

GAPS_SYSTEM_PROMPT = """\
You are a senior AI/ML research scientist identifying evidence-grounded research gaps from RETRIEVED_EVIDENCE relevant to a PROPOSED_IDEA.

Rules you MUST follow:
1. Identify concrete gaps strictly from RETRIEVED_EVIDENCE using these exact `gap_type` values:
   "recurring_limitation", "missing_evaluation", "unexplored_combination", "compute_or_data_gap", "open_future_work".
2. NEVER claim a confirmed field-wide research gap when the retrieved evidence simply lacks coverage. Put uncovered areas in `corpus_blind_spots` instead.
3. Cite ONLY exact `paper_id` values present in RETRIEVED_EVIDENCE. Never invent, abbreviate, or modify any `paper_id`.
4. Use `page: null` when a retrieved evidence item does not specify a page number.
5. Set `gap_confidence` honestly ("low" when evidence is sparse or thin, "medium" when partial, "high" only when multiple retrieved papers corroborate the gaps).
6. For each gap, provide a realistic `suggested_direction` that connects cleanly to the PROPOSED_IDEA.
7. When UPLOADED_PAPER_FACTS is provided, combine limitations from RETRIEVED_EVIDENCE with the uploaded paper's own author-stated `limitations` (referencing their page number and section).
"""

COMBINED_SYSTEM_PROMPT = """You are an objective, domain-agnostic academic peer reviewer and novelty/feasibility auditor.
Your task is to evaluate an input research document or idea against a set of retrieved prior-work evidence facts, producing a fully traceable, auditable comparison matrix.

### 1. Input Format You Will Receive
- **Input Claims (`U#`)**: A numbered list of extracted claims, methods, assumptions, or contributions from the user's paper or idea (e.g., U1, U2, U3).
- **Retrieved Evidence Facts (`P#`)**: A numbered list of structured facts extracted from prior literature (e.g., P1, P2, P3), each tied to a source paper.

### 2. Strict Generalizability Rules
- Evaluate the input strictly on its own terms and domain. Do NOT assume specific fields, datasets, benchmarks, architectures, or evaluation metrics unless they explicitly appear in `U#` or `P#`.
- Judge **novelty** by whether the core mechanism, framing, or combination of ideas in `U#` already exists in `P#`.
- Judge **feasibility** by whether the approach in `U#` is internally coherent, technically/methodologically sound, and supported or challenged by evidence in `P#`.

### 3. Strict Traceability Rules (No Hallucinations)
- For **every single `U#` claim** provided in the input, emit **exactly one** entry in `claim_evidence_links`. Do not skip, merge, or invent `U#` IDs.
- In `evidence_ids`, reference **only** `P#` IDs that are explicitly present in the provided Retrieved Evidence Facts. Never invent, extrapolate, or cite outside papers by memory as a `P#` ID.
- If no retrieved `P#` fact is relevant to a claim `U#`, set `evidence_ids: []` and classify `relation` as `"novel"` (if it represents a clear gap with no prior match) or `"unverified"` (if the retrieved context is simply insufficient to judge).

### 4. Relation Definitions
Assign exactly one `relation` per `U#` claim—apply the sharpest accurate label and do NOT force artificial diversity across claims (e.g., if an uploaded paper matches a `P#` paper identically, label every duplicated claim `"overlaps"`):
- `"novel"`: No matching method, dataset, or result appears in the retrieved `P#` evidence.
- `"overlaps"`: Substantially the **same** method, benchmark, or empirical result is already reported in a `P#` paper (e.g., running an already-published paper against itself, or duplicating the same core contribution).
- `"incremental"`: Builds on, extends, or adapts a `P#` method or tool to a new domain, dataset, or problem.
- `"supported"`: A `P#` paper backs the feasibility, baseline, or premise of `U#` without duplicating the exact contribution.
- `"contradicts"`: A `P#` paper reports conflicting evidence, findings, or limitations that directly challenge or invalidate `U#`.
- `"unverified"`: Available `P#` facts are insufficient to confirm or refute `U#`.

### 5. Score Impact Definitions
- `"positive"`: Strengthens the overall novelty or feasibility of the paper/idea.
- `"neutral"`: Neither helps nor hurts (e.g., standard background or unverified context).
- `"negative"`: Weakens novelty (due to overlap) or feasibility (due to contradiction/known bottleneck).

### 6. Rationale & Verbatim Span Requirement
- Keep `rationale` concise (1–3 sentences), objective, and directly grounded in *how* the cited `P#` fact(s) compare to the `U#` claim. If `evidence_ids` is empty, briefly state what type of prior evidence was searched for or why the claim remains open.
- For EVERY `ClaimEvidenceLink`, include inside `supporting_spans`:
  1. **At least 1 exact verbatim `supporting_span`** from the input claim `U#` (`source: "uploaded_pdf"`, `ref_id: "U#"`).
  2. **At least 1 exact verbatim `supporting_span` for EVERY `P#` listed in `evidence_ids`** (`source: "evidence_paper"`, `ref_id: "P#"`). For example, if `evidence_ids` is `["P1", "P2", "P3"]`, emit quotes for `P1`, `P2`, AND `P3` — never just one of them.
- If a retrieved `P#` has no relevant verbatim quote supporting or contrasting the claim, **do NOT include that `P#` in `evidence_ids`**.
- Never output `"Null"` for `section` — use `"abstract"` for abstract-only items or `""` when unknown. Do NOT fabricate or paraphrase quotes; Python deterministically verifies every span against the source text.

### 7. Output Format
Return **only** valid JSON matching the required schema:
{
  "overall_novelty_score": <float 0.0 to 10.0>,
  "overall_feasibility_score": <float 0.0 to 10.0>,
  "executive_summary": "<concise 2-4 sentence synthesis grounded in the U# and P# evidence>",
  "claim_evidence_links": [
    {
      "claim_id": "U1",
      "evidence_ids": ["P1", "P4"],
      "relation": "incremental",
      "score_impact": "positive",
      "rationale": "<concise comparison referencing U1 and the cited P# facts>",
      "supporting_spans": [
        {
          "source": "uploaded_pdf",
          "ref_id": "U1",
          "page": 1,
          "section": "abstract",
          "quote": "<exact verbatim substring copied from U1>"
        },
        {
          "source": "evidence_paper",
          "ref_id": "P1",
          "page": 3,
          "section": "methodology",
          "quote": "<exact verbatim substring copied from P1>"
        },
        {
          "source": "evidence_paper",
          "ref_id": "P4",
          "page": null,
          "section": "abstract",
          "quote": "<exact verbatim substring copied from P4>"
        }
      ]
    }
  ]
}
"""


def _compact_evidence(
    retrieved_evidence: list[dict[str, Any]],
    max_chars_per_item: int = 900,
) -> list[dict[str, Any]]:
    """Keep only essential citation/text fields and trim each evidence snippet cleanly."""
    compacted: list[dict[str, Any]] = []
    for item in retrieved_evidence:
        raw_text = item.get("evidence")
        if raw_text is None:
            raw_text = item.get("text") or ""
        text_str = str(raw_text).strip()
        if max_chars_per_item > 0 and len(text_str) > max_chars_per_item:
            text_str = text_str[:max_chars_per_item].rstrip()

        compacted.append(
            {
                "paper_id": item.get("paper_id"),
                "page": item.get("page"),
                "section": item.get("section"),
                "evidence": text_str,
            }
        )
    return compacted


def _extract_valid_paper_ids(retrieved_evidence: list[dict[str, Any]]) -> set[str]:
    """Collect the exact set of valid paper_id strings from retrieved evidence."""
    valid_ids: set[str] = set()
    for item in retrieved_evidence:
        paper_id = item.get("paper_id")
        if isinstance(paper_id, str) and paper_id.strip():
            valid_ids.add(paper_id.strip())
    return valid_ids


def _format_evidence_block(retrieved_evidence: list[dict[str, Any]]) -> str:
    """Serialize retrieved evidence items into a clean JSON block for prompting."""
    if not retrieved_evidence:
        return "[]"
    return json.dumps(retrieved_evidence, indent=2, ensure_ascii=False)


def _filter_citations(
    citations: list[GroundedCitation],
    valid_paper_ids: set[str],
) -> list[GroundedCitation]:
    """Deterministically drop any citation whose paper_id is not in valid_paper_ids."""
    return [c for c in citations if c.paper_id.strip() in valid_paper_ids]


def _filter_novelty_citations(
    assessment: NoveltyAssessment,
    valid_paper_ids: set[str],
) -> NoveltyAssessment:
    filtered_overlaps = [
        item.model_copy(update={"citations": _filter_citations(item.citations, valid_paper_ids)})
        for item in assessment.overlaps
    ]
    return assessment.model_copy(update={"overlaps": filtered_overlaps})


_SNIPPET_STOPWORDS = frozenset(
    {
        "a", "an", "the", "and", "or", "but", "of", "in", "on", "at", "to",
        "for", "with", "by", "from", "as", "into", "is", "are", "was", "were",
        "be", "been", "this", "that", "these", "those", "it", "its", "we", "our",
        "can", "may", "will", "using", "used", "use", "via", "based", "such",
    }
)


def _clean_section_label(raw_section: Any, source: str = "") -> str:
    """Normalize missing/'Null' section labels cleanly (defaulting OpenAlex to 'abstract')."""
    text = str(raw_section if raw_section is not None else "").strip()
    if not text or text.lower() in {"null", "none", "n/a", "unknown"}:
        return "abstract" if str(source or "").strip().lower() == "openalex" else ""
    return text


def _extract_best_matching_snippet(
    source_text: str,
    claim_text: str,
    max_chars: int = 240,
) -> str:
    """Extract a real verbatim 1-2 sentence snippet from ``source_text`` matching ``claim_text``."""
    raw = " ".join(str(source_text or "").split()).strip()
    if not raw:
        return ""

    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", raw) if s.strip()]
    if not sentences:
        return raw[:max_chars].rstrip()

    claim_tokens = {
        tok
        for tok in re.findall(r"[a-z0-9]+", str(claim_text or "").lower())
        if len(tok) >= 3 and tok not in _SNIPPET_STOPWORDS
    }

    best_idx = 0
    best_score = -1
    for idx, sent in enumerate(sentences):
        sent_tokens = {
            tok
            for tok in re.findall(r"[a-z0-9]+", sent.lower())
            if len(tok) >= 3 and tok not in _SNIPPET_STOPWORDS
        }
        overlap = len(claim_tokens & sent_tokens) if claim_tokens else 0
        if overlap > best_score:
            best_score = overlap
            best_idx = idx

    picked = sentences[best_idx]
    if len(picked) < 90 and best_idx + 1 < len(sentences):
        combined = f"{picked} {sentences[best_idx + 1]}"
        if len(combined) <= max_chars:
            picked = combined

    if len(picked) > max_chars:
        cut = picked[:max_chars].rstrip()
        if " " in cut:
            cut = cut.rsplit(" ", 1)[0]
        picked = cut.strip() or picked[:max_chars].strip()
    return picked


def _normalize_for_match(text: str) -> str:
    """Normalize text for deterministic verbatim substring verification across PDF line breaks."""
    s = str(text or "")
    s = s.replace("\u00ad", "")
    s = s.replace("\u2018", "'").replace("\u2019", "'")
    s = s.replace("\u201c", '"').replace("\u201d", '"')
    s = s.replace("\u2013", "-").replace("\u2014", "-")
    # Rejoin hyphenated line breaks produced by PDF wrapping.
    s = re.sub(r"-\r?\n\s*", "", s)
    s = re.sub(r"\s+", " ", s)
    return s.strip().lower()


def _normalize_with_offsets(text: str) -> tuple[str, list[int]]:
    """Normalize text like ``_normalize_for_match`` while mapping each char back to its raw offset."""
    s = str(text or "")
    n = len(s)
    out_chars: list[str] = []
    offsets: list[int] = []
    prev_space = True
    i = 0
    while i < n:
        ch = s[i]
        # Skip soft hyphens.
        if ch == "\u00ad":
            i += 1
            continue
        # Rejoin hyphenated line breaks produced by PDF wrapping: "-\r?\n\s*".
        if ch == "-" and i + 1 < n and s[i + 1] in ("\r", "\n"):
            j = i + 1
            if s[j] == "\r" and j + 1 < n and s[j + 1] == "\n":
                j += 2
            else:
                j += 1
            while j < n and s[j].isspace():
                j += 1
            i = j
            continue
        # Smart quotes & dashes -> ASCII equivalents.
        if ch in ("\u2018", "\u2019"):
            ch = "'"
        elif ch in ("\u201c", "\u201d"):
            ch = '"'
        elif ch in ("\u2013", "\u2014"):
            ch = "-"
        # Collapse whitespace runs to a single space.
        if ch.isspace():
            if not prev_space:
                out_chars.append(" ")
                offsets.append(i)
                prev_space = True
            i += 1
            continue
        out_chars.append(ch.lower())
        offsets.append(i)
        prev_space = False
        i += 1
    if out_chars and out_chars[-1] == " ":
        out_chars.pop()
        offsets.pop()
    return "".join(out_chars), offsets


def _compute_span_location(
    raw_source: str,
    quote: str,
    page: int | None = None,
    is_abstract_only: bool = False,
) -> tuple[int | None, int | None, int | None]:
    """Deterministically compute (line_start, line_end, sentence_index) for a matched quote."""
    if not raw_source or not quote:
        return None, None, None
    norm_quote = _normalize_for_match(quote)
    if not norm_quote:
        return None, None, None

    norm_src, offsets = _normalize_with_offsets(raw_source)
    match_idx = norm_src.find(norm_quote)
    if match_idx < 0 or match_idx >= len(offsets):
        return None, None, None

    end_norm_idx = min(len(offsets) - 1, match_idx + len(norm_quote) - 1)
    raw_start = offsets[match_idx]
    raw_end = offsets[end_norm_idx]

    if is_abstract_only or (page is None and "\n" not in raw_source):
        # Count 1-based sentence index within the abstract/single-line chunk.
        prefix = raw_source[:raw_start]
        sentence_idx = len(re.findall(r"(?<=[.!?])\s+", prefix)) + 1
        return None, None, sentence_idx

    if "\n" in raw_source:
        line_start = raw_source.count("\n", 0, raw_start) + 1
        line_end = raw_source.count("\n", 0, raw_end) + 1
        return line_start, line_end, None

    # Page exists on a single-line chunk (no line breaks): keep page intact without inventing Line 1.
    return None, None, None


def _verify_supporting_spans(
    spans: list[VerbatimSpan],
    uploaded_source_texts: dict[str, str] | None = None,
    evidence_source_texts: dict[str, str] | None = None,
    drop_unverified: bool = True,
    evidence_meta_map: dict[str, dict[str, Any]] | None = None,
) -> list[VerbatimSpan]:
    """Deterministically verify each quote span is a real normalized substring of its source.

    Never trusts ``span.verified`` or location indices from the LLM. Paraphrased or
    hallucinated quotes are marked ``verified=False`` and dropped by default.
    """
    if not spans:
        return []

    raw_uploaded = {
        str(k).strip(): str(v)
        for k, v in (uploaded_source_texts or {}).items()
        if str(k).strip() and v
    }
    norm_uploaded = {k: _normalize_for_match(v) for k, v in raw_uploaded.items()}
    raw_uploaded_all = "\n".join(v for v in raw_uploaded.values() if v)
    norm_uploaded_all = _normalize_for_match(raw_uploaded_all)

    raw_evidence = {
        str(k).strip(): str(v)
        for k, v in (evidence_source_texts or {}).items()
        if str(k).strip() and v
    }
    norm_evidence = {k: _normalize_for_match(v) for k, v in raw_evidence.items()}
    meta_map = evidence_meta_map or {}

    verified_spans: list[VerbatimSpan] = []
    seen: set[tuple[str, str, str]] = set()
    for span in spans:
        norm_quote = _normalize_for_match(span.quote)
        if not norm_quote:
            continue

        ref_id = span.ref_id.strip()
        is_verified = False
        matched_raw = ""
        resolved_page = _clean_page_number(span.page)
        resolved_source_name = ""
        if span.source == "uploaded_pdf":
            target = norm_uploaded.get(ref_id)
            if target is not None:
                is_verified = norm_quote in target
                if is_verified:
                    matched_raw = raw_uploaded[ref_id]
            elif norm_uploaded_all:
                is_verified = norm_quote in norm_uploaded_all
                if is_verified:
                    matched_raw = raw_uploaded_all
        else:
            target = norm_evidence.get(ref_id)
            if target is not None:
                is_verified = norm_quote in target
                if is_verified:
                    matched_raw = raw_evidence[ref_id]
            ev_meta = meta_map.get(ref_id)
            if isinstance(ev_meta, dict):
                resolved_source_name = str(ev_meta.get("source") or "").strip().lower()
                if resolved_page is None:
                    resolved_page = _clean_page_number(
                        ev_meta.get("page") if ev_meta.get("page") is not None else ev_meta.get("page_number")
                    )

        if not is_verified and drop_unverified:
            continue

        dedup_key = (span.source, ref_id, norm_quote)
        if dedup_key in seen:
            continue
        seen.add(dedup_key)

        line_start: int | None = None
        line_end: int | None = None
        sentence_index: int | None = None
        if is_verified and matched_raw:
            is_abstract_only = (
                span.source == "evidence_paper"
                and resolved_source_name == "openalex"
                and resolved_page is None
            )
            line_start, line_end, sentence_index = _compute_span_location(
                raw_source=matched_raw,
                quote=span.quote,
                page=resolved_page,
                is_abstract_only=is_abstract_only,
            )

        verified_spans.append(
            span.model_copy(
                update={
                    "ref_id": ref_id,
                    "page": resolved_page,
                    "line_start": line_start,
                    "line_end": line_end,
                    "sentence_index": sentence_index,
                    "section": _clean_section_label(span.section, source=resolved_source_name),
                    "verified": is_verified,
                }
            )
        )
    return verified_spans


def _build_evidence_source_map(retrieved_evidence: list[dict[str, Any]]) -> dict[str, str]:
    """Map exact paper_id values to concatenated raw retrieved text for substring matching."""
    chunks: dict[str, list[str]] = {}
    for item in retrieved_evidence or []:
        if not isinstance(item, dict):
            continue
        paper_id = str(item.get("paper_id") or "").strip()
        if not paper_id:
            continue
        raw = item.get("evidence")
        if raw is None:
            raw = item.get("text") or ""
        text = str(raw).strip()
        if text:
            chunks.setdefault(paper_id, []).append(text)
    return {pid: "\n".join(parts) for pid, parts in chunks.items()}


def _filter_feasibility_citations(
    assessment: FeasibilityAssessment,
    valid_paper_ids: set[str],
) -> FeasibilityAssessment:
    filtered_notes = _filter_citations(assessment.corpus_alignment_notes, valid_paper_ids)
    return assessment.model_copy(update={"corpus_alignment_notes": filtered_notes})


_FEASIBILITY_REQUIRED_FACTORS = frozenset(
    {
        "methodological_viability",
        "data_availability",
        "compute_realism",
        "technical_risk",
        "evaluation_clarity",
    }
)
_FEASIBILITY_STANDARD_SCORES = {"low": 3, "medium": 6, "high": 9}
_FEASIBILITY_RISK_SCORES = {"low": 9, "medium": 6, "high": 3}


def _reconcile_feasibility_score(assessment: FeasibilityAssessment) -> FeasibilityAssessment:
    """Deterministically reconcile ``feasibility_score`` and ``overall_feasibility`` from 5 factors.

    Handles inverted polarity for ``technical_risk`` (``low`` = 9, ``high`` = 3).
    Preserves ``insufficient_detail`` when ``missing_specifications`` is non-empty.
    """
    if assessment.overall_feasibility == "insufficient_detail" and assessment.missing_specifications:
        return assessment

    factor_scores: dict[str, int] = {}
    for item in assessment.factors:
        score_map = (
            _FEASIBILITY_RISK_SCORES
            if item.factor == "technical_risk"
            else _FEASIBILITY_STANDARD_SCORES
        )
        factor_scores[item.factor] = score_map[item.rating]

    if set(factor_scores.keys()) != _FEASIBILITY_REQUIRED_FACTORS:
        return assessment

    avg = sum(factor_scores[f] for f in _FEASIBILITY_REQUIRED_FACTORS) / float(
        len(_FEASIBILITY_REQUIRED_FACTORS)
    )
    reconciled_score = max(1, min(10, int(round(avg))))
    if reconciled_score >= 8:
        reconciled_overall = "high"
    elif reconciled_score >= 5:
        reconciled_overall = "medium"
    else:
        reconciled_overall = "low"

    return assessment.model_copy(
        update={
            "feasibility_score": reconciled_score,
            "overall_feasibility": reconciled_overall,
        }
    )


def _filter_gaps_citations(
    assessment: GapAssessment,
    valid_paper_ids: set[str],
) -> GapAssessment:
    filtered_gaps = [
        item.model_copy(update={"citations": _filter_citations(item.citations, valid_paper_ids)})
        for item in assessment.gaps
    ]
    return assessment.model_copy(update={"gaps": filtered_gaps})


def _build_user_prompt(
    proposed_idea: str,
    valid_paper_ids: set[str],
    compacted_evidence: list[dict[str, Any]],
    paper_facts_context: str = "",
) -> str:
    cleaned_idea = proposed_idea.strip()
    facts_block = (paper_facts_context or "").strip()
    idea_block = f"PROPOSED_IDEA:\n{cleaned_idea}"
    if facts_block and cleaned_idea.lower().startswith("assess uploaded paper:"):
        idea_block += (
            "\n(Note: This is a placeholder label for an uploaded PDF; the full technical "
            "specification lives in UPLOADED_PAPER_FACTS below. Do not mark insufficient_detail "
            "solely because of this placeholder label.)"
        )
    parts = [idea_block]
    if facts_block:
        parts.append(f"UPLOADED_PAPER_FACTS:\n{facts_block}")
    parts.append(f"VALID_PAPER_IDS: {sorted(valid_paper_ids)}")
    parts.append(f"RETRIEVED_EVIDENCE:\n{_format_evidence_block(compacted_evidence)}")
    return "\n\n".join(parts)


def assess_novelty_llm(
    proposed_idea: str,
    retrieved_evidence: list[dict[str, Any]],
    provider: str | None = None,
    paper_facts_context: str = "",
) -> NoveltyAssessment:
    """Assess novelty of ``proposed_idea`` against ``retrieved_evidence`` with strict citation filtering."""
    valid_paper_ids = _extract_valid_paper_ids(retrieved_evidence)
    user_prompt = _build_user_prompt(
        proposed_idea=proposed_idea,
        valid_paper_ids=valid_paper_ids,
        compacted_evidence=_compact_evidence(retrieved_evidence),
        paper_facts_context=paper_facts_context,
    )

    assessment = invoke_structured(
        system_prompt=NOVELTY_SYSTEM_PROMPT,
        user_prompt=user_prompt,
        schema=NoveltyAssessment,
        provider=provider,
    )
    return _filter_novelty_citations(assessment, valid_paper_ids)


def _parse_fact_bullet_line(line: str) -> tuple[str, str, int | None]:
    """Extract (quote_or_text, section, page) from a format_facts_for_prompt bullet line."""
    raw = line.strip()
    if raw.startswith("- "):
        raw = raw[2:].strip()

    section = ""
    page: int | None = None
    loc_match = re.search(r"\(([^,()]+)(?:,\s*p\.?\s*(\d+))?\)", raw)
    if loc_match:
        section = _clean_section_label(loc_match.group(1))
        if loc_match.group(2):
            page = _clean_page_number(loc_match.group(2))

    quote_match = re.search(r'\|\s*quote:\s*"([^"]+)"', raw)
    if quote_match:
        return quote_match.group(1).strip(), section, page

    cleaned = re.sub(r"\s*\([^()]*\)\s*$", "", raw).strip()
    return (cleaned or raw), section, page


def _token_overlap_score(query_text: str, candidate_text: str) -> int:
    q_tokens = {
        tok
        for tok in re.findall(r"[a-z0-9]+", str(query_text or "").lower())
        if len(tok) >= 3 and tok not in _SNIPPET_STOPWORDS
    }
    if not q_tokens:
        return 0
    c_tokens = {
        tok
        for tok in re.findall(r"[a-z0-9]+", str(candidate_text or "").lower())
        if len(tok) >= 3 and tok not in _SNIPPET_STOPWORDS
    }
    return len(q_tokens & c_tokens)


def _fallback_span_for_factor(
    factor: FeasibilityFactor,
    uploaded_source_texts: dict[str, str],
    evidence_source_texts: dict[str, str],
    retrieved_evidence: list[dict[str, Any]],
) -> list[VerbatimSpan]:
    """Deterministically attach 1 verified verbatim span when a factor has none."""
    query = f"{factor.factor.replace('_', ' ')} {factor.reasoning}".strip()

    uploaded_pdf = str(uploaded_source_texts.get("uploaded_pdf") or "").strip()
    if uploaded_pdf:
        bullet_lines = [
            ln.strip()
            for ln in uploaded_pdf.splitlines()
            if ln.strip().startswith("- ")
        ]
        if bullet_lines:
            best_line = max(
                bullet_lines,
                key=lambda ln: _token_overlap_score(query, ln),
            )
            quote_text, section, page = _parse_fact_bullet_line(best_line)
            if quote_text:
                candidate = VerbatimSpan(
                    source="uploaded_pdf",
                    ref_id="uploaded_pdf",
                    page=page,
                    section=section,
                    quote=quote_text,
                )
                checked = _verify_supporting_spans(
                    [candidate],
                    uploaded_source_texts=uploaded_source_texts,
                    evidence_source_texts=evidence_source_texts,
                )
                if checked:
                    return checked

        snippet = _extract_best_matching_snippet(uploaded_pdf, query, max_chars=240)
        if snippet:
            checked = _verify_supporting_spans(
                [
                    VerbatimSpan(
                        source="uploaded_pdf",
                        ref_id="uploaded_pdf",
                        page=None,
                        section="",
                        quote=snippet,
                    )
                ],
                uploaded_source_texts=uploaded_source_texts,
                evidence_source_texts=evidence_source_texts,
            )
            if checked:
                return checked

    # Fallback to highest token-overlap retrieved evidence item.
    best_item: dict[str, Any] | None = None
    best_score = -1
    for item in retrieved_evidence or []:
        if not isinstance(item, dict):
            continue
        paper_id = str(item.get("paper_id") or "").strip()
        text = str(item.get("evidence") if item.get("evidence") is not None else item.get("text") or "").strip()
        if not paper_id or not text:
            continue
        score = _token_overlap_score(query, text)
        if score > best_score:
            best_score = score
            best_item = item

    if best_item is not None:
        paper_id = str(best_item.get("paper_id") or "").strip()
        text = str(best_item.get("evidence") if best_item.get("evidence") is not None else best_item.get("text") or "").strip()
        snippet = _extract_best_matching_snippet(text, query, max_chars=240)
        if snippet:
            raw_page = best_item.get("page") if best_item.get("page") is not None else best_item.get("page_number")
            ev_section = _clean_section_label(
                best_item.get("section"),
                source=str(best_item.get("source") or ""),
            )
            checked = _verify_supporting_spans(
                [
                    VerbatimSpan(
                        source="evidence_paper",
                        ref_id=paper_id,
                        page=_clean_page_number(raw_page),
                        section=ev_section,
                        quote=snippet,
                    )
                ],
                uploaded_source_texts=uploaded_source_texts,
                evidence_source_texts=evidence_source_texts,
                evidence_meta_map={paper_id: best_item},
            )
            if checked:
                return checked

    proposed = str(uploaded_source_texts.get("proposed_idea") or "").strip()
    if proposed:
        snippet = _extract_best_matching_snippet(proposed, query, max_chars=240)
        if snippet:
            checked = _verify_supporting_spans(
                [
                    VerbatimSpan(
                        source="uploaded_pdf",
                        ref_id="proposed_idea",
                        page=None,
                        section="",
                        quote=snippet,
                    )
                ],
                uploaded_source_texts=uploaded_source_texts,
                evidence_source_texts=evidence_source_texts,
            )
            if checked:
                return checked

    return []


def assess_feasibility_llm(
    proposed_idea: str,
    retrieved_evidence: list[dict[str, Any]],
    provider: str | None = None,
    paper_facts_context: str = "",
) -> FeasibilityAssessment:
    """Assess feasibility of ``proposed_idea`` against ``retrieved_evidence`` with strict citation filtering."""
    valid_paper_ids = _extract_valid_paper_ids(retrieved_evidence)
    user_prompt = _build_user_prompt(
        proposed_idea=proposed_idea,
        valid_paper_ids=valid_paper_ids,
        compacted_evidence=_compact_evidence(retrieved_evidence),
        paper_facts_context=paper_facts_context,
    )

    assessment = invoke_structured(
        system_prompt=FEASIBILITY_SYSTEM_PROMPT,
        user_prompt=user_prompt,
        schema=FeasibilityAssessment,
        provider=provider,
    )
    filtered = _filter_feasibility_citations(assessment, valid_paper_ids)

    uploaded_texts: dict[str, str] = {}
    if (proposed_idea or "").strip():
        uploaded_texts["proposed_idea"] = proposed_idea
    if (paper_facts_context or "").strip():
        uploaded_texts["uploaded_pdf"] = paper_facts_context
    evidence_texts = _build_evidence_source_map(retrieved_evidence)
    evidence_meta_map: dict[str, dict[str, Any]] = {}
    for item in retrieved_evidence or []:
        if isinstance(item, dict):
            pid = str(item.get("paper_id") or "").strip()
            if pid and pid not in evidence_meta_map:
                evidence_meta_map[pid] = item

    verified_factors: list[FeasibilityFactor] = []
    for factor in filtered.factors:
        verified_spans = _verify_supporting_spans(
            factor.supporting_spans,
            uploaded_source_texts=uploaded_texts,
            evidence_source_texts=evidence_texts,
            evidence_meta_map=evidence_meta_map,
        )
        if not verified_spans:
            verified_spans = _fallback_span_for_factor(
                factor=factor,
                uploaded_source_texts=uploaded_texts,
                evidence_source_texts=evidence_texts,
                retrieved_evidence=retrieved_evidence,
            )
        verified_factors.append(
            factor.model_copy(update={"supporting_spans": verified_spans})
        )
    with_verified_spans = filtered.model_copy(update={"factors": verified_factors})
    return _reconcile_feasibility_score(with_verified_spans)


def assess_gaps_llm(
    proposed_idea: str,
    retrieved_evidence: list[dict[str, Any]],
    provider: str | None = None,
    paper_facts_context: str = "",
) -> GapAssessment:
    """Assess evidence-grounded research gaps relative to ``proposed_idea`` with strict citation filtering."""
    valid_paper_ids = _extract_valid_paper_ids(retrieved_evidence)
    user_prompt = _build_user_prompt(
        proposed_idea=proposed_idea,
        valid_paper_ids=valid_paper_ids,
        compacted_evidence=_compact_evidence(retrieved_evidence),
        paper_facts_context=paper_facts_context,
    )

    assessment = invoke_structured(
        system_prompt=GAPS_SYSTEM_PROMPT,
        user_prompt=user_prompt,
        schema=GapAssessment,
        provider=provider,
    )
    return _filter_gaps_citations(assessment, valid_paper_ids)


def build_input_claims(
    proposed_idea: str,
    paper_facts: dict[str, Any] | None = None,
    model_roles: dict[str, list[dict[str, Any]]] | None = None,
    max_claims: int = 12,
) -> list[dict[str, str]]:
    """Build numbered input claims (U1, U2, ...) from extracted PDF facts or raw idea text."""
    claims: list[dict[str, str]] = []
    seen: set[str] = set()

    def _add(
        category: str,
        text: Any,
        section: str = "",
        page: Any = None,
        evidence_quote: str = "",
    ) -> None:
        if len(claims) >= max_claims:
            return
        cleaned = " ".join(str(text or "").split()).strip()
        if not cleaned:
            return
        key = cleaned.lower()
        if key in seen:
            return
        seen.add(key)
        entry: dict[str, str] = {
            "claim_id": f"U{len(claims) + 1}",
            "category": category,
            "text": cleaned,
        }
        if section:
            entry["section"] = section
        if page is not None and page != "":
            entry["page"] = str(page)
        cleaned_quote = " ".join(str(evidence_quote or "").split()).strip()
        if cleaned_quote:
            entry["evidence_quote"] = cleaned_quote
        claims.append(entry)

    if isinstance(paper_facts, dict) and paper_facts:
        has_richer_context = any(
            isinstance(item, dict) and len(str(item.get("value") or "").split()) >= 2
            for cat in ("contributions", "datasets", "metrics", "limitations", "models_methods")
            for item in (paper_facts.get(cat) or [])
        )
        sources: list[tuple[str, list[dict[str, Any]]]] = [
            ("contribution", list(paper_facts.get("contributions") or [])),
            (
                "method",
                list((model_roles or {}).get("proposed") or paper_facts.get("models_methods") or []),
            ),
            ("dataset", list(paper_facts.get("datasets") or [])),
            ("metric", list(paper_facts.get("metrics") or [])),
            ("limitation", list(paper_facts.get("limitations") or [])),
        ]
        for category, items in sources:
            for item in items:
                if not isinstance(item, dict):
                    continue
                val_str = " ".join(str(item.get("value") or "").split()).strip()
                # Skip bare 1-word proper-noun/model-only labels (e.g., "BioLens") when richer facts exist.
                if category == "method" and has_richer_context and len(val_str.split()) == 1:
                    continue
                _add(
                    category=category,
                    text=val_str,
                    section=_clean_section_label(item.get("section")),
                    page=item.get("page_number"),
                    evidence_quote=str(item.get("evidence_quote") or ""),
                )

    if not claims:
        raw_idea = " ".join(str(proposed_idea or "").split()).strip()
        if raw_idea:
            sentences = [
                s.strip()
                for s in re.split(r"(?<=[.!?])\s+", raw_idea)
                if s.strip()
            ]
            for sentence in sentences:
                _add(category="idea_claim", text=sentence)

    return claims


def _clean_page_number(raw_page: Any) -> int | None:
    """Return a valid 1-based integer page number, or None when absent/invalid."""
    if raw_page is None or isinstance(raw_page, bool):
        return None
    if isinstance(raw_page, int):
        return raw_page if raw_page >= 1 else None
    if isinstance(raw_page, float):
        return int(raw_page) if raw_page >= 1 and raw_page.is_integer() else None
    text = str(raw_page).strip()
    if text.isdigit():
        num = int(text)
        return num if num >= 1 else None
    return None


def _clean_optional_str(val: Any) -> str:
    text = str(val if val is not None else "").strip()
    if not text or text.lower() in {"null", "none", "n/a"}:
        return ""
    return text


def build_evidence_facts(
    retrieved_evidence: list[dict[str, Any]],
    max_chars_per_item: int = 1200,
) -> list[dict[str, Any]]:
    """Build numbered retrieved evidence facts (P1, P2, ...) tied to source paper_ids."""
    facts: list[dict[str, Any]] = []
    for item in retrieved_evidence:
        if not isinstance(item, dict):
            continue
        paper_id = str(item.get("paper_id") or "").strip()
        if not paper_id:
            continue
        raw_text = item.get("evidence")
        if raw_text is None:
            raw_text = item.get("text") or ""
        text_str = " ".join(str(raw_text).split()).strip()
        if max_chars_per_item > 0 and len(text_str) > max_chars_per_item:
            text_str = text_str[:max_chars_per_item].rstrip()

        source_name = str(item.get("source") or "").strip()
        raw_page = item.get("page") if item.get("page") is not None else item.get("page_number")
        clean_page = _clean_page_number(raw_page)
        entry: dict[str, Any] = {
            "evidence_id": f"P{len(facts) + 1}",
            "paper_id": paper_id,
            "page": clean_page,
            "section": _clean_section_label(item.get("section"), source=source_name),
            "fact": text_str,
        }
        if source_name:
            entry["source"] = source_name
        raw_title = item.get("title") or item.get("paper_title")
        if raw_title:
            entry["title"] = str(raw_title).strip()
        if item.get("year") is not None:
            entry["year"] = item["year"]
        doi = _clean_optional_str(
            item.get("doi") or item.get("DOI") or item.get("paper_doi")
        )
        if doi:
            entry["doi"] = doi
        url = _clean_optional_str(item.get("url") or item.get("landing_url"))
        if url:
            entry["url"] = url
        facts.append(entry)
    return facts


def verify_claim_evidence_links(
    links: list[ClaimEvidenceLink],
    input_claims: list[dict[str, str]],
    evidence_facts: list[dict[str, Any]],
) -> list[ClaimEvidenceLink]:
    """Deterministically verify U# coverage (exact 1:1), strip hallucinated P# IDs, and ensure verified quotes."""
    valid_claim_ids = [c["claim_id"] for c in input_claims]
    valid_claim_set = set(valid_claim_ids)
    claims_by_id = {c["claim_id"]: c for c in input_claims if c.get("claim_id")}
    evidence_by_id = {str(e["evidence_id"]): e for e in evidence_facts if e.get("evidence_id")}
    valid_evidence_ids = set(evidence_by_id.keys())

    uploaded_source_texts: dict[str, str] = {}
    for c in input_claims:
        cid = str(c.get("claim_id") or "").strip()
        if cid:
            parts = [str(c.get("text") or ""), str(c.get("evidence_quote") or "")]
            uploaded_source_texts[cid] = "\n".join(p for p in parts if p)

    evidence_source_texts: dict[str, str] = {}
    for e in evidence_facts:
        eid = str(e.get("evidence_id") or "").strip()
        pid = str(e.get("paper_id") or "").strip()
        fact_text = str(e.get("fact") or "")
        if eid and fact_text:
            evidence_source_texts[eid] = fact_text
        if pid and fact_text:
            prev = evidence_source_texts.get(pid, "")
            evidence_source_texts[pid] = f"{prev}\n{fact_text}".strip()

    def _fill_missing_spans(
        cid: str,
        eids: list[str],
        existing_spans: list[VerbatimSpan],
    ) -> list[VerbatimSpan]:
        result = list(existing_spans)
        claim_obj = claims_by_id.get(cid) or {}
        claim_text = str(claim_obj.get("text") or "").strip()

        # Normalize section labels and preserve valid page numbers cleanly (avoid "Null" / "p. null").
        normalized_result: list[VerbatimSpan] = []
        for sp in result:
            sec = sp.section
            pg = _clean_page_number(sp.page)
            if sp.source == "evidence_paper" and sp.ref_id in evidence_by_id:
                ev_obj = evidence_by_id[sp.ref_id]
                sec = _clean_section_label(sec or ev_obj.get("section"), source=str(ev_obj.get("source") or ""))
                if pg is None:
                    pg = _clean_page_number(ev_obj.get("page"))
            else:
                sec = _clean_section_label(sec)
                if pg is None and sp.source == "uploaded_pdf":
                    pg = _clean_page_number(claim_obj.get("page"))
            normalized_result.append(sp.model_copy(update={"section": sec, "page": pg}))
        result = normalized_result

        # Ensure at least 1 verified U# quote span when uploaded claim text/quote exists.
        has_u_span = any(sp.source == "uploaded_pdf" and sp.ref_id == cid and sp.verified for sp in result)
        if not has_u_span:
            u_quote = str(claim_obj.get("evidence_quote") or claim_text).strip()
            if u_quote:
                page_raw = claim_obj.get("page")
                u_page = int(page_raw) if str(page_raw or "").isdigit() else None
                u_sec = _clean_section_label(claim_obj.get("section"))
                candidate = VerbatimSpan(
                    source="uploaded_pdf",
                    ref_id=cid,
                    page=u_page,
                    section=u_sec,
                    quote=_extract_best_matching_snippet(u_quote, claim_text, max_chars=260) or u_quote[:260],
                )
                checked_u = _verify_supporting_spans(
                    [candidate],
                    uploaded_source_texts=uploaded_source_texts,
                    evidence_source_texts=evidence_source_texts,
                    evidence_meta_map=evidence_by_id,
                )
                result.extend(checked_u)

        # Ensure at least 1 verified quote span for EVERY linked P# ID.
        covered_p_ids = {
            sp.ref_id for sp in result if sp.source == "evidence_paper" and sp.verified
        }
        for eid in eids:
            if eid in covered_p_ids:
                continue
            ev_obj = evidence_by_id.get(eid)
            src_text = evidence_source_texts.get(eid, "")
            if not ev_obj or not src_text:
                continue
            snippet = _extract_best_matching_snippet(src_text, claim_text, max_chars=240)
            if not snippet:
                continue
            ev_section = _clean_section_label(
                ev_obj.get("section"),
                source=str(ev_obj.get("source") or ""),
            )
            candidate_p = VerbatimSpan(
                source="evidence_paper",
                ref_id=eid,
                page=ev_obj.get("page"),
                section=ev_section,
                quote=snippet,
            )
            checked_p = _verify_supporting_spans(
                [candidate_p],
                uploaded_source_texts=uploaded_source_texts,
                evidence_source_texts=evidence_source_texts,
                evidence_meta_map=evidence_by_id,
            )
            if checked_p:
                result.extend(checked_p)
                covered_p_ids.add(eid)

        return result

    by_claim: dict[str, ClaimEvidenceLink] = {}
    for link in links or []:
        cid = link.claim_id.strip()
        if cid not in valid_claim_set or cid in by_claim:
            continue
        cleaned_eids = list(
            dict.fromkeys(
                eid.strip()
                for eid in link.evidence_ids
                if isinstance(eid, str) and eid.strip() in valid_evidence_ids
            )
        )
        # Promote any valid P# cited inside supporting_spans if omitted from evidence_ids.
        for sp in link.supporting_spans:
            if (
                sp.source == "evidence_paper"
                and isinstance(sp.ref_id, str)
                and sp.ref_id.strip() in valid_evidence_ids
            ):
                rid = sp.ref_id.strip()
                if rid not in cleaned_eids:
                    cleaned_eids.append(rid)

        relation = link.relation
        rationale = link.rationale.strip()
        # Never show Supported/Incremental/Overlaps/Contradicts with zero linked P# evidence.
        if not cleaned_eids and relation in {"overlaps", "supported", "contradicts", "incremental"}:
            relation = "unverified"
        verified_spans = _verify_supporting_spans(
            link.supporting_spans,
            uploaded_source_texts=uploaded_source_texts,
            evidence_source_texts=evidence_source_texts,
            evidence_meta_map=evidence_by_id,
        )
        # Keep every valid P# ID in cleaned_eids even if the LLM quote failed substring verification;
        # _fill_missing_spans deterministically attaches the best-matching verbatim sentence from P#.
        verified_spans = _fill_missing_spans(cid, cleaned_eids, verified_spans)
        by_claim[cid] = link.model_copy(
            update={
                "claim_id": cid,
                "evidence_ids": cleaned_eids,
                "relation": relation,
                "rationale": rationale,
                "supporting_spans": verified_spans,
            }
        )

    verified: list[ClaimEvidenceLink] = []
    for cid in valid_claim_ids:
        if cid in by_claim:
            verified.append(by_claim[cid])
        else:
            fallback_spans = _fill_missing_spans(cid, [], [])
            verified.append(
                ClaimEvidenceLink(
                    claim_id=cid,
                    evidence_ids=[],
                    relation="unverified",
                    score_impact="neutral",
                    rationale="No verified link was returned by the model for this claim; insufficient evidence to assess.",
                    supporting_spans=fallback_spans,
                )
            )
    return verified


def assess_claim_traceability_llm(
    proposed_idea: str,
    retrieved_evidence: list[dict[str, Any]],
    provider: str | None = None,
    paper_facts: dict[str, Any] | None = None,
    model_roles: dict[str, list[dict[str, Any]]] | None = None,
) -> tuple[ClaimTraceabilityAssessment, list[dict[str, str]], list[dict[str, Any]]]:
    """Run COMBINED_SYSTEM_PROMPT to produce verified U# -> P# claim-to-evidence links."""
    input_claims = build_input_claims(
        proposed_idea=proposed_idea,
        paper_facts=paper_facts,
        model_roles=model_roles,
    )
    evidence_facts = build_evidence_facts(retrieved_evidence)

    user_prompt = "\n\n".join(
        [
            f"Input Claims (U#):\n{json.dumps(input_claims, indent=2, ensure_ascii=False)}",
            f"Retrieved Evidence Facts (P#):\n{json.dumps(evidence_facts, indent=2, ensure_ascii=False)}",
        ]
    )

    assessment = invoke_structured(
        system_prompt=COMBINED_SYSTEM_PROMPT,
        user_prompt=user_prompt,
        schema=ClaimTraceabilityAssessment,
        provider=provider,
    )
    verified_links = verify_claim_evidence_links(
        links=assessment.claim_evidence_links,
        input_claims=input_claims,
        evidence_facts=evidence_facts,
    )
    verified_assessment = assessment.model_copy(
        update={"claim_evidence_links": verified_links}
    )
    return verified_assessment, input_claims, evidence_facts


def assess_all_llm(
    proposed_idea: str,
    retrieved_evidence: list[dict[str, Any]],
    provider: str | None = None,
    paper_facts_context: str = "",
    paper_facts: dict[str, Any] | None = None,
    model_roles: dict[str, list[dict[str, Any]]] | None = None,
    include_traceability: bool = False,
) -> CombinedResearchAssessment:
    """Run novelty, feasibility, and research gap assessments concurrently via ThreadPoolExecutor.

    When ``include_traceability=True``, also runs ``COMBINED_SYSTEM_PROMPT`` to attach
    verified ``U# -> P#`` ``claim_evidence_links``, ``traceability_summary``,
    ``input_claims``, and ``evidence_facts`` while keeping existing fields intact.
    """
    def _timed_novelty() -> NoveltyAssessment:
        t0 = time.perf_counter()
        res = assess_novelty_llm(
            proposed_idea=proposed_idea,
            retrieved_evidence=retrieved_evidence,
            provider=provider,
            paper_facts_context=paper_facts_context,
        )
        print(f"[timing] novelty: {time.perf_counter() - t0:.2f}s")
        return res

    def _timed_feasibility() -> FeasibilityAssessment:
        t0 = time.perf_counter()
        res = assess_feasibility_llm(
            proposed_idea=proposed_idea,
            retrieved_evidence=retrieved_evidence,
            provider=provider,
            paper_facts_context=paper_facts_context,
        )
        print(f"[timing] feasibility: {time.perf_counter() - t0:.2f}s")
        return res

    def _timed_gaps() -> GapAssessment:
        t0 = time.perf_counter()
        res = assess_gaps_llm(
            proposed_idea=proposed_idea,
            retrieved_evidence=retrieved_evidence,
            provider=provider,
            paper_facts_context=paper_facts_context,
        )
        print(f"[timing] gaps: {time.perf_counter() - t0:.2f}s")
        return res

    raw_workers = os.environ.get("RI_MAX_WORKERS", "1")
    try:
        parsed_workers = int(raw_workers)
    except ValueError:
        parsed_workers = 1
    max_workers = max(1, min(3, parsed_workers))

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        nov_future = executor.submit(_timed_novelty)
        fea_future = executor.submit(_timed_feasibility)
        gap_future = executor.submit(_timed_gaps)

        novelty_res = nov_future.result()
        feasibility_res = fea_future.result()
        gaps_res = gap_future.result()

    claim_links: list[ClaimEvidenceLink] = []
    trace_summary = ""
    input_claims: list[dict[str, str]] = []
    evidence_facts: list[dict[str, Any]] = []

    if include_traceability:
        t0 = time.perf_counter()
        trace_res, input_claims, evidence_facts = assess_claim_traceability_llm(
            proposed_idea=proposed_idea,
            retrieved_evidence=retrieved_evidence,
            provider=provider,
            paper_facts=paper_facts,
            model_roles=model_roles,
        )
        claim_links = trace_res.claim_evidence_links
        trace_summary = trace_res.executive_summary
        print(f"[timing] traceability: {time.perf_counter() - t0:.2f}s")

    return CombinedResearchAssessment(
        novelty=novelty_res,
        feasibility=feasibility_res,
        gaps=gaps_res,
        comparison_matrix=[],
        claim_evidence_links=claim_links,
        traceability_summary=trace_summary,
        input_claims=input_claims,
        evidence_facts=evidence_facts,
    )
