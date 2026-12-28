"""Pure deterministic 0-LLM Execution Plan builder + on-demand 1-LLM Methodology Re-Implementation blueprint."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Literal, Mapping

from pydantic import BaseModel, ConfigDict, Field

REIMPLEMENTATION_CACHE_VERSION = "reimpl-v1"


def _format_location(
    page: Any = None,
    line_start: Any = None,
    line_end: Any = None,
    sentence_index: Any = None,
    section: Any = None,
) -> str:
    """Format exact source provenance cleanly without ever emitting 'Null' or 'p. None'."""
    parts: list[str] = []
    sec = str(section or "").strip()
    if sec and sec.lower() not in {"null", "none", "n/a", "unknown"}:
        parts.append(sec.replace("_", " ").title())
    if isinstance(page, int) and not isinstance(page, bool) and page >= 1:
        parts.append(f"p. {page}")
    if isinstance(line_start, int) and not isinstance(line_start, bool) and line_start >= 1:
        if isinstance(line_end, int) and not isinstance(line_end, bool) and line_end > line_start:
            parts.append(f"Lines {line_start}\u2013{line_end}")
        else:
            parts.append(f"Line {line_start}")
    elif isinstance(sentence_index, int) and not isinstance(sentence_index, bool) and sentence_index >= 1:
        parts.append(f"Sentence {sentence_index}")
    return " \u00b7 ".join(parts)


def _first_span_location(spans: Any) -> str:
    if not isinstance(spans, list):
        return ""
    for sp in spans:
        if not isinstance(sp, Mapping):
            continue
        loc = _format_location(
            page=sp.get("page"),
            line_start=sp.get("line_start"),
            line_end=sp.get("line_end"),
            sentence_index=sp.get("sentence_index"),
            section=sp.get("section"),
        )
        ref = str(sp.get("ref_id") or "").strip()
        if ref and loc:
            return f"{ref} \u00b7 {loc}"
        if loc:
            return loc
        if ref:
            return ref
    return ""


def _make_item(
    counter: dict[str, int],
    priority: str,
    category: str,
    target_id: str,
    issue: str,
    action: str,
    source_provenance: str,
    estimated_impact: str,
) -> dict[str, str]:
    counter["n"] += 1
    return {
        "id": f"EP-{counter['n']:03d}",
        "priority": priority,
        "category": category,
        "target_id": target_id,
        "issue": issue,
        "action": action,
        "source_provenance": source_provenance or "Assessment output",
        "estimated_impact": estimated_impact,
    }


def _remediation_for_contaminated(reason: str, retraction_details: str, affected_claims: list[str]) -> tuple[str, str]:
    claims_txt = f" Re-verify affected claim(s): {', '.join(affected_claims)}." if affected_claims else ""
    r = reason.lower()
    if r == "retracted":
        detail = f" ({retraction_details})" if retraction_details else ""
        return (
            f"Reference is retracted{detail}.",
            f"Remove or replace this retracted citation with a valid, non-retracted peer-reviewed source.{claims_txt}",
        )
    if r == "metadata_mismatch":
        return (
            "Reference DOI resolves to conflicting title, year, or author metadata.",
            f"Correct the DOI or bibliographic fields (title, year, authors) to match the intended publication.{claims_txt}",
        )
    return (
        "Reference could not be located on Crossref or OpenAlex (clean miss on both).",
        f"Verify the publication exists; supply a working DOI/venue record or remove the citation if invalid.{claims_txt}",
    )


def build_deterministic_execution_plan(assessment: Mapping[str, Any] | None) -> dict[str, Any]:
    """Build a prioritized, zero-LLM-call execution plan from an assessment dict.

    Returns deterministic buckets:
      - ``p0_critical_integrity``: contaminated references & distorted/unmatched quotes.
      - ``p1_feasibility_and_evidence``: weak/risky 5-axis feasibility factors & unverified positive claims.
      - ``p2_novelty_and_gaps``: research gaps & unverified references upgradeable with DOIs/metadata.
    """
    data = assessment if isinstance(assessment, Mapping) else {}
    counter = {"n": 0}
    p0: list[dict[str, str]] = []
    p1: list[dict[str, str]] = []
    p2: list[dict[str, str]] = []

    ref_integrity = data.get("reference_integrity")
    if not isinstance(ref_integrity, Mapping):
        ref_integrity = {}

    refs_by_id: dict[str, Mapping[str, Any]] = {}
    for ref in ref_integrity.get("references") or []:
        if isinstance(ref, Mapping) and ref.get("ref_id"):
            refs_by_id[str(ref["ref_id"]).strip()] = ref

    # Support both "claim_statuses" (ReferenceAuditReport schema) and alias "claim_integrity".
    claim_statuses = list(
        ref_integrity.get("claim_statuses")
        or ref_integrity.get("claim_integrity")
        or []
    )
    affected_claims_by_ref: dict[str, list[str]] = {}
    for cs in claim_statuses:
        if not isinstance(cs, Mapping):
            continue
        cid = str(cs.get("claim_id") or "").strip()
        if not cid:
            continue
        for rid in cs.get("contaminated_ref_ids") or []:
            key = str(rid or "").strip()
            if key and cid not in affected_claims_by_ref.setdefault(key, []):
                affected_claims_by_ref[key].append(cid)

    sensitivity = ref_integrity.get("sensitivity")
    if not isinstance(sensitivity, Mapping):
        sensitivity = {}
    sens_delta_nov = sensitivity.get("delta_novelty")
    sens_delta_feas = sensitivity.get("delta_feasibility")

    # ---------------- P0: Critical Integrity ----------------
    verdicts = [v for v in (ref_integrity.get("verdicts") or []) if isinstance(v, Mapping)]
    for v in sorted(verdicts, key=lambda item: str(item.get("ref_id") or "")):
        rid = str(v.get("ref_id") or "").strip()
        if not rid:
            continue
        verdict_val = str(v.get("verdict") or "").strip().lower()
        if verdict_val != "contaminated":
            continue
        reason = str(v.get("reason") or "not_found").strip()
        ref_meta = refs_by_id.get(rid) or {}
        prov = _format_location(
            page=ref_meta.get("page"),
            line_start=ref_meta.get("line_start"),
            line_end=ref_meta.get("line_end"),
        )
        affected = sorted(affected_claims_by_ref.get(rid, []))
        issue_txt, action_txt = _remediation_for_contaminated(
            reason=reason,
            retraction_details=str(v.get("retraction_details") or "").strip(),
            affected_claims=affected,
        )
        impact = "High — eliminates contaminated evidence"
        if isinstance(sens_delta_nov, int) or isinstance(sens_delta_feas, int):
            parts = []
            if isinstance(sens_delta_nov, int) and sens_delta_nov != 0:
                parts.append(f"Novelty {sens_delta_nov:+d}")
            if isinstance(sens_delta_feas, int) and sens_delta_feas != 0:
                parts.append(f"Feasibility {sens_delta_feas:+d}")
            if parts:
                impact = f"High — sensitivity shift ({', '.join(parts)})"
        p0.append(
            _make_item(
                counter,
                priority="P0",
                category="contaminated_reference",
                target_id=rid,
                issue=issue_txt,
                action=action_txt,
                source_provenance=prov or f"Reference {rid}",
                estimated_impact=impact,
            )
        )

    misquotations = [m for m in (ref_integrity.get("misquotations") or []) if isinstance(m, Mapping)]
    for mq in sorted(
        misquotations,
        key=lambda item: (
            str(item.get("cited_ref_id") or ""),
            str(item.get("flag_type") or ""),
            str(item.get("attributed_quote") or "")[:40],
        ),
    ):
        flag_type = str(mq.get("flag_type") or "").strip().lower()
        if flag_type not in {"distorted", "unmatched"}:
            continue
        cited_id = str(mq.get("cited_ref_id") or "unknown").strip()
        quote_preview = " ".join(str(mq.get("attributed_quote") or "").split())[:110]
        note = str(mq.get("note") or "").strip()
        prov = _format_location(
            page=mq.get("page"),
            line_start=mq.get("line_start"),
            line_end=mq.get("line_end"),
        )
        issue_txt = (
            f"Quote attributed to {cited_id} flagged as '{flag_type}'"
            + (f": {note}" if note else f': "{quote_preview}".')
        )
        if flag_type == "distorted":
            action_txt = (
                f"Compare the attributed wording/numbers against the exact source passage in {cited_id} "
                "and replace with a verbatim quote or accurate paraphrase."
            )
        else:
            action_txt = (
                f"Verify whether \"{quote_preview}\" actually appears in {cited_id}; "
                "re-attribute to the correct source or rewrite the claim."
            )
        p0.append(
            _make_item(
                counter,
                priority="P0",
                category=f"misquotation_{flag_type}",
                target_id=cited_id,
                issue=issue_txt,
                action=action_txt,
                source_provenance=prov or f"Quote citing {cited_id}",
                estimated_impact="High — prevents quote distortion / misattribution",
            )
        )

    # ---------------- P1: Feasibility & Evidence ----------------
    feas_block = data.get("feasibility_assessment") or data.get("feasibility")
    if not isinstance(feas_block, Mapping):
        feas_block = {}
    factors = [f for f in (feas_block.get("factors") or []) if isinstance(f, Mapping)]
    for fac in sorted(factors, key=lambda item: str(item.get("factor") or "")):
        fname = str(fac.get("factor") or "").strip()
        rating = str(fac.get("rating") or "").strip().lower()
        is_risk = fname == "technical_risk"
        needs_action = (
            (is_risk and rating in {"high", "medium"})
            or (not is_risk and rating in {"low", "medium"})
        )
        if not needs_action:
            continue
        reasoning = " ".join(str(fac.get("reasoning") or "").split()).strip()
        mitigation = " ".join(str(fac.get("mitigation") or "").split()).strip()
        prov = _first_span_location(fac.get("supporting_spans"))
        label = fname.replace("_", " ").title()
        issue_txt = (
            f"{label} rated '{rating}' (inverted risk polarity)."
            if is_risk
            else f"{label} rated '{rating}'."
        )
        if reasoning:
            issue_txt = f"{issue_txt} {reasoning[:160]}"
        action_txt = (
            mitigation
            if mitigation
            else f"Strengthen {label.lower()} with concrete specifications, resources, or validation evidence."
        )
        impact = (
            "High — resolves critical feasibility bottleneck"
            if (is_risk and rating == "high") or (not is_risk and rating == "low")
            else "Medium — raises feasibility axis score (+3 pts potential)"
        )
        p1.append(
            _make_item(
                counter,
                priority="P1",
                category="feasibility_factor",
                target_id=fname or "feasibility_axis",
                issue=issue_txt,
                action=action_txt,
                source_provenance=prov or f"Feasibility axis: {fname}",
                estimated_impact=impact,
            )
        )

    claim_links = [c for c in (data.get("claim_evidence_links") or []) if isinstance(c, Mapping)]
    for link in sorted(claim_links, key=lambda item: str(item.get("claim_id") or "")):
        cid = str(link.get("claim_id") or "").strip()
        relation = str(link.get("relation") or "").strip().lower()
        score_impact = str(link.get("score_impact") or "").strip().lower()
        eids = [str(e or "").strip() for e in (link.get("evidence_ids") or []) if str(e or "").strip()]
        if relation == "unverified" and (score_impact == "positive" or not eids):
            rationale = " ".join(str(link.get("rationale") or "").split()).strip()
            prov = _first_span_location(link.get("supporting_spans"))
            p1.append(
                _make_item(
                    counter,
                    priority="P1",
                    category="unverified_claim",
                    target_id=cid or "claim",
                    issue=(
                        f"Claim {cid} is unverified with no matched P# evidence."
                        + (f" {rationale[:140]}" if rationale else "")
                    ),
                    action=(
                        f"Attach direct empirical results, a benchmark citation, or a verified P# source backing {cid}."
                    ),
                    source_provenance=prov or f"Claim {cid}",
                    estimated_impact="Medium — closes evidence gap on key claim",
                )
            )

    # ---------------- P2: Novelty & Gaps ----------------
    gaps_block = data.get("gaps")
    gap_items: list[Mapping[str, Any]] = []
    if isinstance(gaps_block, Mapping):
        gap_items = [g for g in (gaps_block.get("gaps") or []) if isinstance(g, Mapping)]
    elif isinstance(gaps_block, list):
        gap_items = [g for g in gaps_block if isinstance(g, Mapping)]

    for idx, gap in enumerate(
        sorted(gap_items, key=lambda item: (str(item.get("severity") or ""), str(item.get("title") or ""))),
        start=1,
    ):
        title = str(gap.get("title") or gap.get("gap_type") or f"Gap {idx}").strip()
        desc = " ".join(str(gap.get("description") or "").split()).strip()
        direction = " ".join(str(gap.get("suggested_direction") or "").split()).strip()
        severity = str(gap.get("severity") or "medium").strip().lower()
        cits = [
            str(c.get("paper_id") or "").strip()
            for c in (gap.get("citations") or [])
            if isinstance(c, Mapping) and str(c.get("paper_id") or "").strip()
        ]
        prov = f"Evidence: {', '.join(sorted(dict.fromkeys(cits)))}" if cits else "Research Gaps analysis"
        action_txt = (
            direction
            if direction
            else f"Address '{title}' with targeted experiments, baselines, or tighter contribution framing."
        )
        p2.append(
            _make_item(
                counter,
                priority="P2",
                category="research_gap",
                target_id=str(gap.get("gap_type") or f"GAP-{idx}"),
                issue=f"[{severity}] {title}" + (f": {desc[:140]}" if desc else ""),
                action=action_txt,
                source_provenance=prov,
                estimated_impact=f"{severity.title()} — strengthens novelty & completeness",
            )
        )

    for v in sorted(verdicts, key=lambda item: str(item.get("ref_id") or "")):
        rid = str(v.get("ref_id") or "").strip()
        if not rid or str(v.get("verdict") or "").strip().lower() != "unverified":
            continue
        reason = str(v.get("reason") or "insufficient_metadata").strip()
        ref_meta = refs_by_id.get(rid) or {}
        prov = _format_location(
            page=ref_meta.get("page"),
            line_start=ref_meta.get("line_start"),
            line_end=ref_meta.get("line_end"),
        )
        if reason == "api_unavailable":
            action_txt = f"Re-run reference audit for {rid} once Crossref/OpenAlex rate limits clear."
        else:
            action_txt = f"Add a clean DOI, full author list, venue, and publication year for {rid} to enable automated verification."
        p2.append(
            _make_item(
                counter,
                priority="P2",
                category="unverified_reference",
                target_id=rid,
                issue=f"Reference {rid} could not be definitively verified ({reason.replace('_', ' ')}).",
                action=action_txt,
                source_provenance=prov or f"Reference {rid}",
                estimated_impact="Low — improves bibliography audit coverage",
            )
        )

    summary = {
        "total_actions": len(p0) + len(p1) + len(p2),
        "p0_count": len(p0),
        "p1_count": len(p1),
        "p2_count": len(p2),
        "mode": "deterministic_zero_llm",
    }
    return {
        "summary": summary,
        "p0_critical_integrity": p0,
        "p1_feasibility_and_evidence": p1,
        "p2_novelty_and_gaps": p2,
    }


# ---------------------------------------------------------------------------
# On-demand 1-LLM-call Methodology Re-Implementation Blueprint
# ---------------------------------------------------------------------------

class PositioningUpgradeItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    target_claim_or_gap: str = Field(..., min_length=1)
    current_weakness: str = Field(..., min_length=1)
    proposed_reframe: str = Field(..., min_length=1)
    differentiate_against_refs: list[str] = Field(default_factory=list)


class MethodologyChangeItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    component: str = Field(..., min_length=1)
    current_approach: str = Field(..., min_length=1)
    proposed_reimplementation: str = Field(..., min_length=1)
    rationale: str = Field(..., min_length=1)
    targets_id: str = Field(..., min_length=1)


class DatasetBaselineItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    item_type: Literal["dataset", "baseline", "control"]
    name_or_spec: str = Field(..., min_length=1)
    purpose: str = Field(..., min_length=1)
    targets_id: str = Field(..., min_length=1)


class AblationEvaluationItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    experiment: str = Field(..., min_length=1)
    metrics: list[str] = Field(default_factory=list)
    success_criteria: str = Field(..., min_length=1)
    targets_id: str = Field(..., min_length=1)


class RoadmapPhaseItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    phase: str = Field(..., min_length=1)
    title: str = Field(..., min_length=1)
    tasks: list[str] = Field(default_factory=list)
    deliverable: str = Field(..., min_length=1)


class ExpectedImpact(BaseModel):
    model_config = ConfigDict(extra="forbid")

    novelty_lift: str = Field(..., min_length=1)
    feasibility_lift: str = Field(..., min_length=1)
    gap_coverage: str = Field(..., min_length=1)


class MethodologyReimplementationPlan(BaseModel):
    """Strict structured blueprint for redesigning a manuscript's methodology."""

    model_config = ConfigDict(extra="forbid")

    executive_summary: str = Field(..., min_length=1)
    positioning_upgrade: list[PositioningUpgradeItem] = Field(default_factory=list)
    methodology_changes: list[MethodologyChangeItem] = Field(default_factory=list)
    datasets_and_baselines: list[DatasetBaselineItem] = Field(default_factory=list)
    ablation_and_evaluation: list[AblationEvaluationItem] = Field(default_factory=list)
    implementation_roadmap: list[RoadmapPhaseItem] = Field(default_factory=list)
    expected_impact: ExpectedImpact


REIMPLEMENTATION_SYSTEM_PROMPT = """You are an objective, domain-agnostic senior research architect and peer-review strategist.
Given a structured assessment report (novelty, 5-axis feasibility, research gaps, U# <-> P# claim-to-evidence links, and reference integrity audit), produce a concrete, actionable Methodology Re-Implementation Blueprint that fixes every critical weakness.

Strict Rules:
1. Stay 100% domain-agnostic — adapt recommendations strictly to the manuscript's actual field, methods, data, and constraints. Do NOT assume ML-only recipes unless the paper itself is ML.
2. NEVER build on, cite, recommend, or rely on any reference marked `contaminated` (`R#`). Treat every contaminated reference strictly as invalid and propose clean replacements or controls where affected claims (`U#`) depend on it.
3. Explicitly treat `unverified` references (`R#`) cautiously (flag metadata upgrades rather than treating them as ground truth).
4. Ground every recommendation in concrete report IDs (`U#`, `P#`, `R#`, gap title, or feasibility axis name) using `targets_id` and `differentiate_against_refs`.
5. Keep `executive_summary` concise (2-3 sentences).
6. For `methodology_changes`, clearly contrast `current_approach` vs `proposed_reimplementation`.
7. For `datasets_and_baselines`, use `item_type` strictly from `"dataset" | "baseline" | "control"`.
8. For `implementation_roadmap`, order concrete phases logically (e.g., Phase 1: Integrity & Scoping, Phase 2: Core Redesign, Phase 3: Validation & Ablations, Phase 4: Reproducibility & Revision).
9. Return strictly valid output matching the exact requested JSON schema."""


def _build_reimplementation_context(assessment: Mapping[str, Any]) -> str:
    """Serialize a compact, grounded digest of the assessment report for the 1-LLM blueprint call."""
    idea = " ".join(str(assessment.get("idea") or "").split())[:600]
    paper_facts = assessment.get("paper_facts") if isinstance(assessment.get("paper_facts"), Mapping) else {}
    novelty = assessment.get("novelty_assessment") if isinstance(assessment.get("novelty_assessment"), Mapping) else {}
    feasibility = (
        assessment.get("feasibility_assessment")
        if isinstance(assessment.get("feasibility_assessment"), Mapping)
        else (assessment.get("feasibility") if isinstance(assessment.get("feasibility"), Mapping) else {})
    )
    gaps_block = assessment.get("gaps")
    if isinstance(gaps_block, Mapping):
        gap_list = [g for g in (gaps_block.get("gaps") or []) if isinstance(g, Mapping)]
        gap_conf = gaps_block.get("gap_confidence", "")
        gap_summary = " ".join(str(gaps_block.get("summary") or "").split())[:300]
    elif isinstance(gaps_block, list):
        gap_list = [g for g in gaps_block if isinstance(g, Mapping)]
        gap_conf = ""
        gap_summary = ""
    else:
        gap_list = []
        gap_conf = ""
        gap_summary = ""

    claim_links = [
        {
            "claim_id": c.get("claim_id"),
            "relation": c.get("relation"),
            "score_impact": c.get("score_impact"),
            "evidence_ids": c.get("evidence_ids") or [],
            "rationale": " ".join(str(c.get("rationale") or "").split())[:220],
        }
        for c in (assessment.get("claim_evidence_links") or [])
        if isinstance(c, Mapping)
    ][:25]

    ref_int = assessment.get("reference_integrity") if isinstance(assessment.get("reference_integrity"), Mapping) else {}
    refs_by_id = {
        str(r.get("ref_id") or "").strip(): r
        for r in (ref_int.get("references") or [])
        if isinstance(r, Mapping) and r.get("ref_id")
    }
    contaminated_refs: list[dict[str, Any]] = []
    unverified_refs: list[dict[str, Any]] = []
    verified_count = 0
    for v in (ref_int.get("verdicts") or []):
        if not isinstance(v, Mapping):
            continue
        rid = str(v.get("ref_id") or "").strip()
        verdict = str(v.get("verdict") or "").strip().lower()
        ref_meta = refs_by_id.get(rid) or {}
        if verdict == "contaminated":
            contaminated_refs.append({
                "ref_id": rid,
                "reason": v.get("reason") or "not_found",
                "retraction_details": v.get("retraction_details") or "",
                "title": str(ref_meta.get("title") or "")[:140],
                "year": ref_meta.get("year"),
            })
        elif verdict == "unverified":
            unverified_refs.append({
                "ref_id": rid,
                "reason": v.get("reason") or "insufficient_metadata",
                "title": str(ref_meta.get("title") or "")[:100],
            })
        elif verdict == "verified":
            verified_count += 1

    misquotations = [
        {
            "cited_ref_id": m.get("cited_ref_id"),
            "flag_type": m.get("flag_type"),
            "quote": " ".join(str(m.get("attributed_quote") or "").split())[:140],
            "note": m.get("note") or "",
        }
        for m in (ref_int.get("misquotations") or [])
        if isinstance(m, Mapping) and str(m.get("flag_type") or "").lower() in {"distorted", "unmatched"}
    ][:15]

    claim_statuses = [
        {
            "claim_id": cs.get("claim_id"),
            "worst_verdict": cs.get("worst_verdict"),
            "contaminated_ref_ids": cs.get("contaminated_ref_ids") or [],
        }
        for cs in (ref_int.get("claim_statuses") or ref_int.get("claim_integrity") or [])
        if isinstance(cs, Mapping) and str(cs.get("worst_verdict") or "").lower() == "contaminated"
    ]

    det_plan = build_deterministic_execution_plan(assessment)

    digest = {
        "paper_or_idea": idea,
        "paper_title": str(paper_facts.get("title") or "").strip(),
        "extracted_methods": [
            str(m.get("name") or m.get("value") or m)[:100]
            for m in (paper_facts.get("models_methods") or [])[:10]
            if isinstance(m, (Mapping, str))
        ],
        "extracted_datasets": [
            str(d.get("name") or d.get("value") or d)[:100]
            for d in (paper_facts.get("datasets") or [])[:8]
            if isinstance(d, (Mapping, str))
        ],
        "novelty_assessment": {
            "novelty_score": novelty.get("novelty_score"),
            "novelty_tier": novelty.get("novelty_tier"),
            "core_verdict": " ".join(str(novelty.get("core_verdict") or "").split())[:350],
            "overlaps": (novelty.get("overlaps") or [])[:6],
        },
        "feasibility_assessment": {
            "feasibility_score": feasibility.get("feasibility_score"),
            "overall_feasibility": feasibility.get("overall_feasibility"),
            "factors": [
                {
                    "factor": f.get("factor"),
                    "rating": f.get("rating"),
                    "reasoning": " ".join(str(f.get("reasoning") or "").split())[:220],
                    "mitigation": " ".join(str(f.get("mitigation") or "").split())[:200],
                }
                for f in (feasibility.get("factors") or [])
                if isinstance(f, Mapping)
            ],
        },
        "research_gaps": {
            "gap_confidence": gap_conf,
            "summary": gap_summary,
            "gaps": [
                {
                    "gap_type": g.get("gap_type"),
                    "severity": g.get("severity"),
                    "title": g.get("title"),
                    "description": " ".join(str(g.get("description") or "").split())[:220],
                    "suggested_direction": " ".join(str(g.get("suggested_direction") or "").split())[:200],
                    "cited_paper_ids": [
                        str(c.get("paper_id") or "")
                        for c in (g.get("citations") or [])
                        if isinstance(c, Mapping) and c.get("paper_id")
                    ][:6],
                }
                for g in gap_list[:10]
            ],
        },
        "claim_evidence_links": claim_links,
        "reference_integrity_audit": {
            "verified_count": verified_count,
            "contaminated_count": len(contaminated_refs),
            "unverified_count": len(unverified_refs),
            "CONTAMINATED_REFS_DO_NOT_BUILD_ON": contaminated_refs[:20],
            "claims_tainted_by_contaminated_refs": claim_statuses[:20],
            "unverified_refs": unverified_refs[:20],
            "flagged_misquotations": misquotations,
        },
        "deterministic_audit_checklist_summary": det_plan["summary"],
    }
    return json.dumps(digest, indent=2, ensure_ascii=False)


def build_reimplementation_cache_key(
    assessment: Mapping[str, Any],
    report_id: str | None = None,
    provider: str | None = None,
) -> str:
    """Build a deterministic SHA-256 cache key independent of RI_ASSESS_CACHE_VERSION."""
    norm_provider = (provider or "default").strip().lower()
    rid = (report_id or str(assessment.get("report_id") or "")).strip()
    if rid:
        raw = f"{REIMPLEMENTATION_CACHE_VERSION}|report|{rid}|{norm_provider}"
    else:
        context = _build_reimplementation_context(assessment)
        digest = hashlib.sha256(context.encode("utf-8")).hexdigest()
        raw = f"{REIMPLEMENTATION_CACHE_VERSION}|digest|{digest}|{norm_provider}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def generate_reimplementation_plan_llm(
    assessment: Mapping[str, Any] | None,
    provider: str | None = None,
) -> dict[str, Any]:
    """Generate a validated MethodologyReimplementationPlan in 1 structured LLM call."""
    if not isinstance(assessment, Mapping) or not assessment:
        raise ValueError("Assessment payload must be a non-empty object.")

    from .llm_client import invoke_structured

    context = _build_reimplementation_context(assessment)
    user_prompt = (
        "Analyze the assessment report below and produce a complete, concrete, domain-agnostic "
        "Methodology Re-Implementation Blueprint.\n"
        "IMPORTANT: Do NOT build on or cite any reference listed inside "
        "`CONTAMINATED_REFS_DO_NOT_BUILD_ON`.\n\n"
        f"ASSESSMENT_REPORT_JSON:\n{context}"
    )

    try:
        plan_obj = invoke_structured(
            system_prompt=REIMPLEMENTATION_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            schema=MethodologyReimplementationPlan,
            provider=provider,
        )
        validated = (
            plan_obj
            if isinstance(plan_obj, MethodologyReimplementationPlan)
            else MethodologyReimplementationPlan.model_validate(plan_obj)
        )
        return validated.model_dump()
    except Exception as exc:
        raise RuntimeError(
            f"Methodology re-implementation plan generation failed: {exc}"
        ) from exc
