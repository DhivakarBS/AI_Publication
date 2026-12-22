"""Lightweight Markdown report builder for Research Intelligence pipeline results.

Python standard library only. Preserves paper IDs, exact evidence snippets,
pages, and sections while clearly distinguishing observations from potential gaps.
"""

from typing import Any, Dict, List


def _fmt_stance_badge(item: Dict[str, Any]) -> str:
    stance = str(item.get("stance") or "mentions").strip().lower()
    if stance not in {"supports", "contrasts", "mentions"}:
        stance = "mentions"
    return f"[{stance}]"


def _fmt_provenance(item: Dict[str, Any]) -> str:
    pid = item.get("paper_id") or "unknown"
    page = item.get("page")
    page_str = f"p.{page}" if page is not None else "p.?"
    section = item.get("section") or "unknown"
    stance_badge = f" {_fmt_stance_badge(item)}" if item.get("stance") else ""
    return f"`{pid}` ({page_str}, {section}){stance_badge}"


def _md_cell(value: Any) -> str:
    return str(value if value is not None else "N/A").replace("|", "\\|").replace("\n", " ").strip() or "N/A"


def render_comparison_matrix(comparison_matrix: List[Dict[str, Any]]) -> List[str]:
    """Render an Elicit-style structured comparison matrix as Markdown table lines."""
    lines: List[str] = [
        "### Paper Comparison Matrix",
        "",
        "| Paper ID | Year | Method | Dataset | Metric | Limitation | Overlap Level |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    rows = [r for r in (comparison_matrix or []) if isinstance(r, dict)]
    if not rows:
        lines.append("| — | — | — | — | — | No comparison rows provided. | — |")
    else:
        for r in rows:
            lines.append(
                f"| `{_md_cell(r.get('paper_id'))}` "
                f"| {_md_cell(r.get('year'))} "
                f"| {_md_cell(r.get('method'))} "
                f"| {_md_cell(r.get('dataset'))} "
                f"| {_md_cell(r.get('metric'))} "
                f"| {_md_cell(r.get('limitation'))} "
                f"| {_md_cell(r.get('overlap_level'))} |"
            )
    lines.append("")
    return lines


def _render_themes(lines: List[str], heading: str, themes: List[Dict[str, Any]]) -> None:
    lines.append(f"### {heading}")
    if not themes:
        lines.append("- None detected in supplied evidence.")
        lines.append("")
        return
    for theme in themes:
        if not isinstance(theme, dict):
            continue
        status = theme.get("status") or "unknown"
        label = (
            "Candidate recurring theme (not a confirmed gap)"
            if theme.get("is_recurring")
            else "Single-paper observation"
        )
        papers = ", ".join(theme.get("supporting_papers") or []) or "none"
        lines.append(
            f"- **{theme.get('theme_id', 'THEME')}** [{status} — {label}] "
            f"(papers: {papers}, count: {theme.get('paper_count', 0)})"
        )
        rep = theme.get("representative_statement")
        if rep:
            lines.append(f"  - Representative: {rep}")
        for item in theme.get("items") or []:
            if isinstance(item, dict) and item.get("evidence"):
                lines.append(f"  - {_fmt_provenance(item)}: \"{item['evidence']}\"")
    lines.append("")


def build_research_report(pipeline_result: Dict[str, Any]) -> str:
    """Render a readable Markdown report from ``analyze_research()`` output."""
    if not isinstance(pipeline_result, dict):
        raise TypeError(
            f"Expected pipeline_result to be a dict, got {type(pipeline_result).__name__}."
        )

    lines: List[str] = ["# Research Intelligence Report", ""]

    # 1. Research Landscape
    papers = pipeline_result.get("papers_analyzed") or []
    paper_count = pipeline_result.get("paper_count", len(papers))
    proposed_idea = pipeline_result.get("proposed_idea")
    norm_claims = pipeline_result.get("normalized_claims") or {}

    lines.append("## 1. Research Landscape")
    lines.append(f"- **Papers analyzed:** {paper_count} ({', '.join(papers) if papers else 'none'})")
    if proposed_idea:
        lines.append(f"- **Proposed idea:** {proposed_idea}")
    if isinstance(norm_claims, dict) and norm_claims:
        for pid in sorted(norm_claims.keys()):
            c_dict = norm_claims.get(pid) if isinstance(norm_claims.get(pid), dict) else {}
            lines.append(
                f"  - `{pid}`: {len(c_dict.get('contributions') or [])} contribution(s), "
                f"{len(c_dict.get('limitations') or [])} limitation(s), "
                f"{len(c_dict.get('future_work') or [])} future-work item(s)"
            )
    lines.append("")

    # 2. Cross-Paper Limitation & Future-Work Themes
    comp = pipeline_result.get("comparison") if isinstance(pipeline_result.get("comparison"), dict) else {}
    lines.append("## 2. Cross-Paper Limitation & Future-Work Themes")
    _render_themes(lines, "Limitation Themes", comp.get("limitation_themes") or [])
    _render_themes(lines, "Future-Work Themes", comp.get("future_work_themes") or [])

    # 3. Potential Gaps with Supporting Evidence
    gaps_block = pipeline_result.get("research_gaps") if isinstance(pipeline_result.get("research_gaps"), dict) else {}
    gaps = gaps_block.get("gaps") or []
    lines.append("## 3. Potential Research Gaps (Candidate Signals)")
    if not gaps:
        lines.append("- No candidate research gaps identified from the supplied evidence.")
    else:
        for gap in gaps:
            if not isinstance(gap, dict):
                continue
            papers_str = ", ".join(gap.get("supporting_papers") or []) or "none"
            lines.append(
                f"- **{gap.get('gap_id', 'GAP')}** [`{gap.get('gap_type', 'unknown')}`, "
                f"confidence: `{gap.get('confidence', 'unknown')}`] — {gap.get('description', '')}"
            )
            lines.append(f"  - Supporting papers: {papers_str}")
            for ev in gap.get("evidence") or []:
                if isinstance(ev, dict) and ev.get("evidence"):
                    lines.append(f"  - Evidence {_fmt_provenance(ev)}: \"{ev['evidence']}\"")
            if gap.get("caveat"):
                lines.append(f"  - *Caveat:* {gap['caveat']}")
    lines.append("")

    # 4. Novelty Assessment (if available)
    novelty = pipeline_result.get("novelty")
    lines.append("## 4. Novelty Assessment")
    if not isinstance(novelty, dict):
        lines.append("- Not evaluated (no proposed idea provided).")
    else:
        lines.append(
            f"- **Status:** `{novelty.get('status', 'inconclusive')}` "
            f"(confidence: `{novelty.get('confidence', 'inconclusive')}`)"
        )
        sigs = novelty.get("similarity_signals") or {}
        if isinstance(sigs, dict) and sigs:
            lines.append(
                f"- **Overlap signals:** overall={sigs.get('overall_overlap_score', 0.0)}, "
                f"max_claim_similarity={sigs.get('max_claim_similarity', 0.0)}, "
                f"max_method_overlap_ratio={sigs.get('max_method_overlap_ratio', 0.0)}, "
                f"matched_themes={sigs.get('matched_theme_count', 0)}"
            )
        matches = novelty.get("matching_papers") or []
        if matches:
            lines.append("- **Matching papers:**")
            for mp in matches:
                if not isinstance(mp, dict):
                    continue
                algs = ", ".join(mp.get("matched_methods") or []) or "none"
                techs = ", ".join(mp.get("matched_techniques") or []) or "none"
                lines.append(
                    f"  - `{mp.get('paper_id', 'unknown')}`: claim_sim={mp.get('claim_similarity', 0.0)}, "
                    f"methods=[{algs}], techniques=[{techs}]"
                )
                ev = mp.get("evidence")
                if isinstance(ev, dict) and ev.get("evidence"):
                    lines.append(
                        f"    - Evidence (p.{ev.get('page') if ev.get('page') is not None else '?'}, "
                        f"{ev.get('section') or 'unknown'}): \"{ev['evidence']}\""
                    )
        dist = novelty.get("distinguishing_aspects") or []
        if dist:
            lines.append(f"- **Distinguishing terms:** {', '.join(dist[:12])}")
        for ind in novelty.get("potential_novelty_indicators") or []:
            lines.append(f"- **Indicator:** {ind}")
    lines.append("")

    # 5. Feasibility Assessment (if available)
    feas = pipeline_result.get("feasibility")
    lines.append("## 5. Feasibility Assessment")
    if not isinstance(feas, dict):
        lines.append("- Not evaluated (no proposed idea provided).")
    else:
        lines.append(f"- **Overall feasibility:** `{feas.get('overall_feasibility', 'inconclusive')}`")
        unknowns = feas.get("unknowns") or []
        lines.append(f"- **Unknown factors:** {', '.join(unknowns) if unknowns else 'none'}")
        factors = feas.get("factors") or {}
        if isinstance(factors, dict):
            for fname, fdata in factors.items():
                if not isinstance(fdata, dict):
                    continue
                lines.append(
                    f"  - **{fname}:** `{fdata.get('status', 'unknown')}` — {fdata.get('summary', '')}"
                )
    lines.append("")

    # 6. Caveats & Suggested Research Directions
    comparison_matrix = pipeline_result.get("comparison_matrix")
    if isinstance(comparison_matrix, list) and comparison_matrix:
        lines.extend(render_comparison_matrix(comparison_matrix))

    lines.append("## 6. Caveats & Suggested Research Directions")
    caveats: List[str] = []
    if comp.get("caveat"):
        caveats.append(comp["caveat"])
    if gaps_block.get("caveat"):
        caveats.append(gaps_block["caveat"])
    if isinstance(novelty, dict):
        caveats.extend(novelty.get("caveats") or [])
    if isinstance(feas, dict):
        caveats.extend(feas.get("caveats") or [])
    seen_caveats = set()
    unique_caveats = []
    for c in caveats:
        if isinstance(c, str) and c.strip() and c not in seen_caveats:
            seen_caveats.add(c)
            unique_caveats.append(c)
    if unique_caveats:
        for c in unique_caveats:
            lines.append(f"- *Caveat:* {c}")
    else:
        lines.append("- *Caveat:* Outputs are derived strictly from supplied deterministic evidence.")

    directions: List[str] = []
    if comp.get("recurring_limitations"):
        directions.append("Verify recurring limitation themes manually against full PDFs before treating them as open gaps.")
    if comp.get("recurring_future_work"):
        directions.append("Cross-check recurring future-work directions against newer external literature.")
    if isinstance(feas, dict) and feas.get("unknowns"):
        directions.append(f"Gather missing evidence for unknown feasibility factors: {', '.join(feas['unknowns'])}.")
    if isinstance(novelty, dict) and novelty.get("status") in {"low_overlap_in_corpus", "inconclusive"}:
        directions.append("Expand corpus coverage before drawing originality conclusions.")
    if not directions:
        directions.append("Expand the corpus with additional papers and full-text future-work/table extraction.")
    for d in directions:
        lines.append(f"- **Suggested direction:** {d}")
    lines.append("")

    return "\n".join(lines)
