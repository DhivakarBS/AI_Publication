"""Deterministic, evidence-based feasibility assessment.

Evaluates five axes strictly from supplied facts, claims, and comparison data:
- dataset_availability
- computational_requirements
- implementation_complexity
- evaluation_readiness
- supporting_research_evidence

Missing information is always marked ``unknown``, never ``unavailable``.
Python standard library only; no LLM or external API calls.
"""

import re
from typing import Any, Dict, List, Optional

_HIGH_COMPUTE_RE = re.compile(
    r"\b(?:a100|v100|tpu|cluster|clusters|multi[-_\s]gpu|distributed\s+gpu|high\s+computational\s+cost|computational\s+(?:burden|overhead)|large[-_\s]scale\s+(?:training|deep|reinforcement|learning|llm|pretraining))\b",
    re.IGNORECASE,
)
_IDEA_NO_DATASET_RE = re.compile(
    r"\b(?:without|no|unspecified|missing)\s+(?:a\s+)?(?:specified\s+)?dataset\b",
    re.IGNORECASE,
)
_IDEA_NO_METHOD_RE = re.compile(
    r"\b(?:without|no|unspecified|missing)\s+(?:a\s+)?(?:specified\s+)?(?:dataset\s+or\s+)?(?:method|algorithm|model|architecture)\b",
    re.IGNORECASE,
)
_LOW_COMPUTE_RE = re.compile(
    r"\b(?:raspberry\s+pi|jetson|edge\s+device|lightweight|cpu|mobile|low[-_\s]power)\b",
    re.IGNORECASE,
)
_STANDARD_DATASETS_RE = re.compile(r"^Standard benchmark dataset:", re.IGNORECASE)
_GENERIC_DATASET_PLATFORMS = {"kaggle", "huggingface", "hugging face", "github", "uci"}
_BASE_CAVEAT = (
    "Feasibility signals reflect only evidence present in the supplied corpus; "
    "missing details are marked unknown rather than unavailable."
)
_SCORE_MAP = {"high": 3, "medium": 2, "low": 1}


def _factor(status: str, summary: str, evidence: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {"status": status, "summary": summary, "evidence": evidence}


def _assess_datasets(facts_map: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    ev: List[Dict[str, Any]] = []
    standard_names: List[str] = []
    custom_names: List[str] = []
    for pid in sorted(facts_map.keys()):
        for ds in facts_map[pid].get("datasets") or []:
            if not isinstance(ds, dict):
                continue
            name = ds.get("name") or ""
            desc = ds.get("description") or ""
            if not name:
                continue
            if _STANDARD_DATASETS_RE.match(desc) and name.strip().lower() not in _GENERIC_DATASET_PLATFORMS:
                standard_names.append(name)
            else:
                custom_names.append(name)
            if ds.get("evidence"):
                ev.append({
                    "paper_id": pid,
                    "factor": "dataset_availability",
                    "evidence": ds["evidence"],
                    "page": ds.get("page"),
                    "section": ds.get("section") or "unknown",
                })
    if standard_names:
        return _factor(
            "high",
            f"Standard benchmark dataset(s) referenced: {', '.join(sorted(set(standard_names))[:5])}.",
            ev,
        )
    if custom_names:
        return _factor(
            "medium",
            f"Only custom/non-standard dataset description(s) found: {', '.join(sorted(set(custom_names))[:5])}; public access unknown.",
            ev,
        )
    return _factor("unknown", "No dataset availability information found in supplied evidence (marked unknown, not unavailable).", [])


def _assess_compute(
    facts_map: Dict[str, Dict[str, Any]],
    claims_map: Dict[str, Dict[str, List[Dict[str, Any]]]],
) -> Dict[str, Any]:
    ev: List[Dict[str, Any]] = []
    has_high_cost = False
    has_low_cost = False
    has_hw_mention = False

    for pid in sorted(facts_map.keys()):
        setup = facts_map[pid].get("experimental_setup") or {}
        for hw in setup.get("hardware") or []:
            if not isinstance(hw, dict):
                continue
            detail = f"{hw.get('name', '')} {hw.get('detail', '')} {hw.get('evidence', '')}"
            has_hw_mention = True
            if _HIGH_COMPUTE_RE.search(detail):
                has_high_cost = True
            if _LOW_COMPUTE_RE.search(detail):
                has_low_cost = True
            if hw.get("evidence"):
                ev.append({
                    "paper_id": pid,
                    "factor": "computational_requirements",
                    "evidence": hw["evidence"],
                    "page": hw.get("page"),
                    "section": hw.get("section") or "unknown",
                })

    for pid in sorted(claims_map.keys()):
        for lim in claims_map[pid].get("limitations") or []:
            if not isinstance(lim, dict):
                continue
            stmt = lim.get("statement") or ""
            if _HIGH_COMPUTE_RE.search(stmt):
                has_high_cost = True
                ev.append({
                    "paper_id": pid,
                    "factor": "computational_requirements",
                    "evidence": lim.get("evidence") or stmt,
                    "page": lim.get("page"),
                    "section": lim.get("section") or "unknown",
                })

    if has_high_cost and not has_low_cost:
        return _factor("low", "Evidence indicates high computational cost or heavy hardware requirements.", ev)
    if has_low_cost and not has_high_cost:
        return _factor("high", "Evidence indicates lightweight/edge-compatible hardware requirements.", ev)
    if has_hw_mention or (has_high_cost and has_low_cost):
        return _factor("medium", "Hardware requirements are mentioned with moderate or mixed compute indicators.", ev)
    return _factor("unknown", "No hardware or computational-cost details found (marked unknown, not unavailable).", [])


def _assess_complexity(facts_map: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    ev: List[Dict[str, Any]] = []
    sw_names: List[str] = []
    hp_count = 0
    alg_count = 0

    for pid in sorted(facts_map.keys()):
        facts = facts_map[pid]
        setup = facts.get("experimental_setup") or {}
        for sw in setup.get("software_and_frameworks") or []:
            if isinstance(sw, dict) and sw.get("name"):
                sw_names.append(sw["name"])
                if sw.get("evidence"):
                    ev.append({
                        "paper_id": pid,
                        "factor": "implementation_complexity",
                        "evidence": sw["evidence"],
                        "page": sw.get("page"),
                        "section": sw.get("section") or "unknown",
                    })
        for hp in setup.get("hyperparameters") or []:
            if isinstance(hp, dict) and hp.get("name"):
                hp_count += 1
        for alg in facts.get("algorithms") or []:
            if isinstance(alg, dict):
                alg_count += 1

    if not sw_names and hp_count == 0 and alg_count == 0:
        return _factor("unknown", "No framework, hyperparameter, or algorithm details found (marked unknown, not unavailable).", [])
    if sw_names and hp_count > 0:
        return _factor(
            "high",
            f"Frameworks ({', '.join(sorted(set(sw_names))[:4])}) and {hp_count} hyperparameter(s) documented.",
            ev,
        )
    if sw_names or hp_count > 0:
        return _factor(
            "medium",
            f"Partial implementation details present (frameworks: {len(set(sw_names))}, hyperparameters: {hp_count}).",
            ev,
        )
    return _factor(
        "low",
        f"{alg_count} algorithm(s) mentioned without disclosed frameworks or hyperparameters.",
        ev,
    )


def _assess_evaluation(facts_map: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    ev: List[Dict[str, Any]] = []
    confirmed_names: List[str] = []
    ambiguous_count = 0

    for pid in sorted(facts_map.keys()):
        for m in facts_map[pid].get("metrics_and_results") or []:
            if not isinstance(m, dict):
                continue
            if m.get("status") == "confirmed" and m.get("metric_name"):
                confirmed_names.append(m["metric_name"])
                if m.get("raw_text"):
                    ev.append({
                        "paper_id": pid,
                        "factor": "evaluation_readiness",
                        "evidence": m["raw_text"],
                        "page": m.get("page"),
                        "section": m.get("section") or "unknown",
                    })
            elif m.get("status") == "ambiguous":
                ambiguous_count += 1

    unique_confirmed = sorted(set(confirmed_names))
    if len(unique_confirmed) >= 2:
        return _factor(
            "high",
            f"Multiple confirmed evaluation metrics reported: {', '.join(unique_confirmed[:5])}.",
            ev,
        )
    if len(unique_confirmed) == 1:
        return _factor("medium", f"Single confirmed evaluation metric reported: {unique_confirmed[0]}.", ev)
    if ambiguous_count > 0:
        return _factor("low", f"Only {ambiguous_count} ambiguous/unconfirmed numerical result(s) found.", ev)
    return _factor("unknown", "No evaluation metrics found in supplied evidence (marked unknown, not unavailable).", [])


def _assess_supporting_evidence(
    claims_map: Dict[str, Dict[str, List[Dict[str, Any]]]],
    comp_map: Dict[str, Any],
) -> Dict[str, Any]:
    ev: List[Dict[str, Any]] = []
    papers_with_claims = set()
    for pid in sorted(claims_map.keys()):
        c_dict = claims_map[pid]
        for cat in ("contributions", "limitations", "future_work"):
            for item in c_dict.get(cat) or []:
                if isinstance(item, dict) and (item.get("evidence") or "").strip():
                    papers_with_claims.add(pid)
                    ev.append({
                        "paper_id": pid,
                        "factor": "supporting_research_evidence",
                        "evidence": item["evidence"],
                        "page": item.get("page"),
                        "section": item.get("section") or "unknown",
                    })
                    break

    recurring_count = len(comp_map.get("recurring_limitations") or []) + len(comp_map.get("recurring_future_work") or [])
    if len(papers_with_claims) >= 3 or (len(papers_with_claims) >= 2 and recurring_count > 0):
        return _factor(
            "high",
            f"Traceable evidence across {len(papers_with_claims)} paper(s) and {recurring_count} recurring theme(s).",
            ev,
        )
    if len(papers_with_claims) >= 2:
        return _factor("medium", f"Traceable evidence found in {len(papers_with_claims)} papers.", ev)
    if len(papers_with_claims) == 1:
        return _factor("low", "Traceable evidence available from only 1 paper.", ev)
    return _factor("unknown", "No traceable supporting claims found (marked unknown, not unavailable).", [])


def assess_feasibility(
    proposed_idea: str,
    papers_facts: Optional[Dict[str, Dict[str, Any]]] = None,
    papers_claims: Optional[Dict[str, Dict[str, List[Dict[str, Any]]]]] = None,
    comparison_result: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Assess deterministic feasibility signals for a proposed idea."""
    if not isinstance(proposed_idea, str):
        raise TypeError(f"Expected proposed_idea to be a str, got {type(proposed_idea).__name__}.")
    if papers_facts is not None and not isinstance(papers_facts, dict):
        raise TypeError(f"Expected papers_facts to be a dict or None, got {type(papers_facts).__name__}.")
    if papers_claims is not None and not isinstance(papers_claims, dict):
        raise TypeError(f"Expected papers_claims to be a dict or None, got {type(papers_claims).__name__}.")
    if comparison_result is not None and not isinstance(comparison_result, dict):
        raise TypeError(f"Expected comparison_result to be a dict or None, got {type(comparison_result).__name__}.")

    facts_map = {k: v for k, v in (papers_facts or {}).items() if isinstance(v, dict)}
    claims_map = {k: v for k, v in (papers_claims or {}).items() if isinstance(v, dict)}
    comp_map = comparison_result or {}

    if not proposed_idea.strip():
        empty_factor = _factor("unknown", "Proposed idea is empty; cannot evaluate feasibility.", [])
        factors = {
            name: dict(empty_factor)
            for name in (
                "dataset_availability",
                "computational_requirements",
                "implementation_complexity",
                "evaluation_readiness",
                "supporting_research_evidence",
            )
        }
        return {
            "factors": factors,
            "evidence": [],
            "unknowns": list(factors.keys()),
            "overall_feasibility": "inconclusive",
            "caveats": ["Proposed idea is empty.", _BASE_CAVEAT],
        }

    factors = {
        "dataset_availability": _assess_datasets(facts_map),
        "computational_requirements": _assess_compute(facts_map, claims_map),
        "implementation_complexity": _assess_complexity(facts_map),
        "evaluation_readiness": _assess_evaluation(facts_map),
        "supporting_research_evidence": _assess_supporting_evidence(claims_map, comp_map),
    }

    # Apply explicit constraints stated in proposed_idea so corpus facts do not mask them.
    idea_caveats: List[str] = []
    if _IDEA_NO_DATASET_RE.search(proposed_idea):
        factors["dataset_availability"] = _factor(
            "unknown",
            "Proposed idea does not specify a dataset (marked unknown, not unavailable).",
            [],
        )
        idea_caveats.append("Proposed idea omits a target dataset.")
    if _IDEA_NO_METHOD_RE.search(proposed_idea):
        factors["implementation_complexity"] = _factor(
            "unknown",
            "Proposed idea does not specify a method/model (marked unknown, not unavailable).",
            [],
        )
        idea_caveats.append("Proposed idea omits a specific method or model.")
    if _HIGH_COMPUTE_RE.search(proposed_idea):
        factors["computational_requirements"] = _factor(
            "low",
            "Proposed idea indicates high computational requirements (e.g., large-scale or distributed GPU clusters).",
            factors["computational_requirements"]["evidence"],
        )
        idea_caveats.append("Proposed idea implies substantial compute requirements.")

    evidence: List[Dict[str, Any]] = []
    unknowns: List[str] = []
    scores: List[int] = []

    for name, data in factors.items():
        evidence.extend(data["evidence"])
        if data["status"] == "unknown":
            unknowns.append(name)
        else:
            scores.append(_SCORE_MAP[data["status"]])

    if len(scores) < 2 or (_IDEA_NO_DATASET_RE.search(proposed_idea) and _IDEA_NO_METHOD_RE.search(proposed_idea)):
        overall = "inconclusive"
    else:
        avg = sum(scores) / len(scores)
        if avg >= 2.5 and factors["computational_requirements"]["status"] != "low":
            overall = "high"
        elif avg >= 1.75:
            overall = "medium"
        else:
            overall = "low"

    caveats = [_BASE_CAVEAT] + idea_caveats
    if unknowns:
        caveats.append(
            f"Unknown factor(s) not assumed unavailable: {', '.join(unknowns)}."
        )

    return {
        "factors": factors,
        "evidence": evidence,
        "unknowns": unknowns,
        "overall_feasibility": overall,
        "caveats": caveats,
    }
