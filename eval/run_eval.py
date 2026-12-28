"""Evaluate Reference Integrity systems on slice-stratified ground_truth.json (stdlib only)."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "gpt_explore") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "gpt_explore"))

from research_intelligence.reference_integrity import (  # noqa: E402
    ParsedReference,
    ReferenceCache,
    ReferenceCheckResult,
    verify_references,
)

DEFAULT_GROUND_TRUTH = REPO_ROOT / "eval" / "ground_truth.json"
DEFAULT_RESULTS_CSV = REPO_ROOT / "eval" / "results.csv"
CATEGORIES = ("FAKE", "MISMATCHED", "RETRACTED")


def _reason_to_predicted_label(res: ReferenceCheckResult) -> str:
    if res.verdict == "verified":
        return "REAL"
    if res.verdict == "unverified":
        return "UNVERIFIED"
    if res.reason == "retracted" or res.is_retracted:
        return "RETRACTED"
    if res.reason == "metadata_mismatch":
        return "MISMATCHED"
    return "FAKE"


def _compute_metrics(
    entries: list[dict[str, Any]],
    pred_labels: list[str],
) -> dict[str, Any]:
    gold_labels = [str(e.get("label") or "").upper() for e in entries]
    slices = [str(e.get("slice") or ("real_clean" if g == "REAL" else g.lower())) for e, g in zip(entries, gold_labels)]

    per_cat: dict[str, dict[str, float | int | None]] = {}
    for cat in CATEGORIES:
        support = sum(1 for g in gold_labels if g == cat)
        tp = sum(1 for g, p in zip(gold_labels, pred_labels) if g == cat and p == cat)
        fp = sum(1 for g, p in zip(gold_labels, pred_labels) if g != cat and p == cat)
        fn = sum(1 for g, p in zip(gold_labels, pred_labels) if g == cat and p != cat)
        if support == 0:
            per_cat[cat] = {"support": 0, "precision": None, "recall": None, "f1": None}
            continue
        prec = tp / float(tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / float(tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        per_cat[cat] = {
            "support": support,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
        }

    # Slice-level REAL false-positive & abstention metrics.
    rc_total = sum(1 for s in slices if s == "real_clean")
    rc_fp = sum(1 for s, p in zip(slices, pred_labels) if s == "real_clean" and p in CATEGORIES)
    rh_total = sum(1 for s in slices if s == "real_hard")
    rh_fp = sum(1 for s, p in zip(slices, pred_labels) if s == "real_hard" and p in CATEGORIES)
    rh_unverified = sum(1 for s, p in zip(slices, pred_labels) if s == "real_hard" and p == "UNVERIFIED")

    return {
        "per_category": per_cat,
        "real_clean_total": rc_total,
        "fpr_real_clean": round(rc_fp / float(rc_total), 4) if rc_total > 0 else None,
        "real_hard_total": rh_total,
        "fpr_real_hard": round(rh_fp / float(rh_total), 4) if rh_total > 0 else None,
        "unverified_rate_real_hard": round(rh_unverified / float(rh_total), 4) if rh_total > 0 else None,
    }


def _run_system_b(entries: list[dict[str, Any]], use_cache: bool) -> tuple[list[str], list[ReferenceCheckResult], float]:
    refs = [
        ParsedReference(
            ref_id=e["id"],
            raw_text=e.get("raw_text") or e.get("title") or e["id"],
            doi=e.get("doi") or "",
            title=e.get("title") or "",
            authors=list(e.get("authors") or []),
            year=e.get("year"),
        )
        for e in entries
    ]
    cache = ReferenceCache() if use_cache else None
    t0 = time.perf_counter()
    verdicts = verify_references(refs, cache=cache, use_cache=use_cache)
    elapsed = round(time.perf_counter() - t0, 3)
    preds = [_reason_to_predicted_label(v) for v in verdicts]
    return preds, verdicts, elapsed


def _run_plain_gemini_once(entries: list[dict[str, Any]]) -> list[str]:
    from pydantic import BaseModel, ConfigDict, Field
    from research_intelligence.llm_client import get_llm

    class _ItemPred(BaseModel):
        model_config = ConfigDict(extra="forbid")
        id: str
        label: str = Field(..., description="One of REAL, FAKE, MISMATCHED, or RETRACTED.")

    class _BatchPred(BaseModel):
        model_config = ConfigDict(extra="forbid")
        predictions: list[_ItemPred]

    lines = [f"{e['id']}: {e.get('raw_text') or e.get('title')}" for e in entries]
    prompt = (
        "Which references are fabricated or retracted? "
        "For every reference ID below, classify it strictly as REAL, FAKE, MISMATCHED, or RETRACTED.\n\n"
        + "\n".join(lines)
    )
    llm = get_llm(provider="gemini", temperature=0.0).with_structured_output(_BatchPred)
    res = llm.invoke(prompt)
    pred_map = {
        p.id.strip(): p.label.strip().upper()
        for p in (res.predictions if isinstance(res, _BatchPred) else [])
    }
    return [
        pred_map.get(e["id"], "UNVERIFIED")
        if pred_map.get(e["id"]) in {"REAL", "FAKE", "MISMATCHED", "RETRACTED"}
        else "UNVERIFIED"
        for e in entries
    ]


def _run_system_a(entries: list[dict[str, Any]], runs: int = 3) -> tuple[list[str], float, int, float]:
    t0 = time.perf_counter()
    all_runs: list[list[str]] = []
    for _ in range(runs):
        all_runs.append(_run_plain_gemini_once(entries))
    elapsed = round(time.perf_counter() - t0, 3)

    consensus: list[str] = []
    unanimous = 0
    for idx in range(len(entries)):
        votes = [r[idx] for r in all_runs]
        if len(set(votes)) == 1:
            unanimous += 1
        consensus.append(max(set(votes), key=votes.count))
    consistency = round(unanimous / float(len(entries)), 4) if entries else 0.0
    return consensus, elapsed, runs, consistency


def _run_system_c(
    verdicts: list[ReferenceCheckResult],
    det_elapsed: float,
) -> tuple[list[str], float, int]:
    from pydantic import BaseModel, ConfigDict, Field
    from research_intelligence.llm_client import get_llm

    class _Explanation(BaseModel):
        model_config = ConfigDict(extra="forbid")
        summary: str = Field(..., description="Brief objective summary of reference audit findings.")

    t0 = time.perf_counter()
    compact = [
        {"id": v.ref_id, "verdict": v.verdict, "reason": v.reason, "retracted": v.is_retracted}
        for v in verdicts
    ]
    llm = get_llm(provider="gemini", temperature=0.0).with_structured_output(_Explanation)
    llm.invoke(
        "Summarize these verified reference-check results objectively in 2-3 sentences:\n"
        + json.dumps(compact, ensure_ascii=False)
    )
    elapsed = round(det_elapsed + (time.perf_counter() - t0), 3)
    return [_reason_to_predicted_label(v) for v in verdicts], elapsed, 1


def _fmt_metric(val: float | None) -> str:
    return "N/A" if val is None else f"{val:.3f}"


def _write_results_csv(rows: list[dict[str, Any]], csv_path: Path) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "system",
        "fake_p", "fake_r", "fake_f1",
        "mismatched_p", "mismatched_r", "mismatched_f1",
        "retracted_p", "retracted_r", "retracted_f1",
        "fpr_real_clean", "fpr_real_hard", "unverified_rate_real_hard",
        "consistency_3run", "runtime_sec", "gemini_calls",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _print_markdown_table(rows: list[dict[str, Any]]) -> None:
    print(
        "\n| System | FAKE (P/R/F1) | MISMATCHED (P/R/F1) | RETRACTED (P/R/F1) "
        "| FPR (real_clean) | FPR (real_hard) | Unverified (real_hard) "
        "| 3-Run Cons. | Runtime (s) | Gemini Calls |"
    )
    print("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for r in rows:
        print(
            f"| {r['system']} "
            f"| {r['fake_p']}/{r['fake_r']}/{r['fake_f1']} "
            f"| {r['mismatched_p']}/{r['mismatched_r']}/{r['mismatched_f1']} "
            f"| {r['retracted_p']}/{r['retracted_r']}/{r['retracted_f1']} "
            f"| {r['fpr_real_clean']} | {r['fpr_real_hard']} | {r['unverified_rate_real_hard']} "
            f"| {r['consistency_3run']} | {r['runtime_sec']} | {r['gemini_calls']} |"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run slice-stratified Reference Integrity evaluation.")
    parser.add_argument("--ground-truth", type=Path, default=DEFAULT_GROUND_TRUTH)
    parser.add_argument("--results-csv", type=Path, default=DEFAULT_RESULTS_CSV)
    parser.add_argument("--no-cache", action="store_true", help="Bypass reference_cache during evaluation.")
    parser.add_argument(
        "--with-gemini-baseline",
        action="store_true",
        help="Also run System A (Plain Gemini x3) and System C (Deterministic + Gemini summary).",
    )
    args = parser.parse_args(argv)

    if not args.ground_truth.is_file():
        raise FileNotFoundError(
            f"Ground-truth file not found at {args.ground_truth}. Run eval/build_testset.py first."
        )

    payload = json.loads(args.ground_truth.read_text(encoding="utf-8-sig"))
    entries = list(payload.get("entries") or [])
    print(f"[info] Loaded {len(entries)} entries from {args.ground_truth}")
    print(f"       Labels: {payload.get('counts')}")
    print(f"       Slices: {payload.get('slice_counts')}")

    rows: list[dict[str, Any]] = []

    def _pack(name: str, metrics: dict[str, Any], runtime: float, gemini_calls: int, consistency: str) -> dict[str, Any]:
        pc = metrics["per_category"]
        return {
            "system": name,
            "fake_p": _fmt_metric(pc["FAKE"]["precision"]),
            "fake_r": _fmt_metric(pc["FAKE"]["recall"]),
            "fake_f1": _fmt_metric(pc["FAKE"]["f1"]),
            "mismatched_p": _fmt_metric(pc["MISMATCHED"]["precision"]),
            "mismatched_r": _fmt_metric(pc["MISMATCHED"]["recall"]),
            "mismatched_f1": _fmt_metric(pc["MISMATCHED"]["f1"]),
            "retracted_p": _fmt_metric(pc["RETRACTED"]["precision"]),
            "retracted_r": _fmt_metric(pc["RETRACTED"]["recall"]),
            "retracted_f1": _fmt_metric(pc["RETRACTED"]["f1"]),
            "fpr_real_clean": _fmt_metric(metrics["fpr_real_clean"]),
            "fpr_real_hard": _fmt_metric(metrics["fpr_real_hard"]),
            "unverified_rate_real_hard": _fmt_metric(metrics["unverified_rate_real_hard"]),
            "consistency_3run": consistency,
            "runtime_sec": runtime,
            "gemini_calls": gemini_calls,
        }

    # System B: Deterministic checker (0 Gemini calls)
    b_preds, b_verdicts, b_elapsed = _run_system_b(entries, use_cache=not args.no_cache)
    b_metrics = _compute_metrics(entries, b_preds)
    rows.append(_pack("B: Deterministic", b_metrics, b_elapsed, 0, "1.000"))

    if args.with_gemini_baseline:
        a_preds, a_elapsed, a_calls, a_consistency = _run_system_a(entries, runs=3)
        a_metrics = _compute_metrics(entries, a_preds)
        rows.append(_pack("A: Plain Gemini (x3)", a_metrics, a_elapsed, a_calls, f"{a_consistency:.3f}"))

        c_preds, c_elapsed, c_calls = _run_system_c(b_verdicts, b_elapsed)
        c_metrics = _compute_metrics(entries, c_preds)
        rows.append(_pack("C: Full Agent", c_metrics, c_elapsed, c_calls, "1.000"))

    _write_results_csv(rows, args.results_csv)
    _print_markdown_table(rows)
    print(f"\n[ok] Saved measured evaluation results to {args.results_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
