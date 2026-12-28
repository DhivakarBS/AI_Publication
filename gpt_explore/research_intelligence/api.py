"""Thin FastAPI wrapper for the LLM-backed Novelty, Feasibility, Gaps & PDF Highlighting pipeline."""

from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import threading
import time
from typing import Any

from fastapi import FastAPI, File, Form, Header, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, RedirectResponse
from pydantic import BaseModel, Field
import pymupdf as fitz
from starlette.concurrency import run_in_threadpool

from .execution_plan import (
    build_deterministic_execution_plan,
    build_reimplementation_cache_key,
    generate_reimplementation_plan_llm,
)
from .live_runner import (
    BASE_DIR,
    REPORTS_DIR,
    build_assessment_cache_key,
    resolve_collection_name,
    run_assessment,
    warmup_retrieval_models,
)
from .pdf_highlighter import extract_highlights_from_assessment, highlight_pdf_evidence
from .reference_integrity.router import (
    audit_pdf_with_assessment,
    router as reference_integrity_router,
)

DATA_DIR = BASE_DIR / "data"
DATASET_PAPERS_DIR = BASE_DIR / "dataset" / "papers"
HIGHLIGHTED_DIR = REPORTS_DIR / "highlighted"
REIMPL_CACHE_DIR = REPORTS_DIR / "reimplementation_cache"

@asynccontextmanager
async def _lifespan(_app: FastAPI):
    """Warm up embedding and cross-encoder singletons once at startup."""
    if os.getenv("RI_WARMUP_MODELS", "1").strip() != "0":
        t0 = time.perf_counter()
        try:
            status = await run_in_threadpool(warmup_retrieval_models)
            print(
                f"[info] Model warmup finished in {time.perf_counter() - t0:.2f}s "
                f"(embedding={status.get('embedding_loaded')}, reranker={status.get('reranker_loaded')})."
            )
        except Exception as exc:
            print(f"[warn] Model warmup failed ({exc}); models will load lazily on first request.")
    yield


app = FastAPI(
    title="Research Intelligence API",
    description="LLM-backed Novelty, Feasibility & Research Gap assessment with PDF evidence highlighting.",
    version="2.0.0",
    lifespan=_lifespan,
)
app.include_router(reference_integrity_router)

_PROGRESS_STAGES: tuple[tuple[str, str], ...] = (
    ("extract_facts", "Extracting PDF facts & sections"),
    ("retrieval", "Retrieving & reranking evidence (ChromaDB + OpenAlex)"),
    ("llm_assessment", "Evaluating Novelty, Feasibility & Research Gaps"),
    ("claim_traceability", "Verifying U# ↔ P# claim provenance"),
    ("reference_integrity", "Auditing Reference Integrity (0 LLM calls)"),
    ("execution_plan", "Building Execution Plan (0 LLM calls)"),
)
_PROGRESS_TTL_SECONDS = 600.0
_PROGRESS_LOCK = threading.Lock()
ASSESS_PROGRESS: dict[str, dict[str, Any]] = {}


def _prune_old_progress(now: float) -> None:
    stale = [
        rid for rid, rec in ASSESS_PROGRESS.items()
        if (now - float(rec.get("_ts", 0.0))) > _PROGRESS_TTL_SECONDS
    ]
    for rid in stale:
        ASSESS_PROGRESS.pop(rid, None)


def _init_progress(request_id: str | None) -> str | None:
    rid = (request_id or "").strip()
    if not rid:
        return None
    now = time.time()
    iso = datetime.fromtimestamp(now, tz=timezone.utc).isoformat()
    with _PROGRESS_LOCK:
        _prune_old_progress(now)
        ASSESS_PROGRESS[rid] = {
            "request_id": rid,
            "current_stage": _PROGRESS_STAGES[0][0],
            "stages": [
                {"key": key, "label": label, "status": "pending"}
                for key, label in _PROGRESS_STAGES
            ],
            "updated_at": iso,
            "_ts": now,
        }
    return rid


def _update_progress(request_id: str | None, stage_key: str, status: str) -> None:
    if not request_id:
        return
    now = time.time()
    iso = datetime.fromtimestamp(now, tz=timezone.utc).isoformat()
    with _PROGRESS_LOCK:
        rec = ASSESS_PROGRESS.get(request_id)
        if rec is None:
            return
        for st in rec["stages"]:
            if st["key"] == stage_key:
                st["status"] = status
                break
        if status == "running":
            rec["current_stage"] = stage_key
        rec["updated_at"] = iso
        rec["_ts"] = now


def _mark_current_progress_error(request_id: str | None) -> None:
    if not request_id:
        return
    now = time.time()
    iso = datetime.fromtimestamp(now, tz=timezone.utc).isoformat()
    with _PROGRESS_LOCK:
        rec = ASSESS_PROGRESS.get(request_id)
        if rec is None:
            return
        target = rec.get("current_stage") or "llm_assessment"
        for st in rec["stages"]:
            if st["key"] == target:
                st["status"] = "error"
                break
        rec["updated_at"] = iso
        rec["_ts"] = now


def _mark_all_progress_done(request_id: str | None) -> None:
    if not request_id:
        return
    now = time.time()
    iso = datetime.fromtimestamp(now, tz=timezone.utc).isoformat()
    with _PROGRESS_LOCK:
        rec = ASSESS_PROGRESS.get(request_id)
        if rec is None:
            return
        for st in rec["stages"]:
            st["status"] = "done"
        rec["current_stage"] = _PROGRESS_STAGES[-1][0]
        rec["updated_at"] = iso
        rec["_ts"] = now


@app.get("/assess-progress/{request_id}")
def get_assess_progress(request_id: str) -> dict[str, Any]:
    """Return live stage-by-stage progress for an in-flight or completed assessment."""
    rid = (request_id or "").strip()
    now = time.time()
    with _PROGRESS_LOCK:
        _prune_old_progress(now)
        rec = ASSESS_PROGRESS.get(rid)
        if rec is None:
            return {
                "request_id": rid,
                "current_stage": "",
                "stages": [
                    {"key": key, "label": label, "status": "pending"}
                    for key, label in _PROGRESS_STAGES
                ],
                "updated_at": datetime.fromtimestamp(now, tz=timezone.utc).isoformat(),
            }
        return {
            "request_id": rec["request_id"],
            "current_stage": rec["current_stage"],
            "stages": [dict(s) for s in rec["stages"]],
            "updated_at": rec["updated_at"],
        }


class AssessRequest(BaseModel):
    idea: str = Field(..., description="Proposed research idea text.")
    top_k: int = Field(default=15, ge=1, le=50, description="Number of diversified evidence items to keep.")
    max_per_paper: int = Field(default=2, ge=1, le=10, description="Maximum evidence chunks retained per paper.")
    provider: str | None = Field(
        default=None,
        description="Optional LLM provider override ('gemini', 'groq', or 'ollama').",
    )
    use_openalex: bool = Field(
        default=True,
        description="Whether to supplement ChromaDB chunks with recent OpenAlex papers.",
    )
    paper_id: str | None = Field(
        default=None,
        description="Optional discovered paper identifier for deterministic cache keying.",
    )
    force_refresh: bool = Field(
        default=False,
        description="Bypass assessment cache and re-run the full pipeline.",
    )
    request_id: str | None = Field(
        default=None,
        description="Optional progress tracking request ID.",
    )


class ReimplementRequest(BaseModel):
    assessment: dict[str, Any] | None = Field(
        default=None,
        description="Full assessment JSON object from /assess or /assess-pdf.",
    )
    report_id: str | None = Field(
        default=None,
        description="Optional saved report ID to load from storage/reports/.",
    )
    provider: str | None = Field(
        default=None,
        description="Optional LLM provider override ('gemini', 'groq', or 'ollama').",
    )
    force_refresh: bool = Field(
        default=False,
        description="Bypass re-implementation cache and invoke the LLM again.",
    )


def _get_cache_dir() -> Path:
    return REPORTS_DIR / "cache"


def _load_cached_assessment(cache_key: str) -> dict[str, Any] | None:
    path = _get_cache_dir() / f"{cache_key}.json"
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        if isinstance(data, dict):
            return data
    except Exception:
        return None
    return None


def _persist_assessment(result: dict[str, Any], cache_key: str) -> str | None:
    """Save timestamped report JSON and deterministic cache entry under REPORTS_DIR."""
    report_id: str | None = None
    try:
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        report_id = f"ri_assessment_{stamp}"
        report_path = REPORTS_DIR / f"{report_id}.json"
        counter = 1
        while report_path.exists():
            report_id = f"ri_assessment_{stamp}_{counter}"
            report_path = REPORTS_DIR / f"{report_id}.json"
            counter += 1
        result["report_id"] = report_id
        report_path.write_text(
            json.dumps(result, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
    except Exception:
        report_id = None

    try:
        cache_dir = _get_cache_dir()
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_payload = dict(result)
        cache_payload.pop("cached", None)
        (cache_dir / f"{cache_key}.json").write_text(
            json.dumps(cache_payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
    except Exception:
        pass

    return report_id


def _sanitize_identifier(value: str) -> str:
    cleaned = (value or "").strip()
    if not cleaned or not re.match(r"^[A-Za-z0-9._-]+$", cleaned):
        raise HTTPException(status_code=400, detail=f"Invalid identifier: {value!r}")
    return cleaned


def _find_source_pdf(paper_id: str) -> Path | None:
    """Locate a source PDF matching ``paper_id`` under data/ or dataset/papers/."""
    search_dirs = [DATA_DIR, DATA_DIR / "papers", DATASET_PAPERS_DIR]
    for directory in search_dirs:
        if not directory.is_dir():
            continue
        exact = directory / f"{paper_id}.pdf"
        if exact.is_file():
            return exact
        # Match files prefixed with paper_id (e.g., PAPER_001_Title.pdf).
        for candidate in sorted(directory.glob(f"{paper_id}_*.pdf")):
            if candidate.is_file():
                return candidate
    return None


def _load_report(
    report_id: str | None = None,
    paper_id: str | None = None,
) -> tuple[str, Path, dict[str, Any]]:
    """Load the specified, matching, or latest ``ri_assessment_*.json`` report from storage/reports/."""
    if not REPORTS_DIR.is_dir():
        raise HTTPException(status_code=404, detail="No assessment reports directory found.")

    if report_id:
        safe_id = _sanitize_identifier(report_id)
        candidates = [
            REPORTS_DIR / f"{safe_id}.json",
            REPORTS_DIR / f"ri_assessment_{safe_id}.json",
        ]
        for path in candidates:
            if path.is_file():
                return path.stem, path, json.loads(path.read_text(encoding="utf-8-sig"))
        raise HTTPException(status_code=404, detail=f"Report not found: {report_id}")

    json_reports = sorted(REPORTS_DIR.glob("ri_assessment_*.json"))
    if not json_reports:
        raise HTTPException(status_code=404, detail="No assessment reports found in storage/reports/.")

    if paper_id:
        # Prefer the most recent report that actually contains highlights/evidence for paper_id.
        for path in reversed(json_reports):
            data = json.loads(path.read_text(encoding="utf-8-sig"))
            if extract_highlights_from_assessment(data, paper_id):
                return path.stem, path, data

    latest = json_reports[-1]
    return latest.stem, latest, json.loads(latest.read_text(encoding="utf-8-sig"))


def _pdf_has_annotations(pdf_path: Path) -> bool:
    """Return True if ``pdf_path`` exists and contains at least one PDF annotation."""
    if not pdf_path.is_file():
        return False
    try:
        with fitz.open(str(pdf_path)) as doc:
            return any(bool(list(page.annots() or [])) for page in doc)
    except Exception:
        return False


@app.get("/", include_in_schema=False)
def root() -> RedirectResponse:
    """Redirect root URL directly to Swagger UI."""
    return RedirectResponse(url="/docs")


@app.get("/health")
def health() -> dict[str, str]:
    """Return service health, active ChromaDB collection, and default LLM provider."""
    return {
        "status": "ok",
        "active_collection": resolve_collection_name(),
        "default_provider": os.getenv("LLM_PROVIDER", "gemini"),
    }


@app.post("/assess")
def assess(
    request: AssessRequest,
    request_id_query: str | None = Query(default=None, alias="request_id"),
    x_assessment_request_id: str | None = Header(default=None, alias="X-Assessment-Request-Id"),
) -> dict[str, Any]:
    """Run hybrid retrieval + LLM assessment with deterministic file-based caching."""
    idea = request.idea.strip()
    if not idea:
        raise HTTPException(
            status_code=400,
            detail="Field 'idea' must be a non-empty string.",
        )

    rid = _init_progress(x_assessment_request_id or request.request_id or request_id_query)
    active_collection = resolve_collection_name()
    cache_key = build_assessment_cache_key(
        mode="abstract_only",
        idea=idea,
        provider=request.provider,
        collection=active_collection,
        use_openalex=request.use_openalex,
        paper_id=request.paper_id,
    )
    if not request.force_refresh:
        cached = _load_cached_assessment(cache_key)
        if cached is not None:
            cached["cached"] = True
            if "execution_plan" not in cached:
                cached["execution_plan"] = build_deterministic_execution_plan(cached)
            _mark_all_progress_done(rid)
            return cached

    try:
        result = run_assessment(
            idea=idea,
            top_k=request.top_k,
            provider=request.provider,
            use_openalex=request.use_openalex,
            max_per_paper=request.max_per_paper,
            paper_id=request.paper_id,
            progress_callback=(lambda stage, status: _update_progress(rid, stage, status)) if rid else None,
        )
    except Exception as exc:
        _mark_current_progress_error(rid)
        raise HTTPException(
            status_code=502,
            detail=f"Assessment provider error: {exc}",
        ) from exc

    _update_progress(rid, "reference_integrity", "done")
    _update_progress(rid, "execution_plan", "running")
    result["execution_plan"] = build_deterministic_execution_plan(result)
    _update_progress(rid, "execution_plan", "done")
    _persist_assessment(result, cache_key)
    result["cached"] = False
    return result


@app.post("/assess-pdf")
async def assess_pdf(
    file: UploadFile = File(..., description="Research paper PDF file."),
    idea: str = Form(..., description="Proposed research idea or paper summary text."),
    top_k: int = Form(15, ge=1, le=50, description="Number of diversified evidence items to keep."),
    max_per_paper: int = Form(2, ge=1, le=10, description="Maximum evidence chunks retained per paper."),
    provider: str | None = Form(None, description="Optional LLM provider override ('gemini', 'groq', or 'ollama')."),
    use_openalex: bool = Form(True, description="Whether to supplement ChromaDB chunks with recent OpenAlex papers."),
    paper_id: str | None = Form(None, description="Optional discovered paper identifier."),
    force_refresh: bool = Form(False, description="Bypass assessment cache and re-run the full pipeline."),
    request_id: str | None = Form(None, description="Optional progress tracking request ID."),
    request_id_query: str | None = Query(default=None, alias="request_id"),
    x_assessment_request_id: str | None = Header(default=None, alias="X-Assessment-Request-Id"),
) -> dict[str, Any]:
    """Run assessment using an uploaded PDF's cached facts with SHA-256 assessment caching."""
    cleaned_idea = (idea or "").strip()
    if not cleaned_idea:
        raise HTTPException(
            status_code=400,
            detail="Field 'idea' must be a non-empty string.",
        )

    filename = (file.filename or "").strip()
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=400,
            detail="Uploaded file must be a PDF (.pdf).",
        )

    rid = _init_progress(x_assessment_request_id or request_id or request_id_query)
    content = await file.read()
    pdf_sha256 = hashlib.sha256(content).hexdigest()
    active_collection = resolve_collection_name()
    cache_key = build_assessment_cache_key(
        mode="full_pdf",
        idea=cleaned_idea,
        provider=provider,
        collection=active_collection,
        use_openalex=use_openalex,
        pdf_sha256=pdf_sha256,
        paper_id=paper_id,
    )
    if not force_refresh:
        cached = await run_in_threadpool(_load_cached_assessment, cache_key)
        if cached is not None:
            cached["cached"] = True
            # Preserve existing v9 cache compatibility: attach reference_integrity lazily without invalidating.
            if "reference_integrity" not in cached:
                _update_progress(rid, "reference_integrity", "running")

                def _run_cached_ref_audit() -> None:
                    tmp_ref_path: Path | None = None
                    try:
                        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
                            tmp_file.write(content)
                            tmp_ref_path = Path(tmp_file.name)
                        ref_report = audit_pdf_with_assessment(tmp_ref_path, cached, use_cache=True)
                        cached["reference_integrity"] = ref_report.model_dump()
                    except Exception as exc:
                        print(f"[warn] Reference integrity check skipped on cached PDF ({exc}).")
                    finally:
                        if tmp_ref_path is not None and tmp_ref_path.exists():
                            try:
                                tmp_ref_path.unlink()
                            except OSError:
                                pass

                await run_in_threadpool(_run_cached_ref_audit)
            if "execution_plan" not in cached:
                cached["execution_plan"] = build_deterministic_execution_plan(cached)
            _mark_all_progress_done(rid)
            return cached

    t_total = time.perf_counter()
    stage_t0: dict[str, float] = {}

    def _stage_event(stage: str, status: str) -> None:
        if status == "running":
            stage_t0[stage] = time.perf_counter()
        elif status in ("done", "error") and stage in stage_t0:
            elapsed = time.perf_counter() - stage_t0.pop(stage)
            print(f"[timing] assess_pdf::{stage}: {elapsed:.2f}s ({status})")
        _update_progress(rid, stage, status)

    def _run_full_pdf_pipeline() -> dict[str, Any]:
        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
                tmp_file.write(content)
                tmp_path = Path(tmp_file.name)

            res = run_assessment(
                idea=cleaned_idea,
                top_k=top_k,
                provider=provider,
                use_openalex=use_openalex,
                max_per_paper=max_per_paper,
                pdf_path=str(tmp_path),
                paper_id=paper_id,
                progress_callback=_stage_event,
            )
            _stage_event("reference_integrity", "running")
            try:
                ref_report = audit_pdf_with_assessment(tmp_path, res, use_cache=True)
                res["reference_integrity"] = ref_report.model_dump()
                _stage_event("reference_integrity", "done")
            except Exception as exc:
                print(f"[warn] Reference integrity check skipped ({exc}).")
                _stage_event("reference_integrity", "error")
            _stage_event("execution_plan", "running")
            res["execution_plan"] = build_deterministic_execution_plan(res)
            _stage_event("execution_plan", "done")
            print(f"[timing] assess_pdf::total: {time.perf_counter() - t_total:.2f}s")
            return res
        finally:
            if tmp_path is not None and tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass

    try:
        # Offload blocking PDF/retrieval/LLM pipeline so GET /assess-progress/{id} stays responsive.
        result = await run_in_threadpool(_run_full_pdf_pipeline)
    except Exception as exc:
        _mark_current_progress_error(rid)
        print(f"[timing] assess_pdf::total: {time.perf_counter() - t_total:.2f}s (failed)")
        raise HTTPException(
            status_code=502,
            detail=f"PDF assessment provider error: {exc}",
        ) from exc

    await run_in_threadpool(_persist_assessment, result, cache_key)
    result["cached"] = False
    return result


@app.post("/execution-plan/reimplement")
def reimplement_execution_plan(request: ReimplementRequest) -> dict[str, Any]:
    """Generate (or return cached) 1-LLM-call Methodology Re-Implementation Blueprint."""
    assessment: dict[str, Any] | None = None
    effective_report_id: str | None = (request.report_id or "").strip() or None

    if isinstance(request.assessment, dict) and request.assessment:
        assessment = request.assessment
        if not effective_report_id and assessment.get("report_id"):
            effective_report_id = str(assessment.get("report_id")).strip() or None
    elif effective_report_id:
        resolved_id, _path, loaded = _load_report(report_id=effective_report_id)
        assessment = loaded
        effective_report_id = resolved_id
    else:
        raise HTTPException(
            status_code=400,
            detail="Provide either a non-empty 'assessment' object or a valid 'report_id'.",
        )

    provider_label = (request.provider or os.getenv("LLM_PROVIDER") or "gemini").strip().lower()
    cache_key = build_reimplementation_cache_key(
        assessment,
        report_id=effective_report_id,
        provider=provider_label,
    )
    cache_path = REIMPL_CACHE_DIR / f"{cache_key}.json"

    if not request.force_refresh and cache_path.is_file():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8-sig"))
            if isinstance(cached, dict) and isinstance(cached.get("plan"), dict):
                return {
                    "plan": cached["plan"],
                    "cached": True,
                    "cache_key": cache_key,
                    "report_id": effective_report_id,
                    "provider": cached.get("provider") or provider_label,
                }
        except Exception:
            pass

    try:
        plan = generate_reimplementation_plan_llm(assessment, provider=request.provider)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    result_payload = {
        "plan": plan,
        "cached": False,
        "cache_key": cache_key,
        "report_id": effective_report_id,
        "provider": provider_label,
    }
    try:
        REIMPL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(
            json.dumps({**result_payload, "cached": False}, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
    except Exception:
        pass

    return result_payload


@app.get("/assessments")
def list_assessments() -> dict[str, Any]:
    """List saved assessment reports sorted newest-first with lightweight metadata."""
    if not REPORTS_DIR.is_dir():
        return {"total": 0, "assessments": []}

    items: list[dict[str, Any]] = []
    for path in sorted(REPORTS_DIR.glob("ri_assessment_*.json"), reverse=True):
        if not path.is_file():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8-sig"))
        except Exception:
            continue
        if not isinstance(data, dict):
            continue
        novelty = data.get("novelty_assessment") or {}
        feasibility = data.get("feasibility_assessment") or {}
        created_at = datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc).isoformat()
        mode = (
            data.get("assessment_mode")
            or ("full_pdf" if data.get("paper_facts") is not None else "abstract_only")
        )
        items.append(
            {
                "report_id": data.get("report_id") or path.stem,
                "created_at": created_at,
                "title_or_idea": str(data.get("idea") or "").strip(),
                "assessment_mode": mode,
                "novelty_score": novelty.get("novelty_score"),
                "feasibility_score": feasibility.get("feasibility_score"),
                "provider": data.get("provider"),
            }
        )
    return {"total": len(items), "assessments": items}


@app.get("/assessments/{report_id}")
def get_assessment(report_id: str) -> dict[str, Any]:
    """Return the full saved assessment JSON for ``report_id``."""
    safe_id = _sanitize_identifier(report_id)
    if ".." in safe_id:
        raise HTTPException(status_code=400, detail=f"Invalid identifier: {report_id!r}")
    if not REPORTS_DIR.is_dir():
        raise HTTPException(status_code=404, detail=f"Report not found: {safe_id}")

    candidates = [
        REPORTS_DIR / f"{safe_id}.json",
        REPORTS_DIR / f"ri_assessment_{safe_id}.json",
    ]
    for path in candidates:
        if path.is_file():
            try:
                data = json.loads(path.read_text(encoding="utf-8-sig"))
            except Exception as exc:
                raise HTTPException(
                    status_code=500,
                    detail=f"Failed to read report {safe_id}: {exc}",
                ) from exc
            if isinstance(data, dict):
                data.setdefault("report_id", path.stem)
                return data
    raise HTTPException(status_code=404, detail=f"Report not found: {safe_id}")


@app.get("/papers/{paper_id}/highlighted")
def get_highlighted_pdf(
    paper_id: str,
    report_id: str | None = Query(default=None, description="Optional report filename stem or timestamp."),
) -> FileResponse:
    """Return a cached, color-coded highlighted PDF for ``paper_id`` based on an assessment report."""
    safe_paper_id = _sanitize_identifier(paper_id)
    source_pdf = _find_source_pdf(safe_paper_id)
    if source_pdf is None:
        raise HTTPException(status_code=404, detail=f"Source PDF not found for paper_id: {safe_paper_id}")

    resolved_report_id, report_path, assessment_json = _load_report(report_id, paper_id=safe_paper_id)
    cached_pdf = HIGHLIGHTED_DIR / f"{safe_paper_id}_{resolved_report_id}.pdf"

    is_stale = (
        not cached_pdf.is_file()
        or cached_pdf.stat().st_mtime < report_path.stat().st_mtime
        or not _pdf_has_annotations(cached_pdf)
    )
    if is_stale:
        highlights = extract_highlights_from_assessment(assessment_json, safe_paper_id)
        highlight_pdf_evidence(source_pdf, cached_pdf, highlights)

    return FileResponse(
        path=str(cached_pdf),
        media_type="application/pdf",
        filename=f"{safe_paper_id}_highlighted.pdf",
    )
