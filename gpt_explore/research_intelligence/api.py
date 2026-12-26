"""Thin FastAPI wrapper for the LLM-backed Novelty, Feasibility, Gaps & PDF Highlighting pipeline."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, RedirectResponse
from pydantic import BaseModel, Field
import pymupdf as fitz

from .live_runner import (
    BASE_DIR,
    REPORTS_DIR,
    build_assessment_cache_key,
    resolve_collection_name,
    run_assessment,
)
from .pdf_highlighter import extract_highlights_from_assessment, highlight_pdf_evidence

DATA_DIR = BASE_DIR / "data"
DATASET_PAPERS_DIR = BASE_DIR / "dataset" / "papers"
HIGHLIGHTED_DIR = REPORTS_DIR / "highlighted"

app = FastAPI(
    title="Research Intelligence API",
    description="LLM-backed Novelty, Feasibility & Research Gap assessment with PDF evidence highlighting.",
    version="2.0.0",
)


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
def assess(request: AssessRequest) -> dict[str, Any]:
    """Run hybrid retrieval + LLM assessment with deterministic file-based caching."""
    idea = request.idea.strip()
    if not idea:
        raise HTTPException(
            status_code=400,
            detail="Field 'idea' must be a non-empty string.",
        )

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
            return cached

    try:
        result = run_assessment(
            idea=idea,
            top_k=request.top_k,
            provider=request.provider,
            use_openalex=request.use_openalex,
            max_per_paper=request.max_per_paper,
            paper_id=request.paper_id,
        )
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Assessment provider error: {exc}",
        ) from exc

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
        cached = _load_cached_assessment(cache_key)
        if cached is not None:
            cached["cached"] = True
            return cached

    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
            tmp_file.write(content)
            tmp_path = Path(tmp_file.name)

        result = run_assessment(
            idea=cleaned_idea,
            top_k=top_k,
            provider=provider,
            use_openalex=use_openalex,
            max_per_paper=max_per_paper,
            pdf_path=str(tmp_path),
            paper_id=paper_id,
        )
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"PDF assessment provider error: {exc}",
        ) from exc
    finally:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass

    _persist_assessment(result, cache_key)
    result["cached"] = False
    return result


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
