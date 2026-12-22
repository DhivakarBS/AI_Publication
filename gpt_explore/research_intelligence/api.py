"""Thin FastAPI wrapper for the LLM-backed Novelty, Feasibility, Gaps & PDF Highlighting pipeline."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, RedirectResponse
from pydantic import BaseModel, Field

from .live_runner import BASE_DIR, REPORTS_DIR, resolve_collection_name, run_assessment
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


def _load_report(report_id: str | None = None) -> tuple[str, dict[str, Any]]:
    """Load the specified or latest ``ri_assessment_*.json`` report from storage/reports/."""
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
                return path.stem, json.loads(path.read_text(encoding="utf-8"))
        raise HTTPException(status_code=404, detail=f"Report not found: {report_id}")

    json_reports = sorted(REPORTS_DIR.glob("ri_assessment_*.json"))
    if not json_reports:
        raise HTTPException(status_code=404, detail="No assessment reports found in storage/reports/.")
    latest = json_reports[-1]
    return latest.stem, json.loads(latest.read_text(encoding="utf-8"))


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
    """Run hybrid retrieval + single-call novelty, feasibility, and gap assessment."""
    idea = request.idea.strip()
    if not idea:
        raise HTTPException(
            status_code=400,
            detail="Field 'idea' must be a non-empty string.",
        )

    try:
        return run_assessment(
            idea=idea,
            top_k=request.top_k,
            provider=request.provider,
            use_openalex=request.use_openalex,
            max_per_paper=request.max_per_paper,
        )
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Assessment provider error: {exc}",
        ) from exc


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

    resolved_report_id, assessment_json = _load_report(report_id)
    cached_pdf = HIGHLIGHTED_DIR / f"{safe_paper_id}_{resolved_report_id}.pdf"

    if not cached_pdf.is_file():
        highlights = extract_highlights_from_assessment(assessment_json, safe_paper_id)
        highlight_pdf_evidence(source_pdf, cached_pdf, highlights)

    return FileResponse(
        path=str(cached_pdf),
        media_type="application/pdf",
        filename=f"{safe_paper_id}_highlighted.pdf",
    )
