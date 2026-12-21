"""Thin FastAPI wrapper for the LLM-backed Novelty & Feasibility pipeline."""

from __future__ import annotations

import os
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, Field

from .live_runner import resolve_collection_name, run_assessment

app = FastAPI(
    title="Research Intelligence API",
    description="LLM-backed Novelty & Feasibility assessment with deterministic citation grounding.",
    version="1.0.0",
)


class AssessRequest(BaseModel):
    idea: str = Field(..., description="Proposed research idea text.")
    top_k: int = Field(default=8, ge=1, le=50, description="Number of ChromaDB chunks to retrieve.")
    provider: str | None = Field(
        default=None,
        description="Optional LLM provider override ('gemini', 'groq', or 'ollama').",
    )
    use_openalex: bool = Field(
        default=True,
        description="Whether to supplement ChromaDB chunks with recent OpenAlex papers.",
    )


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
    """Run novelty and feasibility assessment on a proposed research idea."""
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
        )
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Assessment provider error: {exc}",
        ) from exc
