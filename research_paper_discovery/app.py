
from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.responses import HTMLResponse
from starlette.concurrency import run_in_threadpool
from dotenv import load_dotenv
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
from typing import Optional
import os
import requests
import traceback

from database.connection import get_connection
from discovery.paper_discovery import discover_papers


load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
RI_API_URL = os.getenv("RI_API_URL", "http://127.0.0.1:8001").rstrip("/")
RI_CONNECT_TIMEOUT_SECONDS = 10.0
RI_READ_TIMEOUT_SECONDS = 300.0
RI_TIMEOUT = (RI_CONNECT_TIMEOUT_SECONDS, RI_READ_TIMEOUT_SECONDS)

app = FastAPI(
    title="Research Paper Discovery System",
    description="Research paper discovery and data collection platform",
    version="1.0.0"
)

app.mount(
    "/static",
    StaticFiles(directory=BASE_DIR / "static"),
    name="static"
)

templates = Jinja2Templates(directory=BASE_DIR / "templates")

executor = ThreadPoolExecutor(max_workers=1)
task_lock = Lock()

discovery_status = {
    "running": False,
    "completed": False,
    "error": None,
    "topic": None,
    "total": 0
}


# ---------------- HOME PAGE ----------------

@app.get("/")
def home(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={"request": request}
    )


# ---------------- DASHBOARD STATISTICS ----------------

@app.get("/api/dashboard")
def dashboard():
    try:
        conn = get_connection()
        cur = conn.cursor()

        cur.execute("SELECT COUNT(*) FROM papers")
        total_papers = cur.fetchone()[0]

        cur.execute("""
            SELECT COUNT(*)
            FROM papers
            WHERE pdf_download_status = 'downloaded'
        """)
        downloaded = cur.fetchone()[0]

        cur.execute("""
            SELECT pdf_download_status, COUNT(*)
            FROM papers
            GROUP BY pdf_download_status
        """)
        pdf_status = {
            row[0]: row[1] for row in cur.fetchall()
        }

        cur.execute("""
            SELECT source_name, COUNT(DISTINCT paper_id)
            FROM paper_sources
            GROUP BY source_name
            ORDER BY source_name
        """)
        sources = [
            {"name": row[0], "count": row[1]}
            for row in cur.fetchall()
        ]

        cur.close()
        conn.close()

        return {
            "total_papers": total_papers,
            "downloaded_papers": downloaded,
            "pdf_status": pdf_status,
            "sources": sources
        }

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Dashboard error: {str(e)}"
        )


# ---------------- PAPER LIST ----------------

@app.get("/api/papers")
def get_papers(
    search: Optional[str] = Query(None),
    year: Optional[int] = Query(None),
    pdf_status: Optional[str] = Query(None),
    limit: int = Query(50, ge=1, le=500),
    offset: int = Query(0, ge=0)
):
    try:
        conn = get_connection()
        cur = conn.cursor()

        conditions = []
        params = []

        if search:
            conditions.append(
                "(title ILIKE %s OR abstract ILIKE %s)"
            )
            params.extend([f"%{search}%", f"%{search}%"])

        if year:
            conditions.append("publication_year = %s")
            params.append(year)

        if pdf_status:
            conditions.append("pdf_download_status = %s")
            params.append(pdf_status.strip())

        where_clause = (
            "WHERE " + " AND ".join(conditions)
            if conditions else ""
        )

        cur.execute(
            f"""
            SELECT id, title, abstract, publication_year,
                   authors, venue, doi, landing_url,
                   is_open_access, pdf_download_status, pdf_path
            FROM papers
            {where_clause}
            ORDER BY updated_at DESC NULLS LAST
            LIMIT %s OFFSET %s
            """,
            params + [limit, offset]
        )

        rows = cur.fetchall()

        cur.execute(
            f"SELECT COUNT(*) FROM papers {where_clause}",
            params
        )
        total = cur.fetchone()[0]

        cur.close()
        conn.close()

        papers = []

        for row in rows:
            papers.append({
                "id": row[0],
                "title": row[1],
                "abstract": row[2],
                "year": row[3],
                "authors": row[4],
                "venue": row[5],
                "doi": row[6],
                "landing_url": row[7],
                "open_access": row[8],
                "pdf_status": row[9],
                "has_pdf": bool(row[10])
            })

        return {
            "total": total,
            "papers": papers
        }

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Paper retrieval error: {str(e)}"
        )


# ---------------- DISCOVERY TASK ----------------

def run_discovery(
    topic,
    start_year,
    end_year,
    open_access_only,
    target_count=30,
    top_institutions_only=False,
    min_citations=None
):
    global discovery_status

    try:
        papers = discover_papers(
            topic=topic,
            limit=target_count,
            start_year=start_year,
            end_year=end_year,
            open_access_only=open_access_only,
            top_institutions_only=top_institutions_only,
            min_citations=min_citations
        )

        with task_lock:
            discovery_status["completed"] = True
            discovery_status["total"] = len(papers)

    except Exception as e:
        with task_lock:
            discovery_status["error"] = str(e)
            traceback.print_exc()

    finally:
        with task_lock:
            discovery_status["running"] = False


@app.post("/api/discover")
def start_discovery(
    topic: str,
    start_year: Optional[int] = None,
    end_year: Optional[int] = None,
    open_access_only: bool = False,
    target_count: int = Query(30, ge=1, le=200),
    top_institutions_only: bool = Query(False),
    min_citations: Optional[int] = Query(None, ge=0)
):
    global discovery_status

    topic = topic.strip()

    if not topic:
        raise HTTPException(
            status_code=400,
            detail="Research topic cannot be empty."
        )

    if start_year and end_year and start_year > end_year:
        raise HTTPException(
            status_code=400,
            detail="Start year cannot exceed end year."
        )

    with task_lock:
        if discovery_status["running"]:
            raise HTTPException(
                status_code=409,
                detail="A discovery task is already running."
            )

        discovery_status = {
            "running": True,
            "completed": False,
            "error": None,
            "topic": topic,
            "total": 0
        }

    executor.submit(
        run_discovery,
        topic,
        start_year,
        end_year,
        open_access_only,
        target_count,
        top_institutions_only,
        min_citations
    )

    return {
        "message": "Paper discovery started successfully.",
        "topic": topic,
        "target_count": target_count,
        "top_institutions_only": top_institutions_only,
        "min_citations": min_citations
    }


@app.get("/api/discovery-status")
def get_discovery_status():
    with task_lock:
        return discovery_status.copy()


# ---------------- RESEARCH INTELLIGENCE ASSESSMENT PROXY ----------------

def _resolve_pdf_file(pdf_path: Optional[str]) -> Optional[Path]:
    """Return an existing Path for a stored PDF path (supports absolute or BASE_DIR-relative)."""
    if not pdf_path:
        return None
    candidate = Path(pdf_path)
    if candidate.is_file():
        return candidate
    if not candidate.is_absolute():
        relative_candidate = BASE_DIR / candidate
        if relative_candidate.is_file():
            return relative_candidate
    return None


def _handle_ri_response(response: requests.Response, assessment_mode: str) -> dict:
    """Validate and enrich a Research Intelligence API response dict."""
    if not response.ok:
        detail = response.text[:300]
        try:
            err_body = response.json()
            if isinstance(err_body, dict) and err_body.get("detail"):
                detail = str(err_body["detail"])
        except ValueError:
            pass
        raise HTTPException(
            status_code=502,
            detail=f"Research Intelligence API error ({response.status_code}): {detail}"
        )

    try:
        payload = response.json()
    except ValueError as exc:
        raise HTTPException(
            status_code=502,
            detail="Research Intelligence API returned invalid JSON."
        ) from exc

    if not isinstance(payload, dict):
        raise HTTPException(
            status_code=502,
            detail="Research Intelligence API returned an unexpected payload."
        )

    payload["assessment_mode"] = assessment_mode
    return payload


def _call_ri_assess_pdf(
    file_bytes: bytes,
    filename: str,
    idea: str,
    paper_id: Optional[str] = None,
    force_refresh: bool = False,
    request_id: Optional[str] = None,
) -> dict:
    data: dict[str, str] = {"idea": idea}
    if paper_id:
        data["paper_id"] = str(paper_id)
    if force_refresh:
        data["force_refresh"] = "true"
    rid = (request_id or "").strip()
    if rid:
        data["request_id"] = rid
    headers = {"X-Assessment-Request-Id": rid} if rid else None
    try:
        response = requests.post(
            f"{RI_API_URL}/assess-pdf",
            files={"file": (filename, file_bytes, "application/pdf")},
            data=data,
            headers=headers,
            timeout=RI_TIMEOUT,
        )
    except requests.exceptions.Timeout as exc:
        raise HTTPException(
            status_code=504,
            detail=(
                f"Research Intelligence server at {RI_API_URL} timed out after "
                f"{int(RI_READ_TIMEOUT_SECONDS)}s while running /assess-pdf. "
                "The assessment may still finish and cache on the backend."
            ),
        ) from exc
    except requests.exceptions.ConnectionError as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Research Intelligence server is unreachable at {RI_API_URL}. Ensure it is running."
        ) from exc
    except requests.exceptions.RequestException as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Failed to contact Research Intelligence server: {str(exc)}"
        ) from exc

    return _handle_ri_response(response, "full_pdf")


def _call_ri_assess_json(
    idea: str,
    paper_id: Optional[str] = None,
    force_refresh: bool = False,
    request_id: Optional[str] = None,
) -> dict:
    body: dict[str, object] = {"idea": idea, "force_refresh": bool(force_refresh)}
    if paper_id:
        body["paper_id"] = str(paper_id)
    rid = (request_id or "").strip()
    if rid:
        body["request_id"] = rid
    headers = {"X-Assessment-Request-Id": rid} if rid else None
    try:
        response = requests.post(
            f"{RI_API_URL}/assess",
            json=body,
            headers=headers,
            timeout=RI_TIMEOUT,
        )
    except requests.exceptions.Timeout as exc:
        raise HTTPException(
            status_code=504,
            detail=(
                f"Research Intelligence server at {RI_API_URL} timed out after "
                f"{int(RI_READ_TIMEOUT_SECONDS)}s while running /assess."
            ),
        ) from exc
    except requests.exceptions.ConnectionError as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Research Intelligence server is unreachable at {RI_API_URL}. Ensure it is running."
        ) from exc
    except requests.exceptions.RequestException as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Failed to contact Research Intelligence server: {str(exc)}"
        ) from exc

    return _handle_ri_response(response, "abstract_only")


@app.post("/api/papers/{paper_id}/assess")
def assess_discovered_paper(
    paper_id: str,
    request: Request,
    force_refresh: bool = Query(False),
    request_id: Optional[str] = Query(None),
):
    req_id = (request.headers.get("X-Assessment-Request-Id") or request_id or "").strip() or None
    conn = None
    cur = None
    try:
        conn = get_connection()
        cur = conn.cursor()
        cur.execute(
            """
            SELECT title, abstract, pdf_path, pdf_download_status
            FROM papers
            WHERE id = %s
            """,
            (paper_id,)
        )
        row = cur.fetchone()
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Paper lookup error: {str(exc)}"
        ) from exc
    finally:
        if cur is not None:
            cur.close()
        if conn is not None:
            conn.close()

    if not row:
        raise HTTPException(
            status_code=404,
            detail=f"Paper not found: {paper_id}"
        )

    title, abstract, pdf_path, pdf_download_status = row
    idea = f"{title or ''}. {abstract or ''}".strip(". ")
    if not idea:
        raise HTTPException(
            status_code=400,
            detail="Paper has no title or abstract available for assessment."
        )

    resolved_pdf = _resolve_pdf_file(pdf_path) if pdf_download_status == "downloaded" else None
    if resolved_pdf is not None:
        return _call_ri_assess_pdf(
            file_bytes=resolved_pdf.read_bytes(),
            filename=resolved_pdf.name,
            idea=idea,
            paper_id=paper_id,
            force_refresh=force_refresh,
            request_id=req_id,
        )

    return _call_ri_assess_json(
        idea,
        paper_id=paper_id,
        force_refresh=force_refresh,
        request_id=req_id,
    )


@app.post("/api/assess-upload")
async def assess_uploaded_paper(
    request: Request,
    file: Optional[UploadFile] = File(None),
    idea: str = Form(""),
    title: str = Form(""),
    force_refresh: bool = Form(False),
    request_id: Optional[str] = Form(None),
    request_id_query: Optional[str] = Query(None, alias="request_id"),
):
    req_id = (
        request.headers.get("X-Assessment-Request-Id")
        or request_id
        or request_id_query
        or ""
    ).strip() or None
    cleaned_title = (title or "").strip()
    cleaned_idea = (idea or "").strip()
    combined_idea = ". ".join(part for part in (cleaned_title, cleaned_idea) if part)

    filename = (file.filename or "").strip() if file is not None else ""
    has_file = bool(file is not None and filename)

    if not has_file and not combined_idea:
        raise HTTPException(
            status_code=400,
            detail="Please upload a PDF file or enter a paper title/idea/abstract."
        )

    if has_file:
        if not filename.lower().endswith(".pdf"):
            raise HTTPException(
                status_code=400,
                detail="Uploaded file must be a PDF (.pdf)."
            )
        content = await file.read()
        if not content:
            raise HTTPException(
                status_code=400,
                detail="Uploaded PDF file is empty."
            )
        effective_idea = combined_idea or f"Assess uploaded paper: {filename}"
        # Offload blocking requests.post() so GET /api/assess-progress/{id} stays responsive.
        return await run_in_threadpool(
            _call_ri_assess_pdf,
            content,
            filename,
            effective_idea,
            None,
            force_refresh,
            req_id,
        )

    return await run_in_threadpool(_call_ri_assess_json, combined_idea, None, force_refresh, req_id)


@app.get("/api/assess-progress/{request_id}")
def proxy_assess_progress(request_id: str):
    try:
        response = requests.get(
            f"{RI_API_URL}/assess-progress/{request_id}",
            timeout=(3.0, 5.0),
        )
        if response.ok:
            return response.json()
    except requests.exceptions.RequestException:
        pass
    raise HTTPException(status_code=503, detail="Progress status unavailable.")


@app.post("/api/execution-plan/reimplement")
def proxy_reimplement_execution_plan(payload: dict):
    """Proxy on-demand 1-LLM-call Methodology Re-Implementation Blueprint to :8001."""
    if not isinstance(payload, dict) or (not payload.get("assessment") and not payload.get("report_id")):
        raise HTTPException(
            status_code=400,
            detail="Request body must include 'assessment' or 'report_id'.",
        )

    try:
        response = requests.post(
            f"{RI_API_URL}/execution-plan/reimplement",
            json=payload,
            timeout=(10.0, 120.0),
        )
    except requests.exceptions.Timeout as exc:
        raise HTTPException(
            status_code=504,
            detail=(
                f"Research Intelligence server at {RI_API_URL} timed out after 120s "
                "while generating the methodology re-implementation plan."
            ),
        ) from exc
    except requests.exceptions.ConnectionError as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Research Intelligence server is unreachable at {RI_API_URL}. Ensure it is running."
        ) from exc
    except requests.exceptions.RequestException as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Failed to contact Research Intelligence server: {str(exc)}"
        ) from exc

    if not response.ok:
        detail = response.text[:300]
        try:
            err_body = response.json()
            if isinstance(err_body, dict) and err_body.get("detail"):
                detail = str(err_body["detail"])
        except ValueError:
            pass
        raise HTTPException(
            status_code=response.status_code if response.status_code in (400, 404) else 502,
            detail=detail,
        )
    return response.json()


@app.get("/api/assessments")
def proxy_list_assessments():
    try:
        response = requests.get(f"{RI_API_URL}/assessments", timeout=30)
    except (requests.exceptions.ConnectionError, requests.exceptions.Timeout) as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Research Intelligence server is unreachable at {RI_API_URL}. Ensure it is running."
        ) from exc
    except requests.exceptions.RequestException as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Failed to contact Research Intelligence server: {str(exc)}"
        ) from exc

    if not response.ok:
        raise HTTPException(
            status_code=response.status_code if response.status_code in (400, 404) else 502,
            detail=f"Research Intelligence API error ({response.status_code})."
        )
    return response.json()


@app.get("/api/assessments/{report_id}")
def proxy_get_assessment(report_id: str):
    try:
        response = requests.get(f"{RI_API_URL}/assessments/{report_id}", timeout=30)
    except (requests.exceptions.ConnectionError, requests.exceptions.Timeout) as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Research Intelligence server is unreachable at {RI_API_URL}. Ensure it is running."
        ) from exc
    except requests.exceptions.RequestException as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Failed to contact Research Intelligence server: {str(exc)}"
        ) from exc

    if not response.ok:
        detail = response.text[:300]
        try:
            err_body = response.json()
            if isinstance(err_body, dict) and err_body.get("detail"):
                detail = str(err_body["detail"])
        except ValueError:
            pass
        raise HTTPException(
            status_code=response.status_code if response.status_code in (400, 404) else 502,
            detail=detail,
        )
    return response.json()


@app.post("/api/references/audit-pdf")
async def proxy_reference_audit_pdf(
    file: UploadFile = File(...),
    exclude_unverified: bool = Form(False),
    use_llm_fallback: bool = Form(False),
):
    filename = (file.filename or "paper.pdf").strip()
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Uploaded file must be a PDF (.pdf).")

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded PDF file is empty.")

    try:
        response = requests.post(
            f"{RI_API_URL}/references/audit-pdf",
            files={"file": (filename, content, "application/pdf")},
            data={
                "exclude_unverified": str(exclude_unverified).lower(),
                "use_llm_fallback": str(use_llm_fallback).lower(),
            },
            timeout=RI_TIMEOUT,
        )
    except requests.exceptions.Timeout as exc:
        raise HTTPException(
            status_code=504,
            detail=(
                f"Research Intelligence server at {RI_API_URL} timed out after "
                f"{int(RI_READ_TIMEOUT_SECONDS)}s while running /references/audit-pdf."
            ),
        ) from exc
    except requests.exceptions.ConnectionError as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Research Intelligence server is unreachable at {RI_API_URL}. Ensure it is running."
        ) from exc
    except requests.exceptions.RequestException as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Failed to contact Research Intelligence server: {str(exc)}"
        ) from exc

    if not response.ok:
        detail = response.text[:300]
        try:
            err_body = response.json()
            if isinstance(err_body, dict) and err_body.get("detail"):
                detail = str(err_body["detail"])
        except ValueError:
            pass
        raise HTTPException(
            status_code=response.status_code if response.status_code in (400, 404) else 502,
            detail=detail,
        )
    return response.json()

