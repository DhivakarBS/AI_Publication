
from fastapi import FastAPI, Query, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.responses import HTMLResponse
from fastapi import Request
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
from typing import Optional
import traceback

from database.connection import get_connection
from discovery.paper_discovery import discover_papers


BASE_DIR = Path(__file__).resolve().parent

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

        where_clause = (
            "WHERE " + " AND ".join(conditions)
            if conditions else ""
        )

        cur.execute(
            f"""
            SELECT id, title, abstract, publication_year,
                   authors, venue, doi, landing_url,
                   is_open_access, pdf_download_status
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
                "pdf_status": row[9]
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
    open_access_only
):
    global discovery_status

    try:
        papers = discover_papers(
            topic=topic,
            limit=500,
            start_year=start_year,
            end_year=end_year,
            open_access_only=open_access_only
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
    open_access_only: bool = False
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
        open_access_only
    )

    return {
        "message": "Paper discovery started successfully.",
        "topic": topic
    }


@app.get("/api/discovery-status")
def get_discovery_status():
    with task_lock:
        return discovery_status.copy()
