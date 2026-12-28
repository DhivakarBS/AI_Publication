# Reference Integrity Integration Guide

The `reference_integrity` package under `gpt_explore/research_intelligence/reference_integrity/` is strictly additive and does **not** modify any existing ResearchMate route, cache (`RI_ASSESS_CACHE_VERSION = "v9"`), or frontend file until you opt in below.

## 1. Mount the FastAPI Router on RI (`:8001`)

Add these **2 lines** to `gpt_explore/research_intelligence/api.py` (after `app = FastAPI(...)`):

```python
from .reference_integrity.router import router as reference_integrity_router
app.include_router(reference_integrity_router)
```

Available endpoints once mounted:
- `POST /references/audit-pdf` — multipart PDF upload (`file`, optional `use_llm_fallback`, `exclude_unverified`, `use_cache`, `claim_links_json`, `attributed_quotes_json`, `assessment_json`)
- `POST /references/audit-text` — JSON body with raw reference list text + optional claims/quotes/assessment
- `POST /references/sensitivity` — zero-LLM-call counterfactual Novelty & 5-axis Feasibility shifts

## 2. Optional Same-Origin Proxy on Discovery UI (`:8000` → `:8001`)

Because `research_paper_discovery/.venv` does not include `httpx` or `pymupdf`, add this thin `requests` proxy route in `research_paper_discovery/app.py`:

```python
@app.post("/api/references/audit-pdf")
async def proxy_reference_audit_pdf(
    file: UploadFile = File(...),
    exclude_unverified: bool = Form(False),
    use_llm_fallback: bool = Form(False),
):
    content = await file.read()
    resp = requests.post(
        f"{RI_API_URL}/references/audit-pdf",
        files={"file": (file.filename or "paper.pdf", content, "application/pdf")},
        data={
            "exclude_unverified": str(exclude_unverified).lower(),
            "use_llm_fallback": str(use_llm_fallback).lower(),
        },
        timeout=RI_TIMEOUT_SECONDS,
    )
    if resp.status_code != 200:
        raise HTTPException(status_code=resp.status_code, detail=resp.text)
    return resp.json()
```

## 3. Include the Zero-Build-Step UI Add-On

Add this **1 line** before `</body>` in `research_paper_discovery/templates/index.html`:

```html
<script src="{{ url_for('static', path='js/reference_integrity_addon.js') }}?v=1"></script>
```

Then render any returned report into a container element:

```js
const report = await window.ResearchMateRefIntegrity.auditPdf(file);
window.ResearchMateRefIntegrity.renderReport(document.getElementById("myRefPanel"), report);
```

## 4. Environment Variables & Cache

| Variable | Purpose |
| --- | --- |
| `OPENALEX_EMAIL` | Polite-pool `mailto` for OpenAlex (and fallback for Crossref) |
| `OPENALEX_API_KEY` | Optional OpenAlex API key |
| `CROSSREF_MAILTO` | Optional dedicated Crossref polite-pool email |

Verification results are cached independently for 7 days at `gpt_explore/storage/reference_cache/<sha256>.json` (separate from `storage/cache/` and `storage/reports/cache/`).

## 5. Quick `curl` Examples

```bash
# Audit raw reference list text
curl -X POST http://127.0.0.1:8001/references/audit-text \
  -H "Content-Type: application/json" \
  -d '{"text": "[1] N. Mehrabi et al., \"A Survey on Bias and Fairness in Machine Learning,\" 2021. doi:10.1145/3457607"}'

# Audit an uploaded PDF
curl -X POST http://127.0.0.1:8001/references/audit-pdf \
  -F "file=@paper.pdf" \
  -F "exclude_unverified=false"
```
