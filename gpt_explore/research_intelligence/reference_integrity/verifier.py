"""Deterministic Crossref + OpenAlex reference verifier (Step 1: Verdicts)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from difflib import SequenceMatcher
import os
from pathlib import Path
import re
import time
from typing import Any
from urllib.parse import quote

from dotenv import load_dotenv
import httpx

from .cache import ReferenceCache
from .extractor import is_plausible_scholarly_title
from .schemas import ParsedReference, ReferenceCheckResult

load_dotenv(Path(__file__).resolve().parents[2] / ".env")

CROSSREF_WORKS_URL = "https://api.crossref.org/works"
OPENALEX_WORKS_URL = "https://api.openalex.org/works"
DEFAULT_TIMEOUT_SECONDS = 8.0
DEFAULT_MAX_RETRIES = 1
DEFAULT_TOTAL_TIMEOUT_SECONDS = 75.0
MAX_RETRY_SLEEP_SECONDS = 2.0

_TITLE_MATCH_THRESHOLD = 0.82
_TITLE_WEAK_THRESHOLD = 0.60
_DOI_TITLE_MISMATCH_THRESHOLD = 0.45


def _polite_email() -> str:
    return (
        (os.getenv("CROSSREF_MAILTO") or "").strip()
        or (os.getenv("OPENALEX_EMAIL") or "").strip()
    )


def _polite_headers() -> dict[str, str]:
    email = _polite_email()
    ua = f"ResearchMate-RefIntegrity/1.0 (mailto:{email})" if email else "ResearchMate-RefIntegrity/1.0"
    return {"User-Agent": ua, "Accept": "application/json"}


def _normalize_doi(raw_doi: str | None) -> str:
    text = str(raw_doi or "").strip().lower()
    text = re.sub(r"^https?://(?:dx\.)?doi\.org/", "", text)
    text = re.sub(r"^doi:\s*", "", text)
    return text.strip().rstrip(".,;)]")


def _is_well_formed_doi(doi: str) -> bool:
    """Return False for truncated/malformed DOIs (e.g., ending with '-' or '/')."""
    if not doi or any(ch.isspace() for ch in doi):
        return False
    if doi.endswith(("-", "/")):
        return False
    return bool(re.fullmatch(r"10\.\d{4,9}/\S+", doi))


def _normalize_title(text: str | None) -> str:
    cleaned = re.sub(r"<[^>]+>", " ", str(text or ""))
    cleaned = re.sub(r"[^a-z0-9]+", " ", cleaned.lower())
    return " ".join(cleaned.split())


def _title_similarity(a: str | None, b: str | None) -> float:
    na = _normalize_title(a)
    nb = _normalize_title(b)
    if not na or not nb:
        return 0.0
    if na == nb:
        return 1.0
    return round(SequenceMatcher(None, na, nb).ratio(), 4)


def _surname(name: str) -> str:
    parts = re.findall(r"[a-z]+", (name or "").lower())
    return parts[-1] if parts else ""


_URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
_SCHOLARLY_VENUE_RE = re.compile(
    r"(?:\bproceedings\s+of\b|\bproc\.\s|\bin\s*:|\bvol\.\s*\d|\bno\.\s*\d|"
    r"\bissue\s+\d|\bpp?\.\s*\d|\bpages?\s+\d|\barxiv\s*:|\bisbn\b|\bissn\b|"
    r"\blncs\b|\b\d+\s*\(\s*\d+\s*\))",
    re.IGNORECASE,
)


def _has_clean_full_surnames(authors: list[str]) -> bool:
    """Return True if at least one parsed author looks like a clean full surname (not initials/noise)."""
    for raw in authors or []:
        parts = re.findall(r"[A-Za-z][A-Za-z'\-]*", str(raw or ""))
        if any(len(p) >= 3 and not p.isupper() for p in parts):
            return True
    return False


def _count_clean_full_surnames(authors: list[str]) -> int:
    count = 0
    for raw in authors or []:
        parts = re.findall(r"[A-Za-z][A-Za-z'\-]*", str(raw or ""))
        if any(len(p) >= 3 and not p.isupper() for p in parts):
            count += 1
    return count


_LIVING_WEB_REF_RE = re.compile(
    r"(?:https?://|www\.|\b(?:encyclopedia|wikipedia|wiki|documentation|accessed)\b)",
    re.IGNORECASE,
)


def _is_living_or_web_reference(ref: ParsedReference) -> bool:
    """Return True for DOI-less living/web/encyclopedia/documentation resources."""
    if (ref.doi or "").strip():
        return False
    return bool(_LIVING_WEB_REF_RE.search(f"{ref.raw_text or ''} {ref.title or ''}"))


def _is_url_only_resource(ref: ParsedReference) -> bool:
    """Return True for DOI-less web/documentation references lacking scholarly venue/volume/page markers."""
    if (ref.doi or "").strip():
        return False
    raw = ref.raw_text or ""
    if not _URL_RE.search(raw):
        return False
    return not bool(_SCHOLARLY_VENUE_RE.search(raw))


def _author_overlap(ref_authors: list[str], cand_authors: list[str]) -> float | None:
    ref_set = {_surname(a) for a in ref_authors if _surname(a)}
    cand_set = {_surname(a) for a in cand_authors if _surname(a)}
    if not ref_set or not cand_set:
        return None
    return round(len(ref_set & cand_set) / float(len(ref_set)), 4)


def _reconstruct_abstract(inverted_index: dict[str, list[int]] | None) -> str:
    if not isinstance(inverted_index, dict) or not inverted_index:
        return ""
    pos_map: dict[int, str] = {}
    for word, indices in inverted_index.items():
        if not isinstance(indices, list):
            continue
        for idx in indices:
            if isinstance(idx, int):
                pos_map[idx] = word
    return " ".join(pos_map[i] for i in sorted(pos_map))


def _parse_retry_after(response: httpx.Response, attempt: int) -> float:
    raw = response.headers.get("Retry-After")
    if raw:
        try:
            return min(MAX_RETRY_SLEEP_SECONDS, max(0.2, float(raw)))
        except ValueError:
            pass
    return min(MAX_RETRY_SLEEP_SECONDS, 0.75 * (2 ** max(0, attempt - 1)))


def _get_json(
    client: httpx.Client,
    url: str,
    params: dict[str, Any] | None = None,
    max_retries: int = DEFAULT_MAX_RETRIES,
    sleep_fn: Any = time.sleep,
) -> tuple[str, dict[str, Any] | None, str]:
    """Perform a polite HTTP GET returning ``(state, json_payload, note)``.

    ``state`` is one of ``"ok"``, ``"not_found"``, or ``"error"``.
    """
    headers = _polite_headers()
    for attempt in range(1, max_retries + 2):
        try:
            resp = client.get(url, params=params, headers=headers)
        except httpx.TimeoutException:
            if attempt <= max_retries:
                sleep_fn(min(MAX_RETRY_SLEEP_SECONDS, 0.5 * attempt))
                continue
            return "error", None, f"Timeout querying {url}"
        except httpx.HTTPError as exc:
            if attempt <= max_retries:
                sleep_fn(min(MAX_RETRY_SLEEP_SECONDS, 0.5 * attempt))
                continue
            return "error", None, f"HTTP error querying {url}: {exc}"

        if resp.status_code == 200:
            try:
                data = resp.json()
                return "ok", (data if isinstance(data, dict) else {}), ""
            except ValueError:
                return "error", None, f"Invalid JSON from {url}"
        if resp.status_code == 404:
            return "not_found", None, ""
        if resp.status_code == 429 or resp.status_code >= 500:
            if attempt <= max_retries:
                sleep_fn(_parse_retry_after(resp, attempt))
                continue
            return "error", None, f"HTTP {resp.status_code} from {url}"
        return "error", None, f"HTTP {resp.status_code} from {url}"

    return "error", None, f"Exhausted retries for {url}"


def _extract_crossref_candidate(message: dict[str, Any]) -> dict[str, Any]:
    titles = message.get("title") or []
    title = str(titles[0] if titles else "").strip()
    year: int | None = None
    for date_key in ("published-print", "published-online", "issued", "created"):
        parts = ((message.get(date_key) or {}).get("date-parts") or [[]])[0]
        if parts and isinstance(parts[0], int):
            year = parts[0]
            break

    authors: list[str] = []
    for author in message.get("author") or []:
        if isinstance(author, dict):
            fam = str(author.get("family") or "").strip()
            giv = str(author.get("given") or "").strip()
            full = f"{giv} {fam}".strip()
            if full:
                authors.append(full)

    # Retraction detection across Crossref update-to / updated-by / relation / title signals.
    is_retracted = False
    retraction_details = ""
    for rel_key in ("update-to", "updated-by"):
        for upd in message.get(rel_key) or []:
            if not isinstance(upd, dict):
                continue
            upd_type = str(upd.get("type") or "").lower()
            upd_label = str(upd.get("label") or "").lower()
            if "retract" in upd_type or "retract" in upd_label:
                is_retracted = True
                retraction_details = f"Crossref {rel_key}: {upd.get('type') or upd.get('label')} ({upd.get('DOI') or ''})".strip()
                break
        if is_retracted:
            break

    relation = message.get("relation") or {}
    if not is_retracted and isinstance(relation, dict):
        retracted_by = relation.get("is-retracted-by") or []
        if retracted_by:
            is_retracted = True
            first = retracted_by[0] if isinstance(retracted_by[0], dict) else {}
            retraction_details = f"Crossref is-retracted-by: {first.get('id') or 'notice'}"

    if not is_retracted and re.match(r"^\s*(?:retracted|retraction\s*(?:notice|note)?)\s*:", title, re.IGNORECASE):
        is_retracted = True
        retraction_details = f"Retraction title marker: {title[:120]}"

    abstract = re.sub(r"<[^>]+>", " ", str(message.get("abstract") or "")).strip()
    doi = _normalize_doi(message.get("DOI"))
    url = str(message.get("URL") or (f"https://doi.org/{doi}" if doi else "")).strip()
    return {
        "source": "crossref",
        "doi": doi,
        "title": title,
        "year": year,
        "authors": authors,
        "url": url,
        "abstract": " ".join(abstract.split()),
        "is_retracted": is_retracted,
        "retraction_details": retraction_details,
    }


def _extract_openalex_candidate(work: dict[str, Any]) -> dict[str, Any]:
    title = str(work.get("title") or "").strip()
    year_raw = work.get("publication_year")
    year = int(year_raw) if isinstance(year_raw, int) else None
    doi = _normalize_doi(work.get("doi") or (work.get("ids") or {}).get("doi") or "")
    primary_loc = work.get("primary_location") or {}
    url = str(primary_loc.get("landing_page_url") or work.get("id") or "").strip()

    authors: list[str] = []
    for auth in work.get("authorships") or []:
        if isinstance(auth, dict):
            name = str((auth.get("author") or {}).get("display_name") or "").strip()
            if name:
                authors.append(name)

    is_retracted = bool(work.get("is_retracted") is True)
    retraction_details = "OpenAlex is_retracted=true" if is_retracted else ""
    if not is_retracted and re.match(r"^\s*(?:retracted|retraction\s*(?:notice|note)?)\s*:", title, re.IGNORECASE):
        is_retracted = True
        retraction_details = f"Retraction title marker: {title[:120]}"

    return {
        "source": "openalex",
        "doi": doi,
        "title": title,
        "year": year,
        "authors": authors,
        "url": url,
        "abstract": _reconstruct_abstract(work.get("abstract_inverted_index")),
        "is_retracted": is_retracted,
        "retraction_details": retraction_details,
    }


def _build_result(
    ref: ParsedReference,
    verdict: str,
    reason: str,
    cand: dict[str, Any] | None = None,
    title_sim: float | None = None,
    auth_ov: float | None = None,
    year_delta: int | None = None,
    notes: list[str] | None = None,
) -> ReferenceCheckResult:
    if cand is None:
        return ReferenceCheckResult(
            ref_id=ref.ref_id,
            verdict=verdict,  # type: ignore[arg-type]
            reason=reason,  # type: ignore[arg-type]
            notes=notes or [],
        )
    return ReferenceCheckResult(
        ref_id=ref.ref_id,
        verdict=verdict,  # type: ignore[arg-type]
        reason=reason,  # type: ignore[arg-type]
        matched_source=cand["source"],
        matched_doi=cand.get("doi") or "",
        matched_title=cand.get("title") or "",
        matched_year=cand.get("year"),
        matched_url=cand.get("url") or "",
        title_similarity=title_sim,
        author_overlap=auth_ov,
        year_delta=year_delta,
        is_retracted=bool(cand.get("is_retracted")),
        retraction_details=cand.get("retraction_details") or "",
        abstract=cand.get("abstract") or "",
        notes=notes or [],
    )


def _evaluate_doi_match(ref: ParsedReference, cand: dict[str, Any], notes: list[str]) -> ReferenceCheckResult:
    if cand.get("is_retracted"):
        return _build_result(ref, "contaminated", "retracted", cand, notes=notes)

    title_sim = _title_similarity(ref.title, cand.get("title")) if ref.title else None
    auth_ov = _author_overlap(ref.authors, cand.get("authors") or [])
    year_delta = abs(cand["year"] - ref.year) if (ref.year is not None and cand.get("year") is not None) else None

    # Strong metadata mismatch on a resolved DOI -> contaminated.
    if title_sim is not None and title_sim < _DOI_TITLE_MISMATCH_THRESHOLD:
        if (year_delta is not None and year_delta > 2) or (auth_ov is not None and auth_ov == 0.0) or auth_ov is None:
            notes.append(f"DOI resolved to a different title (similarity={title_sim:.2f}).")
            return _build_result(ref, "contaminated", "metadata_mismatch", cand, title_sim, auth_ov, year_delta, notes)

    if year_delta is not None and year_delta > 3 and not _is_living_or_web_reference(ref):
        notes.append(f"DOI metadata mismatch: year delta {year_delta} on non-living scholarly reference.")
        return _build_result(ref, "contaminated", "metadata_mismatch", cand, title_sim, auth_ov, year_delta, notes)

    if year_delta is not None and year_delta > 2 and (title_sim is not None and title_sim < 0.70):
        notes.append(f"DOI metadata mismatch: year delta {year_delta} with title similarity {title_sim:.2f}.")
        return _build_result(ref, "contaminated", "metadata_mismatch", cand, title_sim, auth_ov, year_delta, notes)

    return _build_result(ref, "verified", "matched_doi", cand, title_sim, auth_ov, year_delta, notes)


def _lookup_doi(
    client: httpx.Client,
    ref: ParsedReference,
    max_retries: int,
    sleep_fn: Any,
) -> tuple[ReferenceCheckResult | None, list[str], bool]:
    """Return ``(result_or_none, notes, had_api_error)`` for DOI lookups."""
    doi = _normalize_doi(ref.doi)
    if not doi:
        return None, [], False

    notes: list[str] = []
    if not _is_well_formed_doi(doi):
        notes.append(f"Malformed or truncated DOI '{doi}'; falling back to title search.")
        return None, notes, False
    email = _polite_email()
    cr_params = {"mailto": email} if email else None
    cr_state, cr_data, cr_note = _get_json(
        client,
        f"{CROSSREF_WORKS_URL}/{quote(doi, safe='/')}",
        params=cr_params,
        max_retries=max_retries,
        sleep_fn=sleep_fn,
    )
    if cr_note:
        notes.append(cr_note)

    oa_params: dict[str, Any] = {}
    api_key = (os.getenv("OPENALEX_API_KEY") or "").strip()
    if api_key:
        oa_params["api_key"] = api_key
    if email:
        oa_params["mailto"] = email

    cr_cand: dict[str, Any] | None = None
    if cr_state == "ok" and isinstance(cr_data, dict) and isinstance(cr_data.get("message"), dict):
        cr_cand = _extract_crossref_candidate(cr_data["message"])
        if cr_cand["is_retracted"]:
            return _evaluate_doi_match(ref, cr_cand, notes), notes, False

    oa_state, oa_data, oa_note = _get_json(
        client,
        f"{OPENALEX_WORKS_URL}/https://doi.org/{quote(doi, safe='/')}",
        params=oa_params or None,
        max_retries=max_retries,
        sleep_fn=sleep_fn,
    )
    if oa_note:
        notes.append(oa_note)

    oa_cand: dict[str, Any] | None = None
    if oa_state == "ok" and isinstance(oa_data, dict) and oa_data.get("id"):
        oa_cand = _extract_openalex_candidate(oa_data)
        if oa_cand["is_retracted"]:
            return _evaluate_doi_match(ref, oa_cand, notes), notes, False

    # Prefer candidate with abstract when both resolve cleanly.
    if cr_cand and oa_cand:
        chosen = cr_cand if cr_cand.get("abstract") else oa_cand
        if not chosen.get("abstract") and cr_cand.get("abstract"):
            chosen = cr_cand
        return _evaluate_doi_match(ref, chosen, notes), notes, False
    if cr_cand:
        return _evaluate_doi_match(ref, cr_cand, notes), notes, False
    if oa_cand:
        return _evaluate_doi_match(ref, oa_cand, notes), notes, False

    had_error = (cr_state == "error") or (oa_state == "error")
    if cr_state == "not_found" and oa_state == "not_found":
        notes.append(f"DOI '{doi}' returned 404 on both Crossref and OpenAlex.")
        return _build_result(ref, "contaminated", "not_found", notes=notes), notes, False

    return None, notes, had_error


def verify_reference(
    ref: ParsedReference,
    *,
    client: httpx.Client | None = None,
    cache: ReferenceCache | None = None,
    use_cache: bool = True,
    max_retries: int = DEFAULT_MAX_RETRIES,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    sleep_fn: Any = time.sleep,
) -> ReferenceCheckResult:
    """Verify a single parsed reference against Crossref and OpenAlex deterministically."""
    if use_cache and cache is not None:
        cached = cache.get(ref)
        if cached is not None:
            return cached

    owns_client = client is None
    http_client = client or httpx.Client(timeout=timeout)
    notes: list[str] = []
    try:
        # 1. Exact DOI path when DOI is present.
        doi_result, doi_notes, doi_error = _lookup_doi(http_client, ref, max_retries, sleep_fn)
        notes.extend(doi_notes)
        if doi_result is not None:
            if use_cache and cache is not None:
                cache.set(ref, doi_result)
            return doi_result

        # 2. Title search requires enough bibliographic metadata to avoid false 'contaminated'.
        has_enough_meta = len((ref.title or "").strip()) >= 12 and (
            ref.year is not None or len(ref.authors) > 0
        )
        if not has_enough_meta:
            if doi_error:
                return _build_result(ref, "unverified", "api_unavailable", notes=notes)
            notes.append("Insufficient title/year/author metadata for reliable search verification.")
            return _build_result(ref, "unverified", "insufficient_metadata", notes=notes)

        email = _polite_email()
        cr_params: dict[str, Any] = {"query.bibliographic": ref.title, "rows": 5}
        if email:
            cr_params["mailto"] = email
        cr_state, cr_data, cr_note = _get_json(
            http_client, CROSSREF_WORKS_URL, params=cr_params, max_retries=max_retries, sleep_fn=sleep_fn
        )
        if cr_note:
            notes.append(cr_note)

        oa_params: dict[str, Any] = {"search": ref.title, "per-page": 5}
        api_key = (os.getenv("OPENALEX_API_KEY") or "").strip()
        if api_key:
            oa_params["api_key"] = api_key
        if email:
            oa_params["mailto"] = email
        oa_state, oa_data, oa_note = _get_json(
            http_client, OPENALEX_WORKS_URL, params=oa_params, max_retries=max_retries, sleep_fn=sleep_fn
        )
        if oa_note:
            notes.append(oa_note)

        candidates: list[dict[str, Any]] = []
        if cr_state == "ok" and isinstance(cr_data, dict):
            items = ((cr_data.get("message") or {}).get("items") or [])
            for item in items:
                if isinstance(item, dict):
                    candidates.append(_extract_crossref_candidate(item))
        if oa_state == "ok" and isinstance(oa_data, dict):
            for work in oa_data.get("results") or []:
                if isinstance(work, dict):
                    candidates.append(_extract_openalex_candidate(work))

        # Score candidates by title similarity (breaking ties in favor of abstracts and retraction notices).
        best_cand: dict[str, Any] | None = None
        best_sim = -1.0
        for cand in candidates:
            sim = _title_similarity(ref.title, cand.get("title"))
            if sim > best_sim or (
                sim == best_sim
                and best_cand is not None
                and (cand.get("is_retracted") or (cand.get("abstract") and not best_cand.get("abstract")))
            ):
                best_sim = sim
                best_cand = cand

        if best_cand is not None and best_sim >= _TITLE_MATCH_THRESHOLD:
            auth_ov = _author_overlap(ref.authors, best_cand.get("authors") or [])
            year_delta = (
                abs(best_cand["year"] - ref.year)
                if (ref.year is not None and best_cand.get("year") is not None)
                else None
            )
            if best_cand.get("is_retracted"):
                result = _build_result(ref, "contaminated", "retracted", best_cand, best_sim, auth_ov, year_delta, notes)
            elif year_delta is not None and year_delta > 3:
                if _is_living_or_web_reference(ref):
                    notes.append(
                        f"Living/web/encyclopedia resource without DOI has year delta {year_delta}; left unverified."
                    )
                    result = _build_result(ref, "unverified", "insufficient_metadata", best_cand, best_sim, auth_ov, year_delta, notes)
                elif best_sim < 0.90:
                    notes.append(
                        f"Partial DOI-less title match ({best_sim:.2f}) with year delta {year_delta}; treated as ambiguous/unverified."
                    )
                    result = _build_result(ref, "unverified", "insufficient_metadata", best_cand, best_sim, auth_ov, year_delta, notes)
                else:
                    notes.append(f"Title matched ({best_sim:.2f}) but year differs by {year_delta} years.")
                    result = _build_result(ref, "contaminated", "metadata_mismatch", best_cand, best_sim, auth_ov, year_delta, notes)
            elif auth_ov is not None and len(ref.authors) >= 2 and auth_ov == 0.0:
                clean_surnames = _count_clean_full_surnames(ref.authors)
                exact_title_and_year = (
                    best_sim >= 0.98 and year_delta is not None and year_delta <= 1
                )
                if exact_title_and_year and clean_surnames == 0:
                    notes.append(
                        f"Exact title ({best_sim:.2f}) and year (±1) matched; parsed authors lacked clean full surnames."
                    )
                    result = _build_result(ref, "verified", "matched_title", best_cand, best_sim, auth_ov, year_delta, notes)
                elif exact_title_and_year:
                    notes.append(
                        f"Exact title ({best_sim:.2f}) and year (±1) matched; author overlap could not be confirmed from parsed authors."
                    )
                    result = _build_result(ref, "unverified", "insufficient_metadata", best_cand, best_sim, auth_ov, year_delta, notes)
                else:
                    notes.append(f"Title matched ({best_sim:.2f}) but zero parsed authors overlap.")
                    result = _build_result(ref, "contaminated", "metadata_mismatch", best_cand, best_sim, auth_ov, year_delta, notes)
            else:
                result = _build_result(ref, "verified", "matched_title", best_cand, best_sim, auth_ov, year_delta, notes)
            if use_cache and cache is not None:
                cache.set(ref, result)
            return result

        # If ANY API errored/timed out/429'd, stay conservative -> 'unverified' (never 'contaminated').
        if doi_error or cr_state != "ok" or oa_state != "ok":
            notes.append("At least one scholarly API was unavailable; verdict left unverified.")
            return _build_result(ref, "unverified", "api_unavailable", notes=notes)

        # Both Crossref and OpenAlex returned HTTP 200 cleanly.
        if best_cand is not None and best_sim >= _TITLE_WEAK_THRESHOLD:
            auth_ov = _author_overlap(ref.authors, best_cand.get("authors") or [])
            year_delta = (
                abs(best_cand["year"] - ref.year)
                if (ref.year is not None and best_cand.get("year") is not None)
                else None
            )
            notes.append(f"Only a weak/ambiguous match found (title similarity={best_sim:.2f}).")
            return _build_result(ref, "unverified", "insufficient_metadata", best_cand, best_sim, auth_ov, year_delta, notes)

        # Anti-false-positive guard: DOI-less web/URL-only entries lacking venue/volume/page markers stay unverified.
        if _is_url_only_resource(ref):
            notes.append(
                "Web/URL-only resource without DOI or scholarly venue metadata; left unverified."
            )
            return _build_result(ref, "unverified", "insufficient_metadata", notes=notes)

        # Anti-false-positive guard: never flag noisy/unparseable title fragments as 'contaminated'.
        if not is_plausible_scholarly_title(ref.title):
            notes.append(
                f"Extracted title '{ref.title}' did not pass scholarly-title sanity check; left unverified."
            )
            return _build_result(ref, "unverified", "insufficient_metadata", notes=notes)

        notes.append("Clean HTTP 200 miss on both Crossref and OpenAlex.")
        result = _build_result(ref, "contaminated", "not_found", notes=notes)
        if use_cache and cache is not None:
            cache.set(ref, result)
        return result
    finally:
        if owns_client:
            http_client.close()


def verify_references(
    refs: list[ParsedReference],
    *,
    client: httpx.Client | None = None,
    cache: ReferenceCache | None = None,
    use_cache: bool = True,
    max_workers: int = 3,
    max_retries: int = DEFAULT_MAX_RETRIES,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    max_total_seconds: float = DEFAULT_TOTAL_TIMEOUT_SECONDS,
    sleep_fn: Any = time.sleep,
) -> list[ReferenceCheckResult]:
    """Verify references with bounded concurrency and a total wall-clock cap.

    Any references still unchecked when ``max_total_seconds`` expires are safely
    returned as ``unverified`` (``api_unavailable``) instead of blocking callers.
    """
    if not refs:
        return []
    deadline = time.monotonic() + max(0.0, float(max_total_seconds))
    workers = max(1, min(int(max_workers), len(refs), 5))

    def _timeout_result(ref: ParsedReference) -> ReferenceCheckResult:
        return _build_result(
            ref,
            "unverified",
            "api_unavailable",
            notes=[f"Skipped after reaching reference verification wall-clock cap ({max_total_seconds:.1f}s)."],
        )

    if workers == 1 or client is not None:
        out: list[ReferenceCheckResult] = []
        for ref in refs:
            if time.monotonic() >= deadline:
                out.append(_timeout_result(ref))
                continue
            out.append(
                verify_reference(
                    ref,
                    client=client,
                    cache=cache,
                    use_cache=use_cache,
                    max_retries=max_retries,
                    timeout=timeout,
                    sleep_fn=sleep_fn,
                )
            )
        return out

    executor = ThreadPoolExecutor(max_workers=workers)
    try:
        futures = [
            (
                ref,
                executor.submit(
                    verify_reference,
                    ref,
                    cache=cache,
                    use_cache=use_cache,
                    max_retries=max_retries,
                    timeout=timeout,
                    sleep_fn=sleep_fn,
                ),
            )
            for ref in refs
        ]
        results: list[ReferenceCheckResult] = []
        for ref, fut in futures:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                fut.cancel()
                results.append(_timeout_result(ref))
                continue
            try:
                results.append(fut.result(timeout=remaining))
            except Exception:
                fut.cancel()
                results.append(_timeout_result(ref))
        return results
    finally:
        executor.shutdown(wait=False, cancel_futures=True)
