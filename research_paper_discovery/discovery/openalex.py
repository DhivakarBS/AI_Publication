import os
import time

from dotenv import load_dotenv
import requests

load_dotenv()

OPENALEX_URL = "https://api.openalex.org/works"
BATCH_SIZE = 50
MAX_RETRIES = 3
PAGE_SLEEP_SECONDS = 0.3

# Verified OpenAlex institution IDs for top CS/AI universities.
TOP_INSTITUTION_IDS = {
    "MIT": "I63966007",
    "Stanford": "I97018004",
    "CMU": "I74973139",
    "UC Berkeley": "I95457486",
    "Oxford": "I40120149",
    "Cambridge": "I241749",
    "ETH Zurich": "I35440088",
    "University of Toronto": "I185261750",
}


def _build_polite_headers():
    email = (os.getenv("OPENALEX_EMAIL") or "").strip()
    if email:
        return {"User-Agent": f"ResearchPaperDiscovery/1.0 (mailto:{email})"}
    return {"User-Agent": "ResearchPaperDiscovery/1.0 (mailto:research-discovery@example.com)"}


def _parse_retry_after(response, attempt):
    header = response.headers.get("Retry-After")
    if header:
        try:
            return min(60.0, max(0.5, float(header)))
        except ValueError:
            pass
    return min(30.0, 2.0 * (2 ** (attempt - 1)))


def _request_page(params, headers):
    """Fetch one OpenAlex page with exponential backoff on HTTP 429 / 5xx."""
    last_response = None
    for attempt in range(1, MAX_RETRIES + 1):
        response = requests.get(
            OPENALEX_URL,
            params=params,
            headers=headers,
            timeout=30,
        )
        last_response = response
        if response.status_code == 429 or response.status_code >= 500:
            if attempt >= MAX_RETRIES:
                return response
            wait = _parse_retry_after(response, attempt)
            print(
                f"OpenAlex HTTP {response.status_code}; retrying in {wait:.1f}s "
                f"(attempt {attempt + 1}/{MAX_RETRIES})..."
            )
            time.sleep(wait)
            continue
        return response
    return last_response


def reconstruct_abstract(inverted_index):
    """Convert OpenAlex abstract index into readable text."""

    if not inverted_index:
        return "Abstract not available"

    words = {}

    for word, positions in inverted_index.items():
        for position in positions:
            words[position] = word

    return " ".join(words[position] for position in sorted(words))


def _fetch_with_query_param(query_key, topic, limit, base_params, headers):
    """Paginate OpenAlex using either ``search.title_abstract_keywords`` or ``search``."""
    all_results = []
    page = 1
    hit_429 = False

    while len(all_results) < limit:
        params = dict(base_params)
        params[query_key] = topic
        params["page"] = page

        try:
            response = _request_page(params, headers)
            if response.status_code == 429:
                hit_429 = True
                print(f"OpenAlex HTTP 429 persisted for '{query_key}'.")
                break
            response.raise_for_status()
            data = response.json()

            batch = data.get("results", [])
            if not batch:
                break

            all_results.extend(batch)
            print(
                f"OpenAlex ({query_key}) page {page}: "
                f"{len(batch)} records retrieved"
            )

            if len(batch) < BATCH_SIZE:
                break

            total_available = data.get("meta", {}).get("count", 0)
            if page * BATCH_SIZE >= total_available:
                break

            page += 1
            time.sleep(PAGE_SLEEP_SECONDS)

        except requests.exceptions.RequestException as error:
            print("OpenAlex API error:", error)
            break

    return all_results[:limit], hit_429


def search_papers(
    topic,
    limit=500,
    start_year=None,
    end_year=None,
    open_access_only=False,
    min_citations=None,
    quality_sort=True,
    top_institutions_only=False,
):
    """Retrieve OpenAlex records with polite-pool headers, quality sorting, retries, and fallback."""
    headers = _build_polite_headers()
    base_params = {"per_page": BATCH_SIZE}

    if quality_sort:
        base_params["sort"] = "relevance_score:desc,cited_by_count:desc"

    email = (os.getenv("OPENALEX_EMAIL") or "").strip()
    if email:
        base_params["mailto"] = email

    api_key = (os.getenv("OPENALEX_API_KEY") or "").strip()
    if api_key:
        base_params["api_key"] = api_key

    filters = []
    if start_year and end_year:
        filters.append(f"publication_year:{start_year}-{end_year}")
    elif start_year:
        filters.append(f"publication_year:>{start_year - 1}")
    elif end_year:
        filters.append(f"publication_year:<{end_year + 1}")

    if open_access_only:
        filters.append("open_access.is_oa:true")

    if min_citations is not None and int(min_citations) > 0:
        filters.append(f"cited_by_count:>{int(min_citations) - 1}")

    if top_institutions_only:
        inst_filter = "|".join(TOP_INSTITUTION_IDS.values())
        filters.append(f"authorships.institutions.id:{inst_filter}")

    if filters:
        base_params["filter"] = ",".join(filters)

    results, hit_429 = _fetch_with_query_param(
        "search.title_abstract_keywords",
        topic,
        limit,
        base_params,
        headers,
    )

    if not results or hit_429:
        print("OpenAlex falling back to standard 'search' parameter...")
        fallback_results, _ = _fetch_with_query_param(
            "search",
            topic,
            limit,
            base_params,
            headers,
        )
        if fallback_results:
            return fallback_results

    return results


def format_openalex_paper(paper):

    authors = []
    institution_names = []
    seen_institutions = set()

    for authorship in paper.get("authorships", []):
        author = authorship.get("author", {})
        name = author.get("display_name")

        if name:
            authors.append(name)

        for inst in authorship.get("institutions") or []:
            inst_name = (inst.get("display_name") or "").strip()
            if inst_name and inst_name not in seen_institutions:
                seen_institutions.add(inst_name)
                institution_names.append(inst_name)

    primary_location = paper.get("primary_location") or {}
    source = primary_location.get("source") or {}
    venue = source.get("display_name")

    open_access = paper.get("open_access") or {}
    best_oa_location = paper.get("best_oa_location") or {}

    pdf_url = (
        best_oa_location.get("pdf_url")
        or primary_location.get("pdf_url")
        or open_access.get("oa_url")
    )

    return {
        "title": paper.get("title"),
        "doi": paper.get("doi"),
        "year": paper.get("publication_year"),
        "authors": authors,
        "venue": venue,
        "is_oa": open_access.get("is_oa"),
        "oa_status": open_access.get("oa_status"),
        "pdf_url": pdf_url,
        "landing_page_url": primary_location.get("landing_page_url"),
        "cited_by_count": int(paper.get("cited_by_count") or 0),
        "institution_names": institution_names,
        "abstract": reconstruct_abstract(
            paper.get("abstract_inverted_index")
        )
    }


def search_formatted_papers(
    topic,
    limit=500,
    start_year=None,
    end_year=None,
    open_access_only=False,
    min_citations=None,
    quality_sort=True,
    top_institutions_only=False,
):

    raw_papers = search_papers(
        topic=topic,
        limit=limit,
        start_year=start_year,
        end_year=end_year,
        open_access_only=open_access_only,
        min_citations=min_citations,
        quality_sort=quality_sort,
        top_institutions_only=top_institutions_only,
    )

    return [
        format_openalex_paper(paper)
        for paper in raw_papers
    ]
