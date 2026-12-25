import os
import re

from dotenv import load_dotenv
import requests

load_dotenv()

CROSSREF_API_URL = "https://api.crossref.org/works"
BATCH_SIZE = 100
DEFAULT_FROM_YEAR = 2018

_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
    "in", "into", "is", "it", "of", "on", "or", "that", "the", "this",
    "to", "using", "via", "with",
})


def _extract_topic_terms(topic):
    """Extract unique meaningful terms from the topic query (excluding stopwords)."""
    tokens = re.findall(r"[a-z0-9]+", (topic or "").lower())
    return list(dict.fromkeys(t for t in tokens if len(t) >= 2 and t not in _STOPWORDS))


def _is_relevant_paper(paper, topic_terms):
    """Require at least 2 meaningful topic terms (or all terms if query has < 2)."""
    if not topic_terms:
        return True
    required = min(2, len(topic_terms))
    title_list = paper.get("title") or []
    title = title_list[0] if title_list else ""
    abstract = paper.get("abstract") or ""
    haystack = re.sub(r"<[^>]+>", " ", f"{title} {abstract}").lower()
    haystack_tokens = set(re.findall(r"[a-z0-9]+", haystack))
    matches = sum(1 for term in topic_terms if term in haystack_tokens)
    return matches >= required


def _extract_pdf_url(paper):
    """Return a Crossref link ONLY if content-type is application/pdf or URL ends in .pdf."""
    for link in paper.get("link") or []:
        if not isinstance(link, dict):
            continue
        url = (link.get("URL") or "").strip()
        ctype = (link.get("content-type") or "").strip().lower()
        if not url:
            continue
        if ctype == "application/pdf" or url.lower().split("?", 1)[0].endswith(".pdf"):
            return url
    return None


def search_papers(topic, limit=500, start_year=None, end_year=None):

    all_results = []
    cursor = "*"
    topic_terms = _extract_topic_terms(topic)

    params = {
        "query.bibliographic": topic,
        "rows": BATCH_SIZE,
        "sort": "relevance",
    }

    filters = []

    if start_year and end_year:
        filters.append(f"from-pub-date:{start_year}-01-01")
        filters.append(f"until-pub-date:{end_year}-12-31")
    elif start_year:
        filters.append(f"from-pub-date:{start_year}-01-01")
    elif end_year:
        filters.append(f"until-pub-date:{end_year}-12-31")
    else:
        # Restrict unconstrained searches to recent years for modern CS/AI relevance.
        filters.append(f"from-pub-date:{DEFAULT_FROM_YEAR}-01-01")

    if filters:
        params["filter"] = ",".join(filters)

    mailto = (os.getenv("CROSSREF_MAILTO") or os.getenv("OPENALEX_EMAIL") or "").strip()
    headers = {
        "User-Agent": (
            f"ResearchPaperDiscovery/1.0 (mailto:{mailto})"
            if mailto
            else "ResearchPaperDiscovery/1.0"
        )
    }

    while len(all_results) < limit:

        params["cursor"] = cursor

        try:
            response = requests.get(
                CROSSREF_API_URL,
                params=params,
                headers=headers,
                timeout=30
            )

            response.raise_for_status()

            data = response.json()
            message = data.get("message", {})
            batch = message.get("items", [])

            if not batch:
                break

            relevant_batch = [
                item for item in batch
                if _is_relevant_paper(item, topic_terms)
            ]
            all_results.extend(relevant_batch)

            print(
                f"Crossref batch: {len(batch)} retrieved, "
                f"{len(relevant_batch)} relevant kept"
            )

            if len(batch) < BATCH_SIZE:
                break

            next_cursor = message.get("next-cursor")
            if not next_cursor:
                break

            cursor = next_cursor

        except requests.exceptions.RequestException as error:
            print("Crossref API error:", error)
            break

    return all_results[:limit]


def format_crossref_paper(paper):

    title_list = paper.get("title", [])
    title = title_list[0] if title_list else "Unknown Title"

    doi = paper.get("DOI")

    if doi:
        doi = f"https://doi.org/{doi}"

    authors = []

    for author in paper.get("author", []):
        given = author.get("given", "")
        family = author.get("family", "")

        full_name = f"{given} {family}".strip()

        if full_name:
            authors.append(full_name)

    year = None

    for date_field in [
        "published-print",
        "published-online",
        "issued"
    ]:
        date_parts = (
            paper.get(date_field, {})
            .get("date-parts", [])
        )

        if date_parts and date_parts[0]:
            year = date_parts[0][0]
            break

    venue_list = paper.get("container-title", [])
    venue = venue_list[0] if venue_list else None

    return {
        "title": title,
        "doi": doi,
        "year": year,
        "authors": authors,
        "venue": venue,
        "is_oa": None,
        "oa_status": None,
        "pdf_url": _extract_pdf_url(paper),
        "landing_page_url": paper.get("URL"),
        "abstract": paper.get("abstract")
    }


def search_formatted_papers(
    topic,
    limit=500,
    start_year=None,
    end_year=None
):

    raw_papers = search_papers(
        topic=topic,
        limit=limit,
        start_year=start_year,
        end_year=end_year
    )

    return [
        format_crossref_paper(paper)
        for paper in raw_papers
    ]
