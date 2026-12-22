import requests

OPENALEX_URL = "https://api.openalex.org/works"
BATCH_SIZE = 100


def reconstruct_abstract(inverted_index):
    """Convert OpenAlex abstract index into readable text."""

    if not inverted_index:
        return "Abstract not available"

    words = {}

    for word, positions in inverted_index.items():
        for position in positions:
            words[position] = word

    return " ".join(words[position] for position in sorted(words))


def search_papers(
    topic,
    limit=500,
    start_year=None,
    end_year=None,
    open_access_only=False
):
    """Retrieve OpenAlex records using page-based pagination."""

    all_results = []
    page = 1

    params = {
        "search.title_abstract_keywords": topic,
        "per_page": BATCH_SIZE
    }

    filters = []

    if start_year and end_year:
        filters.append(
            f"publication_year:{start_year}-{end_year}"
        )
    elif start_year:
        filters.append(
            f"publication_year:>{start_year - 1}"
        )
    elif end_year:
        filters.append(
            f"publication_year:<{end_year + 1}"
        )

    if open_access_only:
        filters.append("open_access.is_oa:true")

    if filters:
        params["filter"] = ",".join(filters)

    while len(all_results) < limit:

        params["page"] = page

        try:
            response = requests.get(
                OPENALEX_URL,
                params=params,
                timeout=30
            )

            response.raise_for_status()
            data = response.json()

            batch = data.get("results", [])

            if not batch:
                break

            all_results.extend(batch)

            print(
                f"OpenAlex page {page}: "
                f"{len(batch)} records retrieved"
            )

            if len(batch) < BATCH_SIZE:
                break

            total_available = data.get("meta", {}).get("count", 0)

            if page * BATCH_SIZE >= total_available:
                break

            page += 1

        except requests.exceptions.RequestException as error:
            print("OpenAlex API error:", error)
            break

    return all_results[:limit]


def format_openalex_paper(paper):

    authors = []

    for authorship in paper.get("authorships", []):
        author = authorship.get("author", {})
        name = author.get("display_name")

        if name:
            authors.append(name)

    primary_location = paper.get("primary_location") or {}
    source = primary_location.get("source") or {}
    venue = source.get("display_name")

    open_access = paper.get("open_access") or {}
    best_oa_location = paper.get("best_oa_location") or {}

    return {
        "title": paper.get("title"),
        "doi": paper.get("doi"),
        "year": paper.get("publication_year"),
        "authors": authors,
        "venue": venue,
        "is_oa": open_access.get("is_oa"),
        "oa_status": open_access.get("oa_status"),
        "pdf_url": best_oa_location.get("pdf_url"),
        "landing_page_url": primary_location.get("landing_page_url"),
        "abstract": reconstruct_abstract(
            paper.get("abstract_inverted_index")
        )
    }


def search_formatted_papers(
    topic,
    limit=500,
    start_year=None,
    end_year=None,
    open_access_only=False
):

    raw_papers = search_papers(
        topic=topic,
        limit=limit,
        start_year=start_year,
        end_year=end_year,
        open_access_only=open_access_only
    )

    return [
        format_openalex_paper(paper)
        for paper in raw_papers
    ]
