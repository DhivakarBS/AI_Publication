
import requests

CROSSREF_API_URL = "https://api.crossref.org/works"
BATCH_SIZE = 100


def search_papers(topic, limit=500, start_year=None, end_year=None):

    all_results = []
    cursor = "*"

    params = {
        "query.bibliographic": topic,
        "rows": BATCH_SIZE
    }

    filters = []

    if start_year and end_year:
        filters.append(
            f"from-pub-date:{start_year}-01-01"
        )
        filters.append(
            f"until-pub-date:{end_year}-12-31"
        )
    elif start_year:
        filters.append(
            f"from-pub-date:{start_year}-01-01"
        )
    elif end_year:
        filters.append(
            f"until-pub-date:{end_year}-12-31"
        )

    if filters:
        params["filter"] = ",".join(filters)

    headers = {
        "User-Agent": "ResearchPaperDiscovery/1.0"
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

            all_results.extend(batch)

            print(
                f"Crossref batch: "
                f"{len(batch)} records retrieved"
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
        "pdf_url": None,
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
