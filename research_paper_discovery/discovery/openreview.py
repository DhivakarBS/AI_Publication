
import requests
from datetime import datetime, timezone

API_URL = "https://api2.openreview.net/notes/search"
BASE_URL = "https://openreview.net"

BATCH_SIZE = 100


def get_value(content, *keys):
    """Extract a value from OpenReview content fields."""

    if not isinstance(content, dict):
        return None

    for key in keys:
        value = content.get(key)

        if isinstance(value, dict):
            value = value.get("value")

        if value is not None:
            return value

    return None


def search_papers(topic, limit=500, start_year=None, end_year=None):

    all_results = []
    offset = 0
    total_available = None

    while len(all_results) < limit:

        params = {
            "term": topic,
            "content": "all",
            "source": "all",
            "limit": BATCH_SIZE,
            "offset": offset
        }

        try:
            response = requests.get(
                API_URL,
                params=params,
                timeout=30
            )

            response.raise_for_status()

            data = response.json()
            batch = data.get("notes", [])

            total_available = data.get("count", total_available)

            if not batch:
                break

            all_results.extend(batch)

            print(
                f"OpenReview offset {offset}: "
                f"{len(batch)} records retrieved"
            )

            offset += len(batch)

            if len(batch) < BATCH_SIZE:
                break

            if (
                total_available is not None
                and offset >= total_available
            ):
                break

        except requests.exceptions.RequestException as error:
            print("OpenReview API error:", error)
            break

    filtered_papers = []

    for paper in all_results:

        timestamp = paper.get("cdate")
        year = None

        if timestamp:
            year = datetime.fromtimestamp(
                timestamp / 1000,
                tz=timezone.utc
            ).year

        if start_year is not None:
            if year is None or year < start_year:
                continue

        if end_year is not None:
            if year is None or year > end_year:
                continue

        filtered_papers.append(paper)

    return filtered_papers[:limit]


def format_openreview_paper(note):

    content = note.get("content", {})

    title = get_value(content, "title")
    abstract = get_value(content, "abstract")
    authors = get_value(content, "authors", "author")

    if isinstance(authors, str):
        authors = [authors]

    if not isinstance(authors, list):
        authors = []

    authors = [
        author for author in authors
        if isinstance(author, str)
    ]

    timestamp = note.get("cdate")
    year = None

    if timestamp:
        year = datetime.fromtimestamp(
            timestamp / 1000,
            tz=timezone.utc
        ).year

    forum_id = note.get("forum") or note.get("id")

    venue = get_value(content, "venue", "venueid")
    doi = get_value(content, "doi")

    pdf_url = (
        f"{BASE_URL}/pdf?id={forum_id}"
        if forum_id else None
    )

    landing_page = (
        f"{BASE_URL}/forum?id={forum_id}"
        if forum_id else None
    )

    return {
        "title": title,
        "doi": doi,
        "year": year,
        "authors": authors,
        "venue": venue,
        "is_oa": True,
        "oa_status": "diamond",
        "pdf_url": pdf_url,
        "landing_page_url": landing_page,
        "abstract": abstract,
        "source": "OpenReview",
        "source_id": note.get("id")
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
        format_openreview_paper(paper)
        for paper in raw_papers
        if get_value(paper.get("content", {}), "title")
    ]
