
import os
import requests
from dotenv import load_dotenv

load_dotenv()

API_URL = "https://api.semanticscholar.org/graph/v1/paper/search"

API_KEY = os.getenv("SEMANTIC_SCHOLAR_API_KEY")

FIELDS = [
    "paperId",
    "title",
    "abstract",
    "year",
    "authors",
    "venue",
    "externalIds",
    "openAccessPdf",
    "publicationDate",
    "citationCount",
    "url"
]


def search_papers(
    topic,
    limit=20,
    start_year=None,
    end_year=None
):
    """
    Search Semantic Scholar for research papers.
    """

    params = {
        "query": topic,
        "limit": min(limit, 100),
        "fields": ",".join(FIELDS)
    }

    headers = {}

    if API_KEY:
        headers["x-api-key"] = API_KEY

    try:
        response = requests.get(
            API_URL,
            params=params,
            headers=headers,
            timeout=30
        )

        response.raise_for_status()

        papers = response.json().get("data", [])

        # Apply publication year filtering
        if start_year:
            papers = [
                paper for paper in papers
                if paper.get("year")
                and paper["year"] >= start_year
            ]

        if end_year:
            papers = [
                paper for paper in papers
                if paper.get("year")
                and paper["year"] <= end_year
            ]

        return papers

    except requests.exceptions.RequestException as error:
        print("Semantic Scholar API error:", error)
        return []


def format_paper(paper):
    """
    Convert Semantic Scholar response into common metadata format.
    """

    authors = [
        author.get("name")
        for author in paper.get("authors", [])
        if author.get("name")
    ]

    external_ids = paper.get("externalIds") or {}

    doi = external_ids.get("DOI")

    pdf_info = paper.get("openAccessPdf") or {}

    return {
        "title": paper.get("title"),
        "doi": doi,
        "year": paper.get("year"),
        "authors": authors,
        "venue": paper.get("venue"),
        "is_oa": bool(pdf_info.get("url")),
        "oa_status": "available" if pdf_info.get("url") else None,
        "pdf_url": pdf_info.get("url"),
        "landing_page_url": paper.get("url"),
        "abstract": paper.get("abstract"),
        "citation_count": paper.get("citationCount"),
        "source": "Semantic Scholar",
        "source_id": paper.get("paperId")
    }


def search_formatted_papers(
    topic,
    limit=20,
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
        format_paper(paper)
        for paper in raw_papers
    ]


def display_papers(papers):

    for index, paper in enumerate(papers, start=1):

        print(f"\n{'=' * 60}")
        print(f"Paper {index}")
        print(f"{'=' * 60}")

        print("Title:", paper.get("title"))
        print("DOI:", paper.get("doi"))
        print("Year:", paper.get("year"))
        print("Authors:", ", ".join(paper.get("authors", [])))
        print("Venue:", paper.get("venue"))
        print("Open Access:", paper.get("is_oa"))
        print("PDF URL:", paper.get("pdf_url"))
        print("Landing Page:", paper.get("landing_page_url"))
        print("Abstract:", paper.get("abstract"))


if __name__ == "__main__":

    topic = input("Enter research topic: ").strip()

    if not topic:
        topic = "machine learning"

    papers = search_formatted_papers(
        topic=topic,
        limit=5
    )

    print(f"\nTotal papers retrieved: {len(papers)}")

    display_papers(papers)

