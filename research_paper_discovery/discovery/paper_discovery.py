
import math

from discovery.openalex import search_formatted_papers as search_openalex
from discovery.crossref import search_formatted_papers as search_crossref
from discovery.openreview import search_formatted_papers as search_openreview

from pdf_manager.pdf_processor import process_paper_pdf
from discovery.deduplication import remove_duplicates
from database.paper_repository import save_papers

STANDARD_VENUES = (
    "openreview",
    "arxiv",
    "ieee",
    "acm",
    "springer",
    "nature",
    "neurips",
    "iclr",
    "icml",
    "acl",
    "cvpr",
)


def compute_quality_score(paper):
    """Rank papers boosting standard CS/AI venues, PDF availability, citations, and recency."""
    score = 0.0

    # (a) Standard venues / preprints
    venue_haystack = " ".join(
        str(paper.get(field) or "")
        for field in ("venue", "source", "landing_page_url")
    ).lower()
    if any(token in venue_haystack for token in STANDARD_VENUES):
        score += 3.0

    # (b) Valid downloadable PDF URL
    if (paper.get("pdf_url") or "").strip():
        score += 4.0

    # (c) Citation count (log-scaled) + recency
    try:
        citations = max(0, int(paper.get("cited_by_count") or 0))
    except (ValueError, TypeError):
        citations = 0
    score += min(5.0, math.log1p(citations) * 0.8)

    try:
        year = int(paper.get("year") or 0)
    except (ValueError, TypeError):
        year = 0
    if year >= 2022:
        score += 2.0
    elif year >= 2019:
        score += 1.0

    return round(score, 4)


def apply_filters(
    papers,
    start_year=None,
    end_year=None,
    open_access_only=False
):
    """Apply common filters across all academic sources."""

    filtered_papers = []

    for paper in papers:

        year = paper.get("year")

        if start_year is not None or end_year is not None:

            if year is None:
                continue

            try:
                year = int(year)
            except (ValueError, TypeError):
                continue

            if start_year is not None and year < start_year:
                continue

            if end_year is not None and year > end_year:
                continue

        if open_access_only and paper.get("is_oa") is not True:
            continue

        filtered_papers.append(paper)

    return filtered_papers


def discover_papers(
    topic,
    limit=30,
    start_year=None,
    end_year=None,
    open_access_only=False,
    top_institutions_only=False,
    min_citations=None,
):
    """
    Discover academic papers from multiple sources,
    deduplicate, process PDFs and save to PostgreSQL.
    """

    all_papers = []

    print("\nStarting academic paper discovery...")
    print("Target unique papers:", limit)

    # Re-balanced quotas: OpenAlex + OpenReview provide the majority of candidates;
    # Crossref acts as a smaller fallback only when fewer than `limit` papers are found.
    openalex_limit = max(10, int(math.ceil(limit * 0.7)))
    openreview_limit = max(10, int(math.ceil(limit * 0.5)))
    print(f"Source caps: OpenAlex={openalex_limit}, OpenReview={openreview_limit} (Crossref=fallback)")

    primary_sources = [
        ("OpenAlex", search_openalex, openalex_limit),
        ("OpenReview", search_openreview, openreview_limit),
    ]

    for source_name, search_function, source_limit in primary_sources:
        print(f"\nSearching {source_name}...")
        try:
            if source_name == "OpenAlex":
                papers = search_function(
                    topic=topic,
                    limit=source_limit,
                    start_year=start_year,
                    end_year=end_year,
                    open_access_only=open_access_only,
                    min_citations=min_citations,
                    top_institutions_only=top_institutions_only,
                )
            else:
                papers = search_function(
                    topic=topic,
                    limit=source_limit,
                    start_year=start_year,
                    end_year=end_year,
                )

            if not isinstance(papers, list):
                papers = []

            for paper in papers:
                paper["source"] = source_name

            print(f"{source_name}: {len(papers)} records retrieved")
            all_papers.extend(papers)
        except Exception as error:
            print(f"{source_name} failed: {error}")
            print("Continuing with other sources...")

    # Check primary yield before invoking Crossref fallback.
    primary_filtered = apply_filters(
        all_papers,
        start_year=start_year,
        end_year=end_year,
        open_access_only=open_access_only,
    )
    primary_unique = remove_duplicates(primary_filtered)

    if len(primary_unique) < limit:
        gap = limit - len(primary_unique)
        crossref_limit = max(5, min(gap * 2, limit))
        print(f"\nPrimary sources yielded {len(primary_unique)}/{limit}; querying Crossref fallback (cap={crossref_limit})...")
        try:
            cr_papers = search_crossref(
                topic=topic,
                limit=crossref_limit,
                start_year=start_year,
                end_year=end_year,
            )
            if not isinstance(cr_papers, list):
                cr_papers = []
            for paper in cr_papers:
                paper["source"] = "Crossref"
            print(f"Crossref: {len(cr_papers)} records retrieved")
            all_papers.extend(cr_papers)
        except Exception as error:
            print(f"Crossref failed: {error}")
    else:
        print(f"\nPrimary sources satisfied target ({len(primary_unique)}/{limit}); skipping Crossref fallback.")

    print("\n" + "=" * 60)
    print("DISCOVERY SUMMARY")
    print("=" * 60)

    print("Total records retrieved:", len(all_papers))

    # Apply common filters
    filtered_papers = apply_filters(
        all_papers,
        start_year=start_year,
        end_year=end_year,
        open_access_only=open_access_only
    )

    print("Records after filtering:", len(filtered_papers))

    # Deduplicate records
    unique_papers = remove_duplicates(filtered_papers)

    print("Records after deduplication:", len(unique_papers))

    # Rank final deduplicated records by quality score (venue + PDF + citations + recency)
    unique_papers.sort(key=compute_quality_score, reverse=True)

    # Keep the requested number of unique records
    unique_papers = unique_papers[:limit]

    print("Final records selected:", len(unique_papers))

    # Process PDFs
    print("\nStarting PDF processing...")

    downloaded_count = 0
    failed_count = 0
    unavailable_count = 0

    for index, paper in enumerate(unique_papers, start=1):

        print(
            f"\nProcessing PDF {index}/{len(unique_papers)}: "
            f"{paper.get('title')}"
        )

        try:
            process_paper_pdf(paper)

        except Exception as error:
            print("PDF processing error:", error)
            paper["pdf_download_status"] = "failed"

        status = paper.get(
            "pdf_download_status",
            "unavailable"
        )

        if status == "downloaded":
            downloaded_count += 1

        elif status in ["failed", "invalid"]:
            failed_count += 1

        else:
            unavailable_count += 1

    print("\n" + "=" * 60)
    print("PDF PROCESSING SUMMARY")
    print("=" * 60)

    print("Successfully downloaded:", downloaded_count)
    print("Failed or invalid:", failed_count)
    print("PDF unavailable:", unavailable_count)

    # Save records to PostgreSQL
    print("\nSaving papers to PostgreSQL...")

    saved_count = save_papers(unique_papers)

    print(
        f"Successfully saved/updated {saved_count} "
        "papers in PostgreSQL."
    )

    return unique_papers


def display_papers(papers):

    for index, paper in enumerate(papers, start=1):

        print("\n" + "=" * 60)
        print(f"PAPER {index}")
        print("=" * 60)

        print("Title:", paper.get("title"))
        print("DOI:", paper.get("doi"))
        print("Year:", paper.get("year"))

        print(
            "Authors:",
            ", ".join(paper.get("authors") or [])
        )

        print("Venue:", paper.get("venue"))

        print(
            "Sources:",
            paper.get("sources", [paper.get("source")])
        )

        print("Open Access:", paper.get("is_oa"))
        print("PDF URL:", paper.get("pdf_url"))
        print("PDF Status:", paper.get("pdf_download_status"))
        print("Landing Page:", paper.get("landing_page_url"))
        print("Abstract:", (paper.get("abstract") or "")[:300])
