
from discovery.openalex import search_formatted_papers as search_openalex
from discovery.crossref import search_formatted_papers as search_crossref
from discovery.openreview import search_formatted_papers as search_openreview

from pdf_manager.pdf_processor import process_paper_pdf
from discovery.deduplication import remove_duplicates
from database.paper_repository import save_papers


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
    limit=500,
    start_year=None,
    end_year=None,
    open_access_only=False
):
    """
    Discover academic papers from multiple sources,
    deduplicate, process PDFs and save to PostgreSQL.
    """

    all_papers = []

    sources = [
        ("OpenAlex", search_openalex),
        ("Crossref", search_crossref),
        ("OpenReview", search_openreview)
    ]

    print("\nStarting academic paper discovery...")
    print("Target unique papers:", limit)

    # Retrieve records from every source
    for source_name, search_function in sources:

        print(f"\nSearching {source_name}...")

        try:

            if source_name == "OpenAlex":
                papers = search_function(
                    topic=topic,
                    limit=limit,
                    start_year=start_year,
                    end_year=end_year,
                    open_access_only=open_access_only
                )

            else:
                papers = search_function(
                    topic=topic,
                    limit=limit,
                    start_year=start_year,
                    end_year=end_year
                )

            if not isinstance(papers, list):
                papers = []

            for paper in papers:
                paper["source"] = source_name

            print(
                f"{source_name}: "
                f"{len(papers)} records retrieved"
            )

            all_papers.extend(papers)

        except Exception as error:
            print(f"{source_name} failed: {error}")
            print("Continuing with other sources...")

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
