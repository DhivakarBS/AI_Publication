
import json

from database.connection import get_connection


def save_paper(paper):
    """Insert or update one paper and its source information."""

    doi = paper.get("doi")
    title = paper.get("title")

    if not title:
        raise ValueError("Paper title is required.")

    year = paper.get("year") or paper.get("publication_year")

    authors = paper.get("authors") or []

    if isinstance(authors, str):
        authors = [authors]

    landing_url = (
        paper.get("landing_page_url")
        or paper.get("landing_page")
        or paper.get("url")
    )

    sources = paper.get("sources") or []

    if isinstance(sources, str):
        sources = [sources]

    else:
        sources = list(sources)

    if paper.get("source"):
        sources.append(paper["source"])

    sources = list(dict.fromkeys(sources))

    with get_connection() as conn:
        with conn.cursor() as cursor:

            # Find an existing paper.
            if doi:
                cursor.execute(
                    "SELECT id FROM papers WHERE doi = %s",
                    (doi,)
                )
            else:
                cursor.execute(
                    """
                    SELECT id FROM papers
                    WHERE title = %s
                    AND publication_year IS NOT DISTINCT FROM %s
                    AND doi IS NULL
                    LIMIT 1
                    """,
                    (title, year)
                )

            existing = cursor.fetchone()

            values = (
                paper.get("abstract"),
                json.dumps(authors),
                paper.get("venue"),
                landing_url,
                paper.get("is_oa"),
                paper.get("pdf_source_url") or paper.get("pdf_url"),
                paper.get("pdf_path"),
                paper.get("pdf_content_hash"),
                paper.get("pdf_download_status", "not_processed"),
                paper.get("pdf_validation_message")
            )

            if existing:
                paper_id = existing[0]

                cursor.execute(
                    """
                    UPDATE papers SET
                        abstract = COALESCE(NULLIF(%s, ''), abstract),
                        authors = CASE
                            WHEN %s::jsonb = '[]'::jsonb
                            THEN authors ELSE %s::jsonb END,
                        venue = COALESCE(NULLIF(%s, ''), venue),
                        landing_url = COALESCE(NULLIF(%s, ''), landing_url),
                        is_open_access = COALESCE(%s, is_open_access),
                        pdf_source_url = COALESCE(NULLIF(%s, ''), pdf_source_url),
                        pdf_path = COALESCE(NULLIF(%s, ''), pdf_path),
                        pdf_content_hash = COALESCE(%s, pdf_content_hash),
                        pdf_download_status = %s,
                        pdf_validation_message = %s,
                        updated_at = CURRENT_TIMESTAMP
                    WHERE id = %s
                    """,
                    (
                        values[0], values[1], values[1],
                        values[2], values[3], values[4],
                        values[5], values[6], values[7],
                        values[8], values[9], paper_id
                    )
                )

            else:
                cursor.execute(
                    """
                    INSERT INTO papers (
                        doi, title, abstract, publication_year,
                        authors, venue, landing_url, is_open_access,
                        pdf_source_url, pdf_path, pdf_content_hash,
                        pdf_download_status, pdf_validation_message
                    )
                    VALUES (
                        %s, %s, %s, %s, %s::jsonb, %s,
                        %s, %s, %s, %s, %s, %s, %s
                    )
                    RETURNING id
                    """,
                    (
                        doi, title, values[0], year, values[1],
                        values[2], values[3], values[4], values[5],
                        values[6], values[7], values[8], values[9]
                    )
                )

                paper_id = cursor.fetchone()[0]

            # Save source provenance.
            for source in sources:
                cursor.execute(
                    """
                    INSERT INTO paper_sources (
                        paper_id, source_name, source_url
                    )
                    VALUES (%s, %s, %s)
                    ON CONFLICT (paper_id, source_name)
                    DO UPDATE SET
                        source_url = COALESCE(
                            EXCLUDED.source_url,
                            paper_sources.source_url
                        )
                    """,
                    (paper_id, source, landing_url)
                )

    return paper_id


def save_papers(papers):
    """Save multiple papers and return the number processed."""

    saved_count = 0

    for paper in papers:
        save_paper(paper)
        saved_count += 1

    return saved_count
