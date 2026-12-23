
import hashlib
import uuid

from database.paper_repository import save_paper
from database.connection import get_connection


test_title = f"Repository Integration Test {uuid.uuid4()}"

test_paper = {
    "title": test_title,
    "doi": None,
    "year": 2026,
    "authors": ["Test Author"],
    "venue": "Test Journal",
    "landing_page_url": "https://example.com/test",
    "is_oa": True,
    "pdf_source_url": None,
    "pdf_path": None,
    "pdf_content_hash": hashlib.sha256(
        b"repository integration test"
    ).hexdigest(),
    "pdf_download_status": "downloaded",
    "pdf_validation_message": "Test record",
    "source": "IntegrationTest"
}

try:
    # Save the sample paper.
    paper_id = save_paper(test_paper)

    print("Paper saved successfully. ID:", paper_id)

    # Verify the saved data.
    with get_connection() as conn:
        with conn.cursor() as cursor:

            cursor.execute(
                """
                SELECT title, pdf_content_hash,
                       pdf_download_status
                FROM papers
                WHERE id = %s
                """,
                (paper_id,)
            )

            result = cursor.fetchone()

            print("\nSaved paper details:")
            print("Title:", result[0])
            print("PDF hash:", result[1])
            print("PDF status:", result[2])

            cursor.execute(
                """
                SELECT source_name
                FROM paper_sources
                WHERE paper_id = %s
                """,
                (paper_id,)
            )

            print("Sources:", cursor.fetchall())

finally:
    # Remove only this temporary test record.
    with get_connection() as conn:
        with conn.cursor() as cursor:
            cursor.execute(
                "DELETE FROM papers WHERE title = %s",
                (test_title,)
            )

    print("\nTemporary test record cleaned up.")
