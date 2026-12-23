
from pathlib import Path

from pdf_manager.pdf_finder import find_pdf_url
from pdf_manager.pdf_downloader import (
    download_pdf,
    create_filename,
    calculate_file_hash
)
from pdf_manager.pdf_validator import validate_pdf


def process_paper_pdf(paper):
    """Reuse, download and validate PDFs using content-based deduplication."""

    output_dir = Path("data/papers")
    output_dir.mkdir(parents=True, exist_ok=True)

    stored_path = paper.get("pdf_path")
    expected_path = output_dir / create_filename(paper)

    existing_paths = []

    if stored_path:
        existing_paths.append(Path(stored_path))

    if expected_path not in existing_paths:
        existing_paths.append(expected_path)

    # Check previously downloaded files.
    for existing_path in existing_paths:

        if existing_path.is_file():

            is_valid, message = validate_pdf(str(existing_path))

            if is_valid:
                paper["pdf_path"] = str(existing_path)
                paper["pdf_download_status"] = "downloaded"
                paper["pdf_content_hash"] = calculate_file_hash(
                    existing_path
                )
                paper["pdf_validation_message"] = (
                    "Existing local PDF reused. " + message
                )

                print(f"Already downloaded: {paper.get('title')}")
                return paper

            existing_path.unlink(missing_ok=True)

            paper["pdf_path"] = None
            paper["pdf_download_status"] = "invalid"
            paper["pdf_content_hash"] = None
            paper["pdf_validation_message"] = message

    # Find a downloadable PDF.
    pdf_url = find_pdf_url(paper)

    if not pdf_url:
        if paper.get("pdf_download_status") != "invalid":
            paper["pdf_download_status"] = "not_available"
            paper["pdf_validation_message"] = (
                "No direct PDF URL was provided by the source."
            )

        return paper

    paper["pdf_source_url"] = pdf_url

    try:
        file_path = download_pdf(pdf_url, paper)

        is_valid, message = validate_pdf(file_path)

        if not is_valid:
            Path(file_path).unlink(missing_ok=True)

            paper["pdf_path"] = None
            paper["pdf_download_status"] = "invalid"
            paper["pdf_content_hash"] = None
            paper["pdf_validation_message"] = message

            return paper

        paper["pdf_path"] = file_path
        paper["pdf_download_status"] = "downloaded"
        paper["pdf_content_hash"] = calculate_file_hash(file_path)
        paper["pdf_validation_message"] = message

        print(f"PDF ready: {paper.get('title')}")

    except Exception as error:
        paper["pdf_path"] = None
        paper["pdf_download_status"] = "failed"
        paper["pdf_content_hash"] = None
        paper["pdf_validation_message"] = str(error)

    return paper
