
from pathlib import Path

from pdf_manager.pdf_processor import process_paper_pdf
from pdf_manager.pdf_downloader import create_filename


paper = {
    "title": "Attention Is All You Need",
    "doi": "10.48550/arXiv.1706.03762",
    "pdf_url": "https://arxiv.org/pdf/1706.03762"
}

# Check whether the expected PDF already exists.
expected_path = Path("data/papers") / create_filename(paper)

print("Expected local file:", expected_path)
print("File already exists:", expected_path.exists())

# Process the paper.
result = process_paper_pdf(paper)

print("\nRESULT")
print("Status:", result.get("pdf_download_status"))
print("PDF path:", result.get("pdf_path"))
print("Message:", result.get("pdf_validation_message"))
