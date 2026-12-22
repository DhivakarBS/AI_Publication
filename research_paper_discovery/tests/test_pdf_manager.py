from pdf_manager.pdf_processor import process_paper_pdf


# Publicly accessible research paper:
# Attention Is All You Need
paper = {
    "title": "Attention Is All You Need",
    "doi": None,
    "pdf_url": "https://arxiv.org/pdf/1706.03762"
}

print("\nTesting PDF Manager...")
print("=" * 50)

result = process_paper_pdf(paper)

print("\nPDF PROCESSING RESULT")
print("=" * 50)

print("Title:", result["title"])
print("Download Status:", result["pdf_download_status"])
print("PDF Path:", result["pdf_path"])
print("PDF URL:", result["pdf_source_url"])
print("Validation:", result["pdf_validation_message"])

print("=" * 50)

if result["pdf_download_status"] == "downloaded":
    print("SUCCESS: PDF downloaded and validated.")
else:
    print("PDF processing was not successful.")