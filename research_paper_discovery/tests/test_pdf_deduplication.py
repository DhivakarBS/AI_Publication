
from pathlib import Path
from unittest.mock import patch

from pdf_manager.pdf_downloader import download_pdf, create_filename


test_dir = Path("data/test_pdf_deduplication")
test_dir.mkdir(parents=True, exist_ok=True)

# Use the same valid PDF content for both simulated downloads.
sample_pdf = (
    b"%PDF-1.4\n"
    b"1 0 obj\n"
    b"<< /Type /Catalog >>\n"
    b"endobj\n"
    b"%%EOF"
)

paper_a = {
    "title": "Fake News Detection",
    "doi": "10.1000/test-a"
}

paper_b = {
    "title": "Fake News Detection",
    "doi": "10.1000/test-b"
}


class MockResponse:

    headers = {"Content-Type": "application/pdf"}

    def raise_for_status(self):
        pass

    def iter_content(self, chunk_size):
        yield sample_pdf

    def close(self):
        pass


try:
    with patch(
        "pdf_manager.pdf_downloader.requests.get",
        return_value=MockResponse()
    ):

        path_a = download_pdf(
            "https://example.com/a.pdf",
            paper_a,
            output_dir=str(test_dir)
        )

        path_b = download_pdf(
            "https://example.com/b.pdf",
            paper_b,
            output_dir=str(test_dir)
        )

    print("\nFirst PDF:", path_a)
    print("Second PDF:", path_b)

    print(
        "\nBoth records use the same file:",
        Path(path_a).resolve() == Path(path_b).resolve()
    )

    print(
        "Number of stored PDFs:",
        len(list(test_dir.glob("*.pdf")))
    )

finally:
    for file in test_dir.glob("*"):
        file.unlink()

    test_dir.rmdir()

    print("\nTemporary test files cleaned up.")

