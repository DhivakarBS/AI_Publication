from pathlib import Path
from pypdf import PdfReader


def validate_pdf(file_path):
    path = Path(file_path)

    if not path.exists():
        return False, "File does not exist."

    if path.stat().st_size == 0:
        return False, "File is empty."

    try:
        with open(path, "rb") as file:
            header = file.read(5)

        if header != b"%PDF-":
            return False, "Invalid PDF file signature."

        reader = PdfReader(str(path), strict=False)

        if reader.is_encrypted:
            return False, "PDF is encrypted and cannot be read."

        page_count = len(reader.pages)

        if page_count == 0:
            return False, "PDF contains no pages."

        return True, f"Valid PDF with {page_count} pages."

    except Exception as error:
        return False, f"PDF validation failed: {error}"