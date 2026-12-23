
import hashlib
import re
from pathlib import Path

import requests


MAX_FILE_SIZE = 50 * 1024 * 1024  # 50 MB


def create_filename(paper):
    title = paper.get("title") or "untitled_paper"

    safe_title = re.sub(r'[<>:"/\\|?*]', "", title)
    safe_title = re.sub(r"\s+", "_", safe_title.strip())
    safe_title = safe_title[:100] or "untitled_paper"

    identifier = paper.get("doi") or title

    unique_id = hashlib.sha256(
        identifier.encode("utf-8")
    ).hexdigest()[:12]

    return f"{safe_title}_{unique_id}.pdf"


def calculate_file_hash(file_path):
    """Calculate the SHA-256 hash of a file's contents."""

    sha256 = hashlib.sha256()

    with open(file_path, "rb") as file:
        for chunk in iter(lambda: file.read(8192), b""):
            sha256.update(chunk)

    return sha256.hexdigest()


def find_duplicate_pdf(file_hash, output_dir):
    """Find an existing PDF with identical contents."""

    for existing_file in Path(output_dir).glob("*.pdf"):

        try:
            existing_hash = calculate_file_hash(existing_file)

            if existing_hash == file_hash:
                return existing_file

        except OSError:
            continue

    return None


def download_pdf(pdf_url, paper, output_dir="data/papers"):
    """Download a PDF and reuse an existing identical file."""

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    filename = create_filename(paper)
    file_path = output_path / filename
    temporary_path = file_path.with_suffix(".part")

    try:
        response = requests.get(
            pdf_url,
            stream=True,
            timeout=(10, 60),
            headers={"User-Agent": "ResearchPaperDiscovery/1.0"}
        )

        response.raise_for_status()

        content_type = response.headers.get(
            "Content-Type", ""
        ).lower()

        if "text/html" in content_type:
            raise ValueError("The URL returned an HTML page, not a PDF.")

        content_length = response.headers.get("Content-Length")

        if content_length and int(content_length) > MAX_FILE_SIZE:
            raise ValueError("PDF exceeds the 50 MB download limit.")

        total_size = 0
        first_chunk = True

        with open(temporary_path, "wb") as file:

            for chunk in response.iter_content(chunk_size=8192):

                if not chunk:
                    continue

                if first_chunk:
                    if not chunk.startswith(b"%PDF-"):
                        raise ValueError(
                            "Downloaded content is not a valid PDF."
                        )

                    first_chunk = False

                total_size += len(chunk)

                if total_size > MAX_FILE_SIZE:
                    raise ValueError(
                        "PDF exceeds the 50 MB download limit."
                    )

                file.write(chunk)

        if first_chunk:
            raise ValueError("The downloaded file is empty.")

        # Calculate hash of the newly downloaded PDF.
        new_file_hash = calculate_file_hash(temporary_path)

        # Check whether identical content already exists.
        duplicate_file = find_duplicate_pdf(
            new_file_hash,
            output_path
        )

        if duplicate_file:
            temporary_path.unlink()

            print(
                "Identical PDF already exists. Reusing:",
                duplicate_file.name
            )

            return str(duplicate_file)

        # No duplicate found: save the new PDF.
        temporary_path.replace(file_path)

        print("New PDF saved:", file_path.name)

        return str(file_path)

    except Exception:
        if temporary_path.exists():
            temporary_path.unlink()

        raise

    finally:
        if "response" in locals():
            response.close()
