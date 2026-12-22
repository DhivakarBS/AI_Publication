from urllib.parse import urlparse


def find_pdf_url(paper):
    """
    Returns a direct PDF URL supplied by a discovery source.
    Does not construct URLs or bypass paywalls.
    """

    pdf_url = paper.get("pdf_url")

    if not pdf_url:
        return None

    if not isinstance(pdf_url, str):
        return None

    pdf_url = pdf_url.strip()

    parsed_url = urlparse(pdf_url)

    if parsed_url.scheme not in ("http", "https"):
        return None

    if not parsed_url.netloc:
        return None

    return pdf_url