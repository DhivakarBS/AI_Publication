
import re
from urllib.parse import urlparse


def normalize_doi(doi):
    """Normalize DOI into a consistent identifier."""

    if not doi:
        return ""

    doi = str(doi).strip().lower()

    doi = re.sub(
        r"^https?://(dx\.)?doi\.org/",
        "",
        doi
    )

    return doi.strip().rstrip(".,;")


def normalize_title(title):
    """Normalize title for exact comparison."""

    if not title:
        return ""

    title = title.lower()
    title = re.sub(r"[^\w\s]", " ", title)
    title = re.sub(r"\s+", " ", title).strip()

    return title


def merge_paper_metadata(existing, incoming):
    """Merge useful metadata without overwriting existing values."""

    merged = existing.copy()

    for key, value in incoming.items():

        if value is None or value == "" or value == []:
            continue

        if key == "authors":
            if not merged.get(key):
                merged[key] = value

        elif key == "sources":
            old_sources = merged.get("sources", [])
            new_sources = value if isinstance(value, list) else [value]
            merged["sources"] = list(dict.fromkeys(old_sources + new_sources))

        elif key == "source":
            old_sources = merged.get("sources", [])
            if value and value not in old_sources:
                old_sources.append(value)
            merged["sources"] = old_sources

        elif key == "possible_duplicate":
            merged[key] = merged.get(key, False) or value

        elif not merged.get(key):
            merged[key] = value

    return merged


def remove_duplicates(papers):
    """
    Deduplicate by DOI and exact normalized title.

    Records with conflicting DOIs are retained.
    DOI-less title matches are flagged for review.
    """

    unique_papers = []
    doi_index = {}
    title_index = {}

    for original in papers:

        paper = original.copy()

        doi = normalize_doi(paper.get("doi"))
        title = normalize_title(paper.get("title"))

        paper["doi"] = doi or None

        if doi and doi in doi_index:
            index = doi_index[doi]
            unique_papers[index] = merge_paper_metadata(
                unique_papers[index], paper
            )
            continue

        if title and title in title_index:

            index = title_index[title]
            existing = unique_papers[index]
            existing_doi = normalize_doi(existing.get("doi"))

            if not doi and not existing_doi:
                unique_papers[index] = merge_paper_metadata(
                    existing, paper
                )
                continue

            if not doi or not existing_doi:
                paper["possible_duplicate"] = True
                paper["duplicate_of"] = (
                    existing.get("doi") or existing.get("title")
                )

            # Different DOI values: retain both records.

        unique_papers.append(paper)

        new_index = len(unique_papers) - 1

        if doi:
            doi_index[doi] = new_index

        if title and title not in title_index:
            title_index[title] = new_index

    return unique_papers
