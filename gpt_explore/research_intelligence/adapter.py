"""Lightweight JSON adapter connecting saved extraction files to Research Intelligence."""

import json
from pathlib import Path
from typing import Any, Dict, Optional, Union

from .pipeline import analyze_research
from .report_builder import build_research_report

PathLike = Union[str, Path]


def load_facts_json(path: PathLike) -> Dict[str, Any]:
    """Load a saved extraction JSON file (raw facts or ``new_paper_facts`` wrapped).

    Raises:
        TypeError: If ``path`` is not a str/Path or parsed JSON is not a dict.
        FileNotFoundError: If ``path`` does not exist or is not a file.
        ValueError: If JSON cannot be parsed or ``new_paper_facts`` is invalid.
    """
    if not isinstance(path, (str, Path)):
        raise TypeError(f"Expected path to be str or Path, got {type(path).__name__}.")
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Extraction JSON file not found: {file_path}")

    try:
        data = json.loads(file_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {file_path}: {exc}") from exc

    if not isinstance(data, dict):
        raise TypeError(f"Expected top-level JSON object (dict) in {file_path}, got {type(data).__name__}.")

    if "new_paper_facts" in data:
        wrapped = data["new_paper_facts"]
        if not isinstance(wrapped, dict):
            raise ValueError(
                f"Expected 'new_paper_facts' in {file_path} to be a dict, got {type(wrapped).__name__}."
            )
        return wrapped
    return data


def analyze_saved_jsons(
    paper_paths: Dict[str, PathLike],
    proposed_idea: Optional[str] = None,
) -> Dict[str, Any]:
    """Load saved JSONs by paper ID, run ``analyze_research()``, and attach Markdown report."""
    if not isinstance(paper_paths, dict):
        raise TypeError(f"Expected paper_paths to be a dict, got {type(paper_paths).__name__}.")

    facts_by_paper: Dict[str, Dict[str, Any]] = {}
    for paper_id, path in sorted(paper_paths.items()):
        if not isinstance(paper_id, str) or not paper_id.strip():
            raise ValueError(f"Invalid paper_id: {paper_id!r}. Expected non-empty str.")
        facts_by_paper[paper_id] = load_facts_json(path)

    result = analyze_research(
        facts_by_paper,
        papers_facts=facts_by_paper,
        proposed_idea=proposed_idea,
    )
    result["markdown_report"] = build_research_report(result)
    return result
