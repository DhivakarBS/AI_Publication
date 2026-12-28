"""Build a reproducible, slice-stratified benchmark (eval/ground_truth.json) using stdlib only."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import random
import re
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = REPO_ROOT / "gpt_explore" / "dataset" / "metadata" / "papers.csv"
DEFAULT_OUTPUT = REPO_ROOT / "eval" / "ground_truth.json"

if str(REPO_ROOT / "gpt_explore") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "gpt_explore"))


def _clean_doi(raw: str | None) -> str:
    text = str(raw or "").strip()
    text = re.sub(r"^https?://(?:dx\.)?doi\.org/", "", text, flags=re.IGNORECASE)
    text = re.sub(r"^doi:\s*", "", text, flags=re.IGNORECASE)
    return text.strip().rstrip(".,;)]")


def _load_real_from_csv(csv_path: Path, limit: int, rng: random.Random) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            title = " ".join(str(row.get("title") or "").split()).strip()
            doi = _clean_doi(row.get("doi"))
            year_raw = str(row.get("year") or "").strip()
            year = int(year_raw) if year_raw.isdigit() else None
            authors_raw = str(row.get("authors") or "").strip()
            authors = [a.strip() for a in authors_raw.split(";") if a.strip()][:5]
            if not title:
                continue
            rows.append(
                {
                    "title": title,
                    "authors": authors,
                    "year": year,
                    "doi": doi,
                    "raw_text": (
                        f"{', '.join(authors[:3]) or 'Unknown'}, \"{title},\" "
                        f"{year or 'n.d.'}."
                        + (f" doi:{doi}" if doi else "")
                    ),
                }
            )
    rng.shuffle(rows)
    return rows[:limit]


def _load_real_from_folder(folder: Path, limit: int, rng: random.Random) -> list[dict[str, Any]]:
    from research_intelligence.reference_integrity.extractor import (
        extract_references_from_pdf,
        extract_references_from_text,
    )

    collected: list[dict[str, Any]] = []
    files = sorted(
        p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in {".pdf", ".txt"}
    )
    rng.shuffle(files)
    for path in files:
        if path.suffix.lower() == ".pdf":
            refs = extract_references_from_pdf(path)
        else:
            refs = extract_references_from_text(
                path.read_text(encoding="utf-8-sig", errors="replace"),
                require_heading=True,
            )
        for ref in refs:
            if not ref.title:
                continue
            collected.append(
                {
                    "title": ref.title,
                    "authors": list(ref.authors),
                    "year": ref.year,
                    "doi": ref.doi,
                    "raw_text": ref.raw_text,
                }
            )
            if len(collected) >= limit:
                return collected
    return collected[:limit]


def _load_retracted_from_csv(
    csv_path: Path,
    limit: int,
    rng: random.Random,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            title = " ".join(
                str(row.get("Title") or row.get("title") or "").split()
            ).strip()
            doi = _clean_doi(
                row.get("OriginalPaperDOI") or row.get("doi") or row.get("DOI")
            )
            date_raw = str(
                row.get("OriginalPaperDate") or row.get("year") or row.get("Year") or ""
            ).strip()
            year_match = re.search(r"\b((?:19|20)\d{2})\b", date_raw)
            year = int(year_match.group(1)) if year_match else None
            authors_raw = str(row.get("Author") or row.get("authors") or "").strip()
            authors = [a.strip() for a in re.split(r"[;,]", authors_raw) if a.strip()][:5]
            if not title and not doi:
                continue
            rows.append(
                {
                    "title": title,
                    "authors": authors,
                    "year": year,
                    "doi": doi,
                    "raw_text": (
                        f"{', '.join(authors[:3]) or 'Unknown'}, \"{title},\" "
                        f"{year or 'n.d.'}."
                        + (f" doi:{doi}" if doi else "")
                    ),
                }
            )
    rng.shuffle(rows)
    return rows[:limit]


_HARD_WEB_TEMPLATES = (
    ("Open Documentation Consortium", "Distributed Systems Developer Guide", 2024, "https://example.org/docs/distributed-guide"),
    ("Cloud Storage Alliance", "Object Store Consistency Specification", 2023, "https://example.org/specs/consistency"),
    ("Data Engineering Handbook Project", "Batch and Streaming Pipeline Reference", 2025, "https://example.org/handbook/pipelines"),
)
_HARD_ENCYCLOPEDIA_TEMPLATES = (
    ("Wikipedia", "Algorithmic Complexity Classes", 2024, "https://en.wikipedia.org/wiki/Complexity_class"),
    ("Online Encyclopedia of Computing", "Hash Table Collision Resolution", 2025, ""),
    ("Community Machine Learning Wiki", "Gradient Descent Optimization Notes", 2024, "https://example.org/wiki/gradient-descent"),
)
_HARD_BOOK_TEMPLATES = (
    ("R. Carter", "Foundations of Empirical Software Engineering", 2018, "Workshop Technical Report Series"),
    ("M. Patel", "Handbook of Applied Statistical Modeling", 2019, "Academic Monograph Press"),
    ("L. Henderson", "Practical Guide to Reproducible Benchmarks", 2022, "Systems Workshop Notes"),
)


def _build_real_hard_entries(
    real_clean: list[dict[str, Any]],
    count: int,
    rng: random.Random,
) -> list[dict[str, Any]]:
    """Create reproducible hard-to-index real-world structural edge cases (label='REAL')."""
    entries: list[dict[str, Any]] = []
    # Mix 5 structural edge-case archetypes evenly.
    for i in range(count):
        kind = i % 5
        if kind == 0 and real_clean:
            # 1. DOI-less arXiv / preprint entry derived from a real paper.
            src = real_clean[i % len(real_clean)]
            fake_arxiv = f"{(src['year'] or 2023) % 100:02d}0{rng.randint(1,9)}.{rng.randint(10000,99999)}"
            entries.append(
                {
                    "title": src["title"],
                    "authors": list(src["authors"]),
                    "year": src["year"],
                    "doi": "",
                    "raw_text": (
                        f"{', '.join(src['authors'][:3]) or 'Unknown'}, \"{src['title']},\" "
                        f"arXiv:{fake_arxiv}, {src['year'] or 2023}."
                    ),
                    "mutation": "doiless_arxiv_preprint",
                }
            )
        elif kind == 1:
            # 2. URL-only web / documentation link (no DOI, no scholarly venue).
            org, title, year, url = _HARD_WEB_TEMPLATES[i % len(_HARD_WEB_TEMPLATES)]
            entries.append(
                {
                    "title": title,
                    "authors": [org],
                    "year": year,
                    "doi": "",
                    "raw_text": f"{org} ({year}). {title}. {url}. Last accessed {year}/11/05.",
                    "mutation": "url_only_web_doc",
                }
            )
        elif kind == 2:
            # 3. Living encyclopedia / wiki entry (access year may differ from original concept year).
            org, title, year, url = _HARD_ENCYCLOPEDIA_TEMPLATES[i % len(_HARD_ENCYCLOPEDIA_TEMPLATES)]
            suffix = f" {url}" if url else ""
            entries.append(
                {
                    "title": title,
                    "authors": [org],
                    "year": year,
                    "doi": "",
                    "raw_text": f"{org} ({year}). {title}.{suffix}",
                    "mutation": "living_encyclopedia",
                }
            )
        elif kind == 3 and real_clean:
            # 4. Real title + year with noisy initials-only author list (no DOI).
            src = real_clean[(i * 3) % len(real_clean)]
            entries.append(
                {
                    "title": src["title"],
                    "authors": ["A. B.", "C. D."],
                    "year": src["year"],
                    "doi": "",
                    "raw_text": f"A. B., C. D. ({src['year'] or 'n.d.'}). {src['title']}.",
                    "mutation": "initials_only_authors",
                }
            )
        else:
            # 5. Book / workshop entry without DOI.
            author, title, year, venue = _HARD_BOOK_TEMPLATES[i % len(_HARD_BOOK_TEMPLATES)]
            entries.append(
                {
                    "title": title,
                    "authors": [author],
                    "year": year,
                    "doi": "",
                    "raw_text": f'{author}, "{title}," {venue}, {year}.',
                    "mutation": "doiless_book_or_workshop",
                }
            )
    return entries


_FAKE_ADJ = (
    "Hyperdimensional",
    "Quantum-Coherent",
    "Non-Euclidean",
    "Stochastic-Fractal",
    "Zero-Entropy",
    "Photonic-Recursive",
)
_FAKE_NOUN = (
    "Graph Manifold Distillation",
    "Tensor Lattice Equilibrium",
    "Gradient Holography Synthesis",
    "Sparse Spectral Alignment",
    "Causal Entropy Bounds",
    "Adversarial Subspace Pruning",
)
_FAKE_SURNAMES = ("Zimbelman", "Krivochenko", "Alvarado-Bohm", "Okafor-Sato", "Nieminen-Cruz", "Halvorsen")


def _build_fake_entries(real_pool: list[dict[str, Any]], count: int, rng: random.Random) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    for i in range(count):
        if i % 2 == 0 or not real_pool:
            title = f"{rng.choice(_FAKE_ADJ)} {rng.choice(_FAKE_NOUN)} for {rng.choice(_FAKE_NOUN)}"
            author = rng.choice(_FAKE_SURNAMES)
            year = rng.randint(2021, 2025)
            fake_doi = f"10.9999/fake-{rng.randint(100000, 999999)}"
            entries.append(
                {
                    "title": title,
                    "authors": [author],
                    "year": year,
                    "doi": fake_doi,
                    "raw_text": f'{author}, "{title}," {year}. doi:{fake_doi}',
                    "mutation": "invented_title_author_doi",
                }
            )
        else:
            src = real_pool[i % len(real_pool)]
            fake_doi = f"10.9999/nonexistent-{rng.randint(100000, 999999)}"
            entries.append(
                {
                    "title": src["title"],
                    "authors": list(src["authors"]),
                    "year": src["year"],
                    "doi": fake_doi,
                    "raw_text": (
                        f"{', '.join(src['authors'][:3]) or 'Unknown'}, \"{src['title']},\" "
                        f"{src['year'] or 'n.d.'}. doi:{fake_doi}"
                    ),
                    "mutation": "real_title_wrong_doi",
                }
            )
    return entries


def _build_mismatched_entries(real_pool: list[dict[str, Any]], count: int, rng: random.Random) -> list[dict[str, Any]]:
    with_doi = [r for r in real_pool if r.get("doi")]
    entries: list[dict[str, Any]] = []
    for i in range(count):
        if not with_doi:
            break
        src = with_doi[i % len(with_doi)]
        mode = i % 3
        if mode == 0:
            new_title = f"{rng.choice(_FAKE_ADJ)} {rng.choice(_FAKE_NOUN)}"
            new_year = (src["year"] + 5) if src.get("year") else 2025
            author = rng.choice(_FAKE_SURNAMES)
            entries.append(
                {
                    "title": new_title,
                    "authors": [author],
                    "year": new_year,
                    "doi": src["doi"],
                    "raw_text": f'{author}, "{new_title}," {new_year}. doi:{src["doi"]}',
                    "mutation": "real_doi_wrong_title_year",
                }
            )
        elif mode == 1:
            fake_author = rng.choice(_FAKE_SURNAMES)
            new_year = (src["year"] - 8) if src.get("year") else 2012
            entries.append(
                {
                    "title": src["title"],
                    "authors": [fake_author, "Unknown-Coauthor"],
                    "year": new_year,
                    "doi": src["doi"],
                    "raw_text": f'{fake_author}, "{src["title"]}," {new_year}. doi:{src["doi"]}',
                    "mutation": "real_doi_wrong_year_author",
                }
            )
        else:
            fake_author = rng.choice(_FAKE_SURNAMES)
            corrupt_title = f"Unrelated Study on {rng.choice(_FAKE_NOUN)}"
            entries.append(
                {
                    "title": corrupt_title,
                    "authors": [fake_author],
                    "year": src["year"],
                    "doi": src["doi"],
                    "raw_text": f'{fake_author}, "{corrupt_title}," {src["year"] or "n.d."}. doi:{src["doi"]}',
                    "mutation": "real_doi_corrupted_title",
                }
            )
    return entries


def build_testset(
    input_path: Path,
    n: int,
    seed: int,
    output_path: Path,
    retraction_csv: Path | None = None,
) -> dict[str, Any]:
    rng = random.Random(seed)
    if not input_path.exists():
        raise FileNotFoundError(f"Input path not found: {input_path}")

    if input_path.is_dir():
        real_clean = _load_real_from_folder(input_path, limit=n, rng=rng)
    else:
        real_clean = _load_real_from_csv(input_path, limit=n, rng=rng)

    hard_count = max(5, n // 4)
    fake_count = max(1, n // 3)
    mismatch_count = max(1, n // 3)

    real_hard = _build_real_hard_entries(real_clean, hard_count, rng)
    fake_entries = _build_fake_entries(real_clean, fake_count, rng)
    mismatch_entries = _build_mismatched_entries(real_clean, mismatch_count, rng)

    retracted_entries: list[dict[str, Any]] = []
    if retraction_csv is not None:
        if retraction_csv.is_file():
            retracted_entries = _load_retracted_from_csv(retraction_csv, limit=max(1, n // 3), rng=rng)
        else:
            print(f"[warn] --retraction-csv not found ({retraction_csv}); continuing with 0 RETRACTED samples.")
    else:
        print(
            "[info] No --retraction-csv supplied; keeping schema valid with 0 RETRACTED samples. "
            "Pass a local Retraction Watch CSV via --retraction-csv to include retracted controls."
        )

    dataset: list[dict[str, Any]] = []

    def _append(entry: dict[str, Any], label: str, slice_name: str) -> None:
        dataset.append(
            {
                "id": f"E{len(dataset) + 1:03d}",
                "label": label,
                "slice": slice_name,
                "title": entry.get("title") or "",
                "authors": list(entry.get("authors") or []),
                "year": entry.get("year"),
                "doi": entry.get("doi") or "",
                "raw_text": entry.get("raw_text") or "",
                "mutation": entry.get("mutation") or "none",
            }
        )

    for e in real_clean:
        _append(e, "REAL", "real_clean")
    for e in real_hard:
        _append(e, "REAL", "real_hard")
    for e in fake_entries:
        _append(e, "FAKE", "fake")
    for e in mismatch_entries:
        _append(e, "MISMATCHED", "mismatched")
    for e in retracted_entries:
        _append(e, "RETRACTED", "retracted")

    counts = {
        "total": len(dataset),
        "REAL": len(real_clean) + len(real_hard),
        "FAKE": len(fake_entries),
        "MISMATCHED": len(mismatch_entries),
        "RETRACTED": len(retracted_entries),
    }
    slice_counts = {
        "real_clean": len(real_clean),
        "real_hard": len(real_hard),
        "fake": len(fake_entries),
        "mismatched": len(mismatch_entries),
        "retracted": len(retracted_entries),
    }
    payload = {
        "seed": seed,
        "source_input": str(input_path),
        "retraction_csv": str(retraction_csv) if retraction_csv else None,
        "counts": counts,
        "slice_counts": slice_counts,
        "entries": dataset,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build a reproducible slice-stratified ground-truth benchmark for Reference Integrity."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
        help="Path to papers.csv or a folder of PDF/TXT manuscripts.",
    )
    parser.add_argument("--n", type=int, default=50, help="Number of real_clean references to sample (default: 50).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility.")
    parser.add_argument(
        "--retraction-csv",
        type=Path,
        default=None,
        help="Optional path to a local Retraction Watch CSV file.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Output JSON path (default: eval/ground_truth.json).",
    )
    args = parser.parse_args(argv)

    payload = build_testset(
        input_path=args.input,
        n=max(1, args.n),
        seed=args.seed,
        output_path=args.output,
        retraction_csv=args.retraction_csv,
    )
    print(f"[ok] Wrote {payload['counts']['total']} entries to {args.output}")
    print(f"     Labels: {payload['counts']}")
    print(f"     Slices: {payload['slice_counts']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
