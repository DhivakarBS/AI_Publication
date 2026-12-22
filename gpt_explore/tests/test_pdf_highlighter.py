"""Unit tests for color-coded PyMuPDF PDF evidence highlighter and FastAPI endpoint."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from fastapi.testclient import TestClient
import pymupdf as fitz

from research_intelligence.api import app
from research_intelligence.pdf_highlighter import (
    extract_highlights_from_assessment,
    highlight_pdf_evidence,
)


def _create_two_page_pdf(path: Path) -> None:
    doc = fitz.open()
    p1 = doc.new_page()
    p1.insert_text(
        (72, 72),
        "Our proposed QLoRA method achieves strong macro-F1 on legal contract datasets "
        "with only one consumer GPU required for fine-tuning.",
    )
    p2 = doc.new_page()
    p2.insert_text(
        (72, 72),
        "A key limitation is limited evaluation across out-of-domain jurisdictions and "
        "non-English legal documents in current benchmarks.",
    )
    doc.save(str(path))
    doc.close()


class TestPdfHighlighter(unittest.TestCase):
    def test_highlight_exact_na_fallback_word_fallback_and_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            in_pdf = Path(tmp) / "sample.pdf"
            out_pdf = Path(tmp) / "sample_highlighted.pdf"
            _create_two_page_pdf(in_pdf)

            highlights = [
                # 1. Exact match on page 1
                {
                    "category": "novelty",
                    "page": 1,
                    "evidence": "Our proposed QLoRA method achieves strong macro-F1",
                    "stance": "supports",
                    "note": "Exact page 1 match",
                },
                # 2. page="N/A" scans all pages and finds page 2
                {
                    "category": "gap",
                    "page": "N/A",
                    "evidence": "limited evaluation across out-of-domain jurisdictions",
                    "stance": "mentions",
                    "note": "Fallback page scan",
                },
                # 3. Trailing words differ -> retries with first 10-12 words
                {
                    "category": "feasibility",
                    "page": 1,
                    "evidence": "Our proposed QLoRA method achieves strong macro-F1 on legal contract datasets EXTRA_TRAILING_TEXT_NOT_IN_PDF",
                    "stance": "supports",
                    "note": "Word prefix fallback",
                },
                # 4. Missing quote fails safely without crashing
                {
                    "category": "gap",
                    "page": 2,
                    "evidence": "This sentence does not exist anywhere in the document.",
                    "note": "Should be counted as missed",
                },
            ]

            stats = highlight_pdf_evidence(in_pdf, out_pdf, highlights)
            self.assertTrue(out_pdf.is_file())
            self.assertEqual(stats["total"], 4)
            self.assertEqual(stats["matched"], 3)
            self.assertEqual(stats["missed"], 1)

            with fitz.open(str(out_pdf)) as out_doc:
                p1_annots = list(out_doc[0].annots() or [])
                p2_annots = list(out_doc[1].annots() or [])
                self.assertEqual(len(p1_annots), 2)
                self.assertEqual(len(p2_annots), 1)

    def test_extract_highlights_from_assessment_collects_all_categories(self) -> None:
        assessment = {
            "novelty_assessment": {
                "overlaps": [
                    {
                        "dimension": "method",
                        "severity": "partial_overlap",
                        "citations": [
                            {"paper_id": "PAPER_001", "page": 1, "evidence": "Quote N", "stance": "contrasts"},
                            {"paper_id": "OTHER", "page": 1, "evidence": "Ignore me"},
                        ],
                    }
                ]
            },
            "feasibility_assessment": {
                "corpus_alignment_notes": [
                    {"paper_id": "PAPER_001", "page": 2, "evidence": "Quote F", "stance": "supports"}
                ]
            },
            "gaps": {
                "gaps": [
                    {
                        "gap_type": "missing_evaluation",
                        "title": "OOD tests",
                        "citations": [
                            {"paper_id": "PAPER_001", "page": None, "evidence": "Quote G", "stance": "mentions"}
                        ],
                    }
                ]
            },
        }

        items = extract_highlights_from_assessment(assessment, "PAPER_001")
        self.assertEqual(len(items), 3)
        self.assertEqual({x["category"] for x in items}, {"novelty", "feasibility", "gap"})

    def test_api_highlighted_endpoint_returns_404_for_unknown_paper(self) -> None:
        client = TestClient(app)
        resp = client.get("/papers/UNKNOWN_PAPER_99999/highlighted")
        self.assertEqual(resp.status_code, 404)

    def test_ligature_and_inline_hyphen_wrap_matching(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            in_pdf = Path(tmp) / "lig.pdf"
            out_pdf = Path(tmp) / "lig_out.pdf"
            doc = fitz.open()
            p = doc.new_page()
            p.insert_text((72, 72), "The exact match predicted tokens must match fine-tuning results.")
            doc.save(str(in_pdf))
            doc.close()

            highlights = [
                {
                    "category": "novelty",
                    "page": 1,
                    # Contains ligature ﬁ + inline hyphen-space split 'pre- dicted'
                    "evidence": "The exact match pre- dicted tokens must match \ufb01ne-tuning results.",
                }
            ]
            stats = highlight_pdf_evidence(in_pdf, out_pdf, highlights)
            self.assertEqual(stats["total"], 1)
            self.assertEqual(stats["matched"], 1)
            self.assertEqual(stats["missed"], 0)
            with fitz.open(str(out_pdf)) as out_doc:
                self.assertEqual(len(list(out_doc[0].annots() or [])), 1)

    def test_extract_highlights_falls_back_to_retrieved_evidence(self) -> None:
        assessment = {
            "novelty_assessment": {"overlaps": []},
            "feasibility_assessment": {"corpus_alignment_notes": []},
            "gaps": {"gaps": []},
            "retrieved_evidence": [
                {"paper_id": "PAPER_055", "page": None, "text": "BERT encoding of a given token."}
            ],
        }
        items = extract_highlights_from_assessment(assessment, "PAPER_055")
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0]["category"], "novelty")
        self.assertEqual(items[0]["evidence"], "BERT encoding of a given token.")


if __name__ == "__main__":
    unittest.main()
