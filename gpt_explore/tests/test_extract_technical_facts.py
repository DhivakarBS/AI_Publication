"""Unit tests for format-agnostic PDF extraction & hybrid fact extraction."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest
from unittest.mock import MagicMock, patch

SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from extract_technical_facts import (  # noqa: E402
    ExtractedFactItem,
    StructuredPaperFacts,
    _split_inline_heading,
    detect_section_heading,
    extract_facts_llm,
    filter_out_references,
    is_equation_block,
    normalize_heading,
    normalize_section_heading,
    normalize_text,
    order_blocks_reading_order,
    table_to_markdown,
)


class TestExtractTechnicalFactsUpgrades(unittest.TestCase):
    def test_order_blocks_reading_order_full_width_then_left_then_right(self) -> None:
        blocks = [
            {"type": "text", "bbox": (320, 180, 560, 220), "text": "RIGHT_1"},
            {"type": "text", "bbox": (40, 250, 280, 290), "text": "LEFT_2"},
            {"type": "text", "bbox": (40, 40, 560, 100), "text": "TITLE"},
            {"type": "text", "bbox": (320, 250, 560, 290), "text": "RIGHT_2"},
            {"type": "text", "bbox": (40, 180, 280, 220), "text": "LEFT_1"},
            {"type": "text", "bbox": (40, 110, 560, 150), "text": "ABSTRACT"},
        ]
        ordered = order_blocks_reading_order(blocks, page_width=600.0)
        self.assertEqual(
            [b["text"] for b in ordered],
            ["TITLE", "ABSTRACT", "LEFT_1", "LEFT_2", "RIGHT_1", "RIGHT_2"],
        )

    def test_normalize_text_cleans_ligatures_hyphens_and_mojibake(self) -> None:
        raw = (
            "The \ufb01ne-tuning step uses \ufb02exible pre- dicted tokens "
            "with \u00adsoft hyphens, â€¢ bullets, and \u201ccurly\u201d quotes."
        )
        cleaned = normalize_text(raw, preserve_math=False)
        self.assertIn("fine-tuning", cleaned)
        self.assertIn("flexible", cleaned)
        self.assertIn("predicted", cleaned)
        self.assertNotIn("\u00ad", cleaned)
        self.assertIn("• bullets", cleaned)
        self.assertIn('"curly"', cleaned)

    def test_equation_block_preserves_math_symbols_and_hyphens(self) -> None:
        eq = "L(θ) = ∑_{i=1}^n (y_i - ŷ_i)^2 + λ ||θ||_2  (1)"
        self.assertTrue(is_equation_block(eq))
        cleaned = normalize_text(eq, preserve_math=True)
        self.assertIn("∑", cleaned)
        self.assertIn("y_i - ŷ_i", cleaned)

    def test_table_to_markdown_formats_clean_gfm_table(self) -> None:
        rows = [
            ["Task", "Problem Formulation", "Modeling Choices"],
            ["NER", "Token\nClassification", "BIO | CRF"],
            ["", "", ""],
            ["Relation Extraction", "Sequence Classification"],
        ]
        md = table_to_markdown(rows)
        lines = md.splitlines()
        self.assertEqual(lines[0], "| Task | Problem Formulation | Modeling Choices |")
        self.assertEqual(lines[1], "| --- | --- | --- |")
        self.assertEqual(lines[2], "| NER | Token Classification | BIO \\| CRF |")
        self.assertEqual(lines[3], "| Relation Extraction | Sequence Classification |  |")
        self.assertEqual(len(lines), 4)

    def test_semantic_heading_normalization_maps_varied_venue_titles(self) -> None:
        self.assertEqual(normalize_heading("3. Proposed Architecture"), "methodology")
        self.assertEqual(normalize_heading("IV. System Design"), "methodology")
        self.assertEqual(normalize_heading("5 Empirical Evaluation"), "experiments")
        self.assertEqual(normalize_heading("6.1 Threats to Validity"), "limitations")
        self.assertEqual(normalize_heading("7 Concluding Remarks"), "conclusion")
        self.assertEqual(normalize_heading("REFERENCES"), "references")
        self.assertEqual(normalize_heading("Appendix A: Proofs"), "appendix")

    def test_detect_section_heading_respects_relative_font_baseline(self) -> None:
        self.assertEqual(detect_section_heading("1. Introduction", font_size=10, body_font_size=10), "introduction")
        self.assertEqual(detect_section_heading("System Design", font_size=12, body_font_size=10), "methodology")
        self.assertIsNone(detect_section_heading("results", font_size=9.5, body_font_size=10.0, is_bold=False))

    def test_split_inline_heading_separates_acm_merged_intro(self) -> None:
        block = "1 INTRODUCTION In natural language processing, pretraining helps downstream tasks."
        split = _split_inline_heading(block, font_size=10.9, body_font_size=9.1, is_bold=False)
        self.assertIsNotNone(split)
        raw_head, canonical, rest = split
        self.assertEqual(raw_head, "1 INTRODUCTION")
        self.assertEqual(canonical, "introduction")
        self.assertTrue(rest.startswith("In natural language processing"))

    def test_filter_out_references_excludes_reference_blocks(self) -> None:
        pages = [
            {
                "page": 1,
                "text": "Methods text\n\n[1] Smith et al. 2020.",
                "blocks": [
                    {"type": "prose", "page_number": 1, "section": "methodology", "text": "Methods text"},
                    {"type": "prose", "page_number": 1, "section": "references", "text": "[1] Smith et al. 2020."},
                ],
            }
        ]
        filtered = filter_out_references(pages)
        self.assertEqual(len(filtered), 1)
        self.assertEqual(filtered[0]["text"], "Methods text")

    def test_extract_facts_llm_returns_validated_schema_dict(self) -> None:
        mock_result = StructuredPaperFacts(
            datasets=[
                ExtractedFactItem(
                    value="PubMedQA",
                    section="experiments",
                    page_number=7,
                    evidence_quote="We evaluate on PubMedQA.",
                )
            ],
            models_methods=[
                ExtractedFactItem(
                    value="PubMedBERT",
                    section="methodology",
                    page_number=3,
                    evidence_quote="We pretrain PubMedBERT from scratch.",
                )
            ],
        )
        fake_llm_client = MagicMock()
        fake_llm_client.invoke_structured.return_value = mock_result

        with patch.dict(sys.modules, {"research_intelligence.llm_client": fake_llm_client}):
            out = extract_facts_llm([{"section": "methodology", "text": "We pretrain PubMedBERT from scratch."}])

        self.assertEqual(out["datasets"][0]["value"], "PubMedQA")
        self.assertEqual(out["models_methods"][0]["value"], "PubMedBERT")
        fake_llm_client.invoke_structured.assert_called_once()

    def test_pymupdf4llm_strips_markdown_emphasis_from_headings(self) -> None:
        from extract_technical_facts import _extract_with_pymupdf4llm

        fake_module = MagicMock()
        fake_module.to_markdown.return_value = [
            {
                "metadata": {"page": 1},
                "text": "## **Abstract**\n\nThis paper introduces a biomedical encoder.",
            }
        ]
        with patch.dict(sys.modules, {"pymupdf4llm": fake_module}):
            pages = _extract_with_pymupdf4llm("dummy.pdf")

        self.assertIsNotNone(pages)
        self.assertEqual(len(pages[0]["detected_headings"]), 1)
        h = pages[0]["detected_headings"][0]
        self.assertEqual(h["raw_heading"], "Abstract")
        self.assertEqual(h["canonical_section"], "abstract")

    def test_normalize_section_heading_diverse_and_fallback_slug(self) -> None:
        self.assertIn(
            normalize_section_heading("**I. Background & Motivation**"),
            {"introduction", "related_work"},
        )
        self.assertEqual(normalize_section_heading("Proposed Framework"), "methodology")
        self.assertEqual(normalize_section_heading("Threats to Validity"), "limitations")
        self.assertEqual(normalize_section_heading("Empirical Findings"), "results")
        self.assertEqual(normalize_section_heading("Concluding Remarks"), "conclusion")
        self.assertEqual(normalize_section_heading("Works Cited"), "references")
        # Unknown heading preserves cleaned lowercase slug instead of collapsing to "unknown".
        self.assertEqual(normalize_section_heading("3. Case Study: Rural Clinics"), "case_study_rural_clinics")

    def test_page_1_pre_heading_text_defaults_to_abstract(self) -> None:
        from extract_technical_facts import _extract_with_pymupdf4llm

        fake_module = MagicMock()
        fake_module.to_markdown.return_value = [
            {
                "metadata": {"page": 1},
                "text": "This journal article investigates biomarker stability across cohorts.\n\n## 1. Introduction\n\nBackground text here.",
            }
        ]
        with patch.dict(sys.modules, {"pymupdf4llm": fake_module}):
            pages = _extract_with_pymupdf4llm("dummy_journal.pdf")

        self.assertIsNotNone(pages)
        prose_blocks = [b for b in pages[0]["blocks"] if b["type"] == "prose"]
        self.assertEqual(prose_blocks[0]["section"], "abstract")
        self.assertEqual(prose_blocks[1]["section"], "introduction")

    def test_extract_facts_llm_normalizes_page1_unknown_to_abstract(self) -> None:
        mock_result = StructuredPaperFacts(
            contributions=[
                ExtractedFactItem(
                    value="BioLens pipeline",
                    section="unknown",
                    page_number=1,
                    evidence_quote="We introduce BioLens for rapid microscopy screening.",
                )
            ],
            limitations=[
                ExtractedFactItem(
                    value="Single-site dataset",
                    section="unknown",
                    page_number=2,
                    evidence_quote="Evaluated at a single clinic.",
                )
            ],
        )
        fake_llm_client = MagicMock()
        fake_llm_client.invoke_structured.return_value = mock_result

        with patch.dict(sys.modules, {"research_intelligence.llm_client": fake_llm_client}):
            out = extract_facts_llm([{"page": 1, "text": "BioLens"}])

        self.assertEqual(out["contributions"][0]["section"], "abstract")
        # Non-page-1 items keep their original section untouched.
        self.assertEqual(out["limitations"][0]["section"], "unknown")

    def test_extract_facts_llm_normalizes_raw_section_headings(self) -> None:
        mock_result = StructuredPaperFacts(
            metrics=[
                ExtractedFactItem(
                    value="Validation Accuracy: 98.12%",
                    section="X. RESULT AND DISCUSSION",
                    page_number=8,
                    evidence_quote="Validation Accuracy: 98.12% on the test split.",
                )
            ],
            models_methods=[
                ExtractedFactItem(
                    value="BioLens Pipeline",
                    section="V. SYSTEM MODULES",
                    page_number=4,
                    evidence_quote="Section V describes the BioLens pipeline.",
                )
            ],
            contributions=[
                ExtractedFactItem(
                    value="Low-cost sensing framework",
                    section="Abstract",
                    page_number=1,
                    evidence_quote="We present a low-cost sensing framework.",
                )
            ],
        )
        fake_llm_client = MagicMock()
        fake_llm_client.invoke_structured.return_value = mock_result

        with patch.dict(sys.modules, {"research_intelligence.llm_client": fake_llm_client}):
            out = extract_facts_llm([{"page": 1, "text": "BioLens"}])

        self.assertEqual(out["metrics"][0]["section"], "results")
        self.assertEqual(out["metrics"][0]["value"], "Validation Accuracy: 98.12%")
        self.assertEqual(out["models_methods"][0]["section"], "methodology")
        self.assertEqual(out["contributions"][0]["section"], "abstract")

    def test_normalize_section_heading_preserves_snake_case_and_is_idempotent(self) -> None:
        self.assertEqual(
            normalize_section_heading("training_data_and_batching"),
            "training_data_and_batching",
        )
        self.assertEqual(normalize_section_heading("_Abstract_"), "abstract")
        self.assertEqual(
            normalize_section_heading(normalize_section_heading("5.1 Training Data and Batching")),
            "training_data_and_batching",
        )


if __name__ == "__main__":
    unittest.main()
