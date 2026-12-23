"""Unit tests for research_intelligence/fact_bridge.py (cached extraction & downstream helpers)."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from research_intelligence.fact_bridge import (
    collect_limitations,
    collect_novelty_signals,
    extract_or_load_facts,
    format_facts_for_prompt,
    split_models_by_role,
)


class TestFactBridge(unittest.TestCase):
    def test_extract_or_load_facts_cache_miss_hit_and_force_refresh(self) -> None:
        sample_facts = {
            "datasets": [{"value": "CUAD", "section": "experiments", "page_number": 4, "evidence_quote": "CUAD dataset."}],
            "models_methods": [],
            "metrics": [],
            "contributions": [],
            "limitations": [],
        }

        fake_etf = MagicMock()
        fake_etf.extract_structured_pages.return_value = [{"page": 1, "text": "body"}]
        fake_etf.filter_out_references.return_value = [{"page": 1, "text": "body"}]
        fake_etf.extract_facts_llm.return_value = sample_facts

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            fake_pdf = tmp_path / "paper.pdf"
            fake_pdf.write_bytes(b"%PDF-1.4 mock content")
            cache_dir = tmp_path / "fact_cache"

            with patch.dict(sys.modules, {"extract_technical_facts": fake_etf}):
                # 1. Cache miss -> runs extractor and writes JSON cache
                first = extract_or_load_facts(str(fake_pdf), provider="gemini", cache_dir=str(cache_dir))
                self.assertEqual(first, sample_facts)
                self.assertEqual(fake_etf.extract_facts_llm.call_count, 1)
                self.assertEqual(len(list(cache_dir.glob("*.json"))), 1)

                # 2. Cache hit -> does NOT re-invoke LLM extractor
                second = extract_or_load_facts(str(fake_pdf), provider="gemini", cache_dir=str(cache_dir))
                self.assertEqual(second, sample_facts)
                self.assertEqual(fake_etf.extract_facts_llm.call_count, 1)

                # 3. force_refresh=True -> bypasses cache and re-invokes extractor
                third = extract_or_load_facts(
                    str(fake_pdf),
                    provider="gemini",
                    cache_dir=str(cache_dir),
                    force_refresh=True,
                )
                self.assertEqual(third, sample_facts)
                self.assertEqual(fake_etf.extract_facts_llm.call_count, 2)

    def test_extract_or_load_facts_raises_on_missing_pdf(self) -> None:
        with self.assertRaises(FileNotFoundError):
            extract_or_load_facts("nonexistent_file_xyz.pdf")

    def test_split_models_by_role(self) -> None:
        facts = {
            "models_methods": [
                {"value": "ProposedNet", "section": "abstract"},
                {"value": "CoreEncoder", "section": "methodology"},
                {"value": "IntroMethod", "section": "introduction"},
                {"value": "PriorBERT", "section": "related_work"},
                {"value": "BaselineRNN", "section": "baselines"},
                {"value": "CompSVM", "section": "experiments"},
            ]
        }
        roles = split_models_by_role(facts)
        self.assertEqual(
            [m["value"] for m in roles["proposed"]],
            ["ProposedNet", "CoreEncoder", "IntroMethod"],
        )
        self.assertEqual(
            [m["value"] for m in roles["baselines"]],
            ["PriorBERT", "BaselineRNN", "CompSVM"],
        )

    def test_collect_limitations_preserves_quote_page_section_and_paper_id(self) -> None:
        facts_list = [
            {
                "paper_id": "P1",
                "limitations": [
                    {
                        "value": "Single dataset",
                        "evidence_quote": "Evaluated only on one dataset.",
                        "page_number": 9,
                        "section": "limitations",
                    }
                ],
            },
            {
                "limitations": [
                    {
                        "value": "High memory cost",
                        "evidence_quote": "Requires 80GB VRAM.",
                        "page_number": 12,
                        "section": "discussion",
                    }
                ],
            },
        ]
        out = collect_limitations(facts_list)
        self.assertEqual(len(out), 2)
        self.assertEqual(out[0]["paper_id"], "P1")
        self.assertEqual(out[0]["evidence_quote"], "Evaluated only on one dataset.")
        self.assertEqual(out[0]["page_number"], 9)
        self.assertEqual(out[0]["section"], "limitations")
        self.assertNotIn("paper_id", out[1])
        self.assertEqual(out[1]["value"], "High memory cost")

    def test_collect_novelty_signals(self) -> None:
        facts = {
            "contributions": [{"value": "New loss", "section": "introduction", "page_number": 1, "evidence_quote": "C1"}],
            "models_methods": [
                {"value": "OurModel", "section": "methodology"},
                {"value": "OldBaseline", "section": "related_work"},
            ],
            "datasets": [{"value": "DatasetX"}],
            "metrics": [{"value": "F1: 91.2%"}],
        }
        signals = collect_novelty_signals(facts)
        self.assertEqual(len(signals["contributions"]), 1)
        self.assertEqual([m["value"] for m in signals["proposed"]], ["OurModel"])
        self.assertEqual(len(signals["datasets"]), 1)
        self.assertEqual(len(signals["metrics"]), 1)

    def test_format_facts_for_prompt_renders_compact_sections(self) -> None:
        facts = {
            "models_methods": [
                {"value": "LoRA", "section": "methodology", "page_number": 3},
                {"value": "Full Fine-Tuning", "section": "experiments", "page_number": 5},
            ],
            "datasets": [{"value": "GLUE", "section": "experiments", "page_number": 5}],
            "metrics": [{"value": "F1: 90.4", "section": "results", "page_number": 6}],
            "contributions": [{"value": "10,000x fewer trainable params", "section": "introduction", "page_number": 1}],
            "limitations": [{"value": "Evaluated only on English", "section": "limitations", "page_number": 9}],
        }
        rendered = format_facts_for_prompt(facts)
        self.assertIn("Proposed / Extracted Models & Methods", rendered)
        self.assertIn("LoRA (methodology, p.3)", rendered)
        self.assertIn("Baselines Compared", rendered)
        self.assertIn("Full Fine-Tuning (experiments, p.5)", rendered)
        self.assertIn("GLUE (experiments, p.5)", rendered)
        self.assertIn("F1: 90.4 (results, p.6)", rendered)
        self.assertIn("10,000x fewer trainable params (introduction, p.1)", rendered)
        self.assertIn("Evaluated only on English (limitations, p.9)", rendered)
        self.assertEqual(format_facts_for_prompt(None), "")


if __name__ == "__main__":
    unittest.main()
