"""Unit tests for Markdown report export, ChromaDB collection fallback, and FastAPI wrapper."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from research_intelligence import api as ri_api
from research_intelligence.agent_nodes import build_evidence_facts
from research_intelligence.api import app
from research_intelligence.live_runner import (
    FALLBACK_COLLECTION,
    PREFERRED_COLLECTION,
    _load_corpus_metadata,
    build_llm_markdown_report,
    build_openalex_queries,
    resolve_collection_name,
    retrieve_openalex_evidence,
)


class TestLiveRunnerReportAndApi(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp_reports = tempfile.TemporaryDirectory()
        self._reports_patch = patch.object(ri_api, "REPORTS_DIR", Path(self._tmp_reports.name))
        self._reports_patch.start()
        self.client = TestClient(app)

    def tearDown(self) -> None:
        self._reports_patch.stop()
        self._tmp_reports.cleanup()

    def test_build_llm_markdown_report_contains_key_sections_and_citations(self) -> None:
        evidence = [
            {"paper_id": "PAPER_001", "page": 3, "source": "chromadb", "text": "LoRA on GLUE."},
            {"paper_id": "W999999999", "page": None, "source": "openalex", "text": "Survey paper."},
        ]
        novelty = {
            "novelty_score": 8,
            "novelty_tier": "high",
            "core_verdict": "Distinct legal benchmark adaptation with partial method overlap.",
            "overlaps": [
                {
                    "dimension": "method",
                    "severity": "partial_overlap",
                    "explanation": "Both use parameter-efficient fine-tuning.",
                    "citations": [
                        {
                            "paper_id": "PAPER_001",
                            "page": 3,
                            "evidence": "Uses LoRA fine-tuning on GLUE.",
                        }
                    ],
                },
                {
                    "dimension": "problem",
                    "severity": "novel_adaptation",
                    "explanation": "Targets contract clause extraction.",
                    "citations": [],
                },
            ],
            "differentiators": ["Legal domain transfer objective"],
            "positioning_suggestions": ["Benchmark directly against PAPER_001"],
            "unverified_claims": ["2x faster convergence"],
        }
        feasibility = {
            "overall_feasibility": "medium",
            "feasibility_score": 7,
            "missing_specifications": ["Exact train/val/test split ratio"],
            "factors": [
                {
                    "factor": "compute_realism",
                    "rating": "high",
                    "reasoning": "Single GPU suffices with QLoRA.",
                    "mitigation": "Enable 4-bit quantization.",
                }
            ],
            "estimated_compute": "1x RTX 4090 for ~4 hours",
            "mvp_roadmap": ["Curate public split", "Run baseline", "Measure macro-F1"],
            "corpus_alignment_notes": [
                {
                    "paper_id": "W999999999",
                    "page": None,
                    "evidence": "Aligns with recent PEFT adaptation findings.",
                }
            ],
        }

        report = build_llm_markdown_report(
            idea="Apply QLoRA to legal clause classification on CUAD using macro-F1.",
            provider="gemini",
            evidence=evidence,
            novelty=novelty,
            feasibility=feasibility,
        )

        self.assertIn("8/10", report)
        self.assertIn("`medium`", report)
        self.assertIn("### Overlap Matrix", report)
        self.assertIn("| `method` | `partial_overlap` |", report)
        self.assertIn("`PAPER_001`", report)
        self.assertIn("`W999999999`", report)
        self.assertIn("## Grounded Citations Appendix", report)

    def test_api_rejects_empty_and_whitespace_idea_with_400(self) -> None:
        resp_empty = self.client.post("/assess", json={"idea": ""})
        self.assertEqual(resp_empty.status_code, 400)

        resp_ws = self.client.post("/assess", json={"idea": "   \t\n  "})
        self.assertEqual(resp_ws.status_code, 400)

    def test_collection_fallback_selects_v1_when_v2_absent(self) -> None:
        fake_dir = Path(__file__).resolve().parent
        with patch(
            "research_intelligence.live_runner._list_collection_names",
            return_value=[FALLBACK_COLLECTION],
        ):
            self.assertEqual(resolve_collection_name(db_dir=fake_dir), FALLBACK_COLLECTION)

    def test_collection_prefers_v2_when_present(self) -> None:
        fake_dir = Path(__file__).resolve().parent
        with patch(
            "research_intelligence.live_runner._list_collection_names",
            return_value=[FALLBACK_COLLECTION, PREFERRED_COLLECTION],
        ):
            self.assertEqual(resolve_collection_name(db_dir=fake_dir), PREFERRED_COLLECTION)

    @patch("research_intelligence.api.resolve_collection_name", return_value="ai_ml_papers")
    def test_health_endpoint(self, _mock_col) -> None:
        resp = self.client.get("/health")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["status"], "ok")
        self.assertEqual(data["active_collection"], "ai_ml_papers")
        self.assertIn("default_provider", data)

    @patch("research_intelligence.api.run_assessment")
    def test_assess_pdf_endpoint_returns_facts_and_cleans_up_temp_file(self, mock_run) -> None:
        captured_paths: list[Path] = []

        def _fake_run(**kwargs):
            pdf_path = Path(kwargs["pdf_path"])
            captured_paths.append(pdf_path)
            self.assertTrue(pdf_path.is_file())
            return {
                "idea": kwargs["idea"],
                "provider": "gemini",
                "active_collection": "ai_ml_papers",
                "retrieved_evidence": [],
                "novelty_assessment": {"novelty_score": 8, "novelty_tier": "high", "core_verdict": "Strong."},
                "feasibility_assessment": {"feasibility_score": 8, "overall_feasibility": "high", "estimated_compute": "1 GPU"},
                "gaps": {"gap_confidence": "medium", "summary": "Ok.", "gaps": [], "corpus_blind_spots": []},
                "comparison_matrix": [],
                "markdown_report": "# Report",
                "paper_facts": {"datasets": [{"value": "GLUE"}]},
                "model_roles": {"proposed": [{"value": "LoRA"}], "baselines": []},
                "novelty_signals": {"contributions": [], "proposed": [{"value": "LoRA"}], "datasets": [{"value": "GLUE"}], "metrics": []},
            }

        mock_run.side_effect = _fake_run
        resp = self.client.post(
            "/assess-pdf",
            data={"idea": "LoRA fine-tuning"},
            files={"file": ("lora.pdf", b"%PDF-1.4 mock", "application/pdf")},
        )
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertIn("paper_facts", body)
        self.assertIn("model_roles", body)
        self.assertIn("novelty_signals", body)
        # Temporary uploaded PDF must be deleted after the request completes.
        self.assertEqual(len(captured_paths), 1)
        self.assertFalse(captured_paths[0].exists())

    def test_assess_pdf_rejects_non_pdf_upload_with_400(self) -> None:
        resp = self.client.post(
            "/assess-pdf",
            data={"idea": "LoRA fine-tuning"},
            files={"file": ("notes.txt", b"hello", "text/plain")},
        )
        self.assertEqual(resp.status_code, 400)

    def test_build_openalex_queries_strips_brand_and_parenthetical_noise(self) -> None:
        paper_facts = {
            "models_methods": [
                {"value": "BioLens", "section": "abstract", "page_number": 1},
                {"value": "StarDist", "section": "methodology", "page_number": 3},
                {"value": "YOLO (You Only Look Once)", "section": "methodology", "page_number": 4},
            ],
            "contributions": [
                {"value": "Automated microscopy pipeline for microbial water quality monitoring", "section": "abstract", "page_number": 1},
            ],
            "datasets": [
                {"value": "Microscopic water sample images", "section": "experiments", "page_number": 5},
            ],
            "metrics": [
                {"value": "Water Quality Index (WQI): 84.5", "section": "results", "page_number": 6},
            ],
        }
        queries = build_openalex_queries(
            paper_facts=paper_facts,
            fallback_query="BioLens StarDist YOLO You Only Look Once",
            raw_idea="Assess uploaded paper: BioLens_Journal.pdf",
        )
        self.assertGreaterEqual(len(queries), 3)
        self.assertLessEqual(len(queries), 4)
        for q in queries:
            tokens = q.split()
            self.assertGreaterEqual(len(tokens), 2)
            self.assertLessEqual(len(tokens), 6)
            low_tokens = {t.lower() for t in tokens}
            self.assertNotIn("biolens", low_tokens)
            self.assertNotIn("journal", low_tokens)
            self.assertNotIn("you", low_tokens)
            self.assertNotIn("only", low_tokens)
            self.assertNotIn("once", low_tokens)
        self.assertEqual(len({q.lower() for q in queries}), len(queries))

    def test_build_openalex_queries_domain_agnostic_physics_nlp(self) -> None:
        paper_facts = {
            "title": "QuantaSim: Fast Variational Quantum Circuit Optimization",
            "models_methods": [
                {"value": "QuantaSim", "section": "abstract", "page_number": 1},
                {"value": "VQE (Variational Quantum Eigensolver)", "section": "methodology", "page_number": 2},
                {"value": "Tensor Network Contraction", "section": "methodology", "page_number": 3},
            ],
            "datasets": [{"value": "Molecular Hamiltonian benchmarks", "section": "experiments", "page_number": 4}],
            "metrics": [{"value": "Ground State Energy Error: 0.001", "section": "results", "page_number": 5}],
        }
        queries = build_openalex_queries(paper_facts=paper_facts, raw_idea=paper_facts["title"])
        self.assertGreaterEqual(len(queries), 2)
        for q in queries:
            low_tokens = {t.lower() for t in q.split()}
            self.assertNotIn("quantasim", low_tokens)
            self.assertNotIn("variational", low_tokens) if "(" in q else None
            self.assertLessEqual(len(q.split()), 6)

    def test_build_openalex_queries_medical_and_distributed_systems(self) -> None:
        # Domain 1: Medical Imaging
        med_facts = {
            "title": "Multi-Scale Segmentation of Retinal Vessels in Fundus Photography",
            "contributions": [
                {"value": "Preserves thin capillary connectivity across low-contrast vascular junctions"}
            ],
            "datasets": [
                {"value": "Evaluated on DRIVE and CHASE_DB1 public retinal scans"}
            ],
            "models_methods": [
                {"value": "Attention U-Net with morphological post-processing"}
            ],
        }
        med_queries = build_openalex_queries(paper_facts=med_facts)
        self.assertGreaterEqual(len(med_queries), 3)
        self.assertLessEqual(len(med_queries), 4)
        for q in med_queries:
            self.assertGreaterEqual(len(q.split()), 2)
            # Dataset query must never be bare dataset name alone
            self.assertNotIn(q.lower(), {"drive", "chase_db1", "llm"})
        self.assertTrue(any("retinal" in q.lower() for q in med_queries))
        self.assertTrue(any("drive" in q.lower() for q in med_queries))

        # Domain 2: Distributed Systems
        sys_facts = {
            "title": "Quorum-Free Consensus for Geo-Replicated Key-Value Stores",
            "contributions": [
                {"value": "Reduces tail commit latency under wide-area network partitions"}
            ],
            "datasets": [
                {"value": "Benchmarked with YCSB and TPC-C workloads"}
            ],
            "models_methods": [
                {"value": "Hybrid Logical Clocks with speculative commit"}
            ],
        }
        sys_queries = build_openalex_queries(paper_facts=sys_facts)
        self.assertGreaterEqual(len(sys_queries), 3)
        self.assertLessEqual(len(sys_queries), 4)
        for q in sys_queries:
            self.assertGreaterEqual(len(q.split()), 2)
            self.assertNotIn(q.lower(), {"ycsb", "tpc-c", "llm"})
        self.assertTrue(any("consensus" in q.lower() for q in sys_queries))
        self.assertTrue(any("ycsb" in q.lower() for q in sys_queries))

    def test_build_openalex_queries_never_emits_bare_generic_or_abbrev(self) -> None:
        self.assertEqual(build_openalex_queries(fallback_query="LLM"), [])
        self.assertEqual(build_openalex_queries(fallback_query="survey framework model"), [])

    def test_retrieve_openalex_evidence_merges_and_deduplicates_across_queries(self) -> None:
        work_a = {"id": "https://openalex.org/W1", "title": "Paper One", "publication_year": 2024, "abstract_inverted_index": {"Alpha": [0]}}
        work_b = {"id": "https://openalex.org/W2", "title": "Paper Two", "publication_year": 2025, "abstract_inverted_index": {"Beta": [0]}}
        work_c = {"id": "https://openalex.org/W3", "title": "Paper Three", "publication_year": 2025, "abstract_inverted_index": {"Gamma": [0]}}

        paper_facts = {
            "models_methods": [{"value": "StarDist", "section": "methodology"}],
            "contributions": [{"value": "Microscopy segmentation for microbial water quality"}],
            "datasets": [{"value": "Microscopic water sample images"}],
        }

        with patch("research_intelligence.live_runner._RETRIEVAL_CACHE.get", return_value=None), \
             patch("research_intelligence.live_runner._RETRIEVAL_CACHE.set"), \
             patch(
                 "research_intelligence.live_runner._fetch_openalex_works",
                 side_effect=[[work_a], [work_a, work_b, work_c]],
             ) as mock_fetch:
            results = retrieve_openalex_evidence(
                idea="StarDist microscopy water quality",
                max_results=5,
                paper_facts=paper_facts,
                raw_idea="Assess uploaded paper: BioLens_Journal.pdf",
            )

        self.assertEqual(mock_fetch.call_count, 2)
        self.assertEqual([r["paper_id"] for r in results], ["W1", "W2", "W3"])

    @patch("research_intelligence.api.resolve_collection_name", return_value="ai_ml_papers")
    @patch("research_intelligence.api.run_assessment")
    def test_assess_cache_hit_and_force_refresh(self, mock_run, _mock_col) -> None:
        mock_run.return_value = {
            "idea": "Cache test idea",
            "provider": "gemini",
            "active_collection": "ai_ml_papers",
            "retrieved_evidence": [],
            "novelty_assessment": {"novelty_score": 7, "novelty_tier": "moderate", "core_verdict": "Ok."},
            "feasibility_assessment": {"feasibility_score": 8, "overall_feasibility": "high", "estimated_compute": "1 GPU"},
            "gaps": {"gap_confidence": "medium", "summary": "Ok.", "gaps": [], "corpus_blind_spots": []},
            "comparison_matrix": [],
            "markdown_report": "# Report",
        }

        first = self.client.post("/assess", json={"idea": "Cache test idea"})
        self.assertEqual(first.status_code, 200)
        first_body = first.json()
        self.assertFalse(first_body["cached"])
        self.assertTrue(first_body.get("report_id"))
        self.assertEqual(mock_run.call_count, 1)

        # Identical second call hits cache with 0 extra LLM runs
        second = self.client.post("/assess", json={"idea": "Cache test idea"})
        self.assertEqual(second.status_code, 200)
        second_body = second.json()
        self.assertTrue(second_body["cached"])
        self.assertEqual(second_body["report_id"], first_body["report_id"])
        self.assertEqual(mock_run.call_count, 1)

        # force_refresh=True bypasses cache
        third = self.client.post("/assess", json={"idea": "Cache test idea", "force_refresh": True})
        self.assertEqual(third.status_code, 200)
        self.assertFalse(third.json()["cached"])
        self.assertEqual(mock_run.call_count, 2)

    @patch("research_intelligence.api.resolve_collection_name", return_value="ai_ml_papers")
    @patch("research_intelligence.api.run_assessment")
    def test_assess_pdf_cache_hit_across_filenames(self, mock_run, _mock_col) -> None:
        mock_run.return_value = {
            "idea": "Assess uploaded paper: first.pdf",
            "provider": "gemini",
            "active_collection": "ai_ml_papers",
            "retrieved_evidence": [],
            "novelty_assessment": {"novelty_score": 6, "novelty_tier": "moderate", "core_verdict": "Ok."},
            "feasibility_assessment": {"feasibility_score": 7, "overall_feasibility": "medium", "estimated_compute": "1 GPU"},
            "gaps": {"gap_confidence": "low", "summary": "Ok.", "gaps": [], "corpus_blind_spots": []},
            "comparison_matrix": [],
            "markdown_report": "# Report",
            "paper_facts": {"datasets": []},
        }
        pdf_bytes = b"%PDF-1.4 identical-bytes-for-cache-test"

        r1 = self.client.post(
            "/assess-pdf",
            data={"idea": "Assess uploaded paper: first.pdf"},
            files={"file": ("first.pdf", pdf_bytes, "application/pdf")},
        )
        self.assertEqual(r1.status_code, 200)
        self.assertFalse(r1.json()["cached"])
        self.assertEqual(mock_run.call_count, 1)

        # Same bytes renamed -> still hits cache!
        r2 = self.client.post(
            "/assess-pdf",
            data={"idea": "Assess uploaded paper: renamed.pdf"},
            files={"file": ("renamed.pdf", pdf_bytes, "application/pdf")},
        )
        self.assertEqual(r2.status_code, 200)
        self.assertTrue(r2.json()["cached"])
        self.assertEqual(mock_run.call_count, 1)

    @patch("research_intelligence.api.resolve_collection_name", return_value="ai_ml_papers")
    @patch("research_intelligence.api.run_assessment")
    def test_list_and_get_assessments_endpoints(self, mock_run, _mock_col) -> None:
        mock_run.return_value = {
            "idea": "Saved report check",
            "provider": "gemini",
            "active_collection": "ai_ml_papers",
            "retrieved_evidence": [],
            "novelty_assessment": {"novelty_score": 7, "novelty_tier": "moderate", "core_verdict": "Ok."},
            "feasibility_assessment": {"feasibility_score": 8, "overall_feasibility": "high", "estimated_compute": "1 GPU"},
            "gaps": {"gap_confidence": "medium", "summary": "Ok.", "gaps": [], "corpus_blind_spots": []},
            "comparison_matrix": [],
            "markdown_report": "# Report",
        }
        created = self.client.post("/assess", json={"idea": "Saved report check"}).json()
        report_id = created["report_id"]

        listed = self.client.get("/assessments")
        self.assertEqual(listed.status_code, 200)
        body = listed.json()
        self.assertEqual(body["total"], 1)
        self.assertEqual(body["assessments"][0]["report_id"], report_id)
        self.assertEqual(body["assessments"][0]["novelty_score"], 7)
        self.assertEqual(body["assessments"][0]["feasibility_score"], 8)

        fetched = self.client.get(f"/assessments/{report_id}")
        self.assertEqual(fetched.status_code, 200)
        self.assertEqual(fetched.json()["idea"], "Saved report check")

        missing = self.client.get("/assessments/ri_assessment_does_not_exist")
        self.assertEqual(missing.status_code, 404)

        traversal = self.client.get("/assessments/..%2Fsecret")
        self.assertIn(traversal.status_code, (400, 404))

    def test_load_corpus_metadata_reads_papers_csv_and_handles_missing(self) -> None:
        meta = _load_corpus_metadata()
        self.assertIn("PAPER_001", meta)
        self.assertTrue(str(meta["PAPER_001"].get("doi", "")).startswith("https://doi.org/10."))
        self.assertEqual(meta["PAPER_001"].get("year"), 2021)
        self.assertTrue(bool(meta["PAPER_001"].get("title")))

        missing = _load_corpus_metadata(csv_path=Path(self._tmp_reports.name) / "nope.csv")
        self.assertEqual(missing, {})

    def test_build_evidence_facts_preserves_doi_key_variants(self) -> None:
        facts = build_evidence_facts(
            [
                {"paper_id": "PAPER_001", "source": "chromadb", "text": "A.", "doi": "https://doi.org/10.1145/3457607"},
                {"paper_id": "PAPER_002", "source": "chromadb", "text": "B.", "DOI": "10.1137/16m1080173"},
                {"paper_id": "PAPER_003", "source": "chromadb", "text": "C.", "paper_doi": "10.1038/s41592-019-0582-9"},
            ]
        )
        self.assertEqual(facts[0]["doi"], "https://doi.org/10.1145/3457607")
        self.assertEqual(facts[1]["doi"], "10.1137/16m1080173")
        self.assertEqual(facts[2]["doi"], "10.1038/s41592-019-0582-9")

    def test_retrieve_openalex_evidence_doi_and_url_fallbacks(self) -> None:
        work_ids_doi = {
            "id": "https://openalex.org/W101",
            "title": "Fallback DOI Paper",
            "publication_year": 2025,
            "doi": None,
            "ids": {"openalex": "https://openalex.org/W101", "doi": "https://doi.org/10.5555/fallback"},
            "primary_location": {"landing_page_url": "https://example.org/paper101"},
            "abstract_inverted_index": {"Test": [0]},
        }
        work_no_doi = {
            "id": "https://openalex.org/W102",
            "title": "No DOI Paper",
            "publication_year": 2025,
            "doi": None,
            "ids": {"openalex": "https://openalex.org/W102"},
            "primary_location": {},
            "abstract_inverted_index": {"Test": [0]},
        }
        with patch("research_intelligence.live_runner._RETRIEVAL_CACHE.get", return_value=None), \
             patch("research_intelligence.live_runner._RETRIEVAL_CACHE.set"), \
             patch("research_intelligence.live_runner._fetch_openalex_works", return_value=[work_ids_doi, work_no_doi]):
            results = retrieve_openalex_evidence(idea="fallback doi test", max_results=5)

        by_id = {r["paper_id"]: r for r in results}
        self.assertEqual(by_id["W101"]["doi"], "https://doi.org/10.5555/fallback")
        self.assertEqual(by_id["W101"]["url"], "https://example.org/paper101")
        self.assertEqual(by_id["W102"]["doi"], "")
        self.assertEqual(by_id["W102"]["url"], "https://openalex.org/W102")

    @patch("research_intelligence.live_runner.assess_all_llm")
    @patch("research_intelligence.live_runner.rerank_evidence")
    @patch("research_intelligence.live_runner.retrieve_openalex_evidence")
    @patch("research_intelligence.live_runner.retrieve_chromadb_evidence")
    @patch("research_intelligence.live_runner.resolve_collection_name", return_value="ai_ml_papers")
    def test_run_assessment_flags_low_relevance_openalex_in_traceability_summary(
        self, _mock_col, mock_chroma, mock_oa, mock_rerank, mock_assess_all
    ) -> None:
        from unittest.mock import MagicMock
        from research_intelligence.live_runner import run_assessment

        mock_chroma.return_value = [
            {"paper_id": "PAPER_001", "source": "chromadb", "text": "Local chunk."}
        ]
        mock_oa.return_value = [
            {"paper_id": "W999", "source": "openalex", "text": "Unrelated paper.", "rerank_score": 0.08}
        ]
        mock_rerank.return_value = [
            {"paper_id": "PAPER_001", "source": "chromadb", "text": "Local chunk.", "rerank_score": 0.55},
            {"paper_id": "W999", "source": "openalex", "text": "Unrelated paper.", "rerank_score": 0.08},
        ]
        fake_combined = MagicMock()
        fake_combined.novelty.model_dump.return_value = {"novelty_score": 5, "novelty_tier": "moderate", "core_verdict": "Ok."}
        fake_combined.feasibility.model_dump.return_value = {"feasibility_score": 7, "overall_feasibility": "medium", "estimated_compute": "1 GPU"}
        fake_combined.gaps.model_dump.return_value = {"gap_confidence": "low", "summary": "Ok.", "gaps": [], "corpus_blind_spots": []}
        fake_combined.comparison_matrix = []
        mock_assess_all.return_value = fake_combined

        fake_trace = MagicMock()
        fake_trace.claim_evidence_links = []
        fake_trace.executive_summary = "Summary."
        with patch("research_intelligence.agent_nodes.assess_claim_traceability_llm", return_value=(fake_trace, [], [])):
            res = run_assessment(idea="Test idea for low relevance OpenAlex check", use_openalex=True)

        self.assertIn("Low-relevance OpenAlex retrieval warning", res["traceability_summary"])
        self.assertIn("0.08", res["traceability_summary"])

    def test_exclude_self_matches_removes_rag_2020_self_hit(self) -> None:
        from research_intelligence.live_runner import exclude_self_matches

        candidates = [
            {
                "paper_id": "W3098425262",
                "title": "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks",
                "doi": "https://doi.org/10.5555/3495724.3496517",
                "source": "openalex",
                "text": "Large pre-trained language models have been shown to store factual knowledge in their parameters.",
            },
            {
                "paper_id": "W4390001",
                "title": "Searching for Best Practices in Retrieval-Augmented Generation",
                "doi": "https://doi.org/10.18653/v1/2024.emnlp-main.981",
                "source": "openalex",
                "text": "Systematically investigates module choices for RAG pipelines.",
            },
            {
                "paper_id": "W4390002",
                "title": "Corrective Retrieval Augmented Generation (CRAG)",
                "source": "openalex",
                "text": "Improves robustness with a lightweight retrieval evaluator.",
            },
            {
                "paper_id": "W4390003",
                "title": "Agentic Retrieval-Augmented Generation: A Survey",
                "source": "openalex",
                "text": "Reviews autonomous agent patterns over retrieval pipelines.",
            },
            {
                "paper_id": "W4390004",
                "title": "RA-DIT: Retrieval-Augmented Dual Instruction Tuning",
                "source": "openalex",
                "text": "Jointly fine-tunes retriever and generator for knowledge-intensive tasks.",
            },
        ]
        # Match by title Jaccard (>= 0.85) even without passing paper_id or DOI
        kept, excluded = exclude_self_matches(
            candidates,
            uploaded_title="Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks",
        )
        self.assertEqual(excluded, ["W3098425262"])
        self.assertEqual(
            [c["paper_id"] for c in kept],
            ["W4390001", "W4390002", "W4390003", "W4390004"],
        )

        # Also match an arXiv/preprint copy with a slightly different title via 5-gram containment
        preprint_copy = [
            {
                "paper_id": "ARXIV_DUP",
                "title": "Knowledge Intensive Language Modeling Preprint v1",
                "source": "chromadb",
                "text": (
                    "Large pre-trained language models have been shown to store factual knowledge "
                    "in their parameters and achieve state of the art results when fine-tuned on "
                    "downstream NLP tasks."
                ),
            },
            candidates[1],
        ]
        uploaded_body = (
            "Introduction. Large pre-trained language models have been shown to store factual knowledge "
            "in their parameters and achieve state of the art results when fine-tuned on "
            "downstream NLP tasks. However, their ability to access and precisely manipulate knowledge is limited."
        )
        kept2, excluded2 = exclude_self_matches(preprint_copy, uploaded_text=uploaded_body)
        self.assertEqual(excluded2, ["ARXIV_DUP"])
        self.assertEqual([c["paper_id"] for c in kept2], ["W4390001"])

        # Also match by exact DOI (ignoring https://doi.org/ prefix)
        kept3, excluded3 = exclude_self_matches(
            [candidates[0], candidates[1]],
            uploaded_doi="10.5555/3495724.3496517",
        )
        self.assertEqual(excluded3, ["W3098425262"])
        self.assertEqual([c["paper_id"] for c in kept3], ["W4390001"])


if __name__ == "__main__":
    unittest.main()
