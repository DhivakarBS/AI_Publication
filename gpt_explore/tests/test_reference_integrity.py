"""Unit tests for Step 1 of Reference Integrity (zero live network or LLM calls)."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient
import httpx
import pymupdf as fitz

from research_intelligence.reference_integrity import (
    ParsedReference,
    ReferenceAuditReport,
    ReferenceCache,
    ReferenceCheckResult,
    SensitivityDelta,
    check_quote_fidelity,
    compute_evidence_sensitivity,
    detect_misquotations,
    extract_references_from_pdf,
    extract_references_from_text,
    propagate_claim_integrity,
    router as reference_router,
    summarize_claim_integrity,
    summarize_misquotations,
    verify_reference,
    verify_references,
)


def _mock_client(handler) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


class TestReferenceExtractor(unittest.TestCase):
    def test_extract_numbered_references_with_line_spans_and_doi(self) -> None:
        text = (
            "1. Introduction\n"
            "Some body text.\n"
            "References\n"
            '[1] P. Lewis, E. Perez, and A. Piktus, "Retrieval-Augmented Generation for\n'
            'Knowledge-Intensive NLP Tasks," NeurIPS, 2020. doi:10.5555/3495724.3496517\n'
            '[2] A. Vaswani et al., "Attention Is All You Need," NeurIPS, 2017. arXiv:1706.03762\n'
            "Appendix A\n"
            "Not a reference.\n"
        )
        refs = extract_references_from_text(text, page=9, require_heading=True)
        self.assertEqual(len(refs), 2)

        self.assertEqual(refs[0].ref_id, "R1")
        self.assertEqual(refs[0].page, 9)
        self.assertEqual(refs[0].line_start, 4)
        self.assertEqual(refs[0].line_end, 5)
        self.assertEqual(refs[0].doi, "10.5555/3495724.3496517")
        self.assertEqual(refs[0].year, 2020)
        self.assertIn("Retrieval-Augmented Generation", refs[0].title)
        self.assertIn("Lewis", refs[0].authors)

        self.assertEqual(refs[1].ref_id, "R2")
        self.assertEqual(refs[1].arxiv_id, "1706.03762")
        self.assertEqual(refs[1].year, 2017)
        self.assertEqual(refs[1].title, "Attention Is All You Need")

    def test_extract_references_from_generated_pdf(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pdf_path = Path(tmp) / "sample.pdf"
            doc = fitz.open()
            p1 = doc.new_page()
            p1.insert_text((72, 72), "Sample Paper\nWe evaluate retrieval systems.\n")
            p2 = doc.new_page()
            p2.insert_text(
                (72, 72),
                "References\n"
                '[1] J. Smith, "Clean Survey of Graph Indexing," ACM, 2022. https://doi.org/10.1145/1234567\n'
                '[2] M. Jones, "Robust Decoding Strategies," ACL, 2023.\n',
            )
            doc.save(str(pdf_path))
            doc.close()

            refs = extract_references_from_pdf(pdf_path)
            self.assertEqual(len(refs), 2)
            self.assertEqual(refs[0].page, 2)
            self.assertIsNotNone(refs[0].line_start)
            self.assertEqual(refs[0].doi, "10.1145/1234567")
            self.assertEqual(refs[1].year, 2023)
            self.assertEqual(refs[1].title, "Robust Decoding Strategies")


class TestReferenceCache(unittest.TestCase):
    def test_roundtrip_and_corrupt_file_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache = ReferenceCache(cache_dir=Path(tmp), ttl_seconds=3600)
            ref = ParsedReference(
                ref_id="R1",
                raw_text='Smith, "Test Paper," 2021. doi:10.1000/xyz123',
                doi="10.1000/xyz123",
                title="Test Paper",
                year=2021,
            )
            self.assertIsNone(cache.get(ref))

            # Store a verified result and retrieve under a different ref_id.
            def handler(request: httpx.Request) -> httpx.Response:
                if "api.crossref.org" in str(request.url):
                    return httpx.Response(
                        200,
                        json={
                            "message": {
                                "DOI": "10.1000/xyz123",
                                "title": ["Test Paper"],
                                "author": [{"given": "J.", "family": "Smith"}],
                                "issued": {"date-parts": [[2021]]},
                            }
                        },
                    )
                return httpx.Response(404)

            with _mock_client(handler) as client:
                res = verify_reference(ref, client=client, cache=cache, sleep_fn=lambda _: None)
            self.assertEqual(res.verdict, "verified")
            self.assertFalse(res.checked_from_cache)

            ref_renamed = ref.model_copy(update={"ref_id": "R9"})
            hit = cache.get(ref_renamed)
            self.assertIsNotNone(hit)
            assert hit is not None
            self.assertEqual(hit.ref_id, "R9")
            self.assertTrue(hit.checked_from_cache)
            self.assertEqual(hit.verdict, "verified")

            # Corrupt JSON should gracefully return None.
            for p in Path(tmp).glob("*.json"):
                p.write_text("{corrupt", encoding="utf-8")
            self.assertIsNone(cache.get(ref))


class TestReferenceVerifier(unittest.TestCase):
    def test_verified_by_doi_crossref(self) -> None:
        ref = ParsedReference(
            ref_id="R1",
            raw_text='Mehrabi et al., "A Survey on Bias and Fairness in Machine Learning," 2021.',
            doi="10.1145/3457607",
            title="A Survey on Bias and Fairness in Machine Learning",
            authors=["Mehrabi"],
            year=2021,
        )

        def handler(request: httpx.Request) -> httpx.Response:
            if "api.crossref.org" in str(request.url):
                return httpx.Response(
                    200,
                    json={
                        "message": {
                            "DOI": "10.1145/3457607",
                            "title": ["A Survey on Bias and Fairness in Machine Learning"],
                            "author": [{"given": "Ninareh", "family": "Mehrabi"}],
                            "published-print": {"date-parts": [[2021]]},
                            "abstract": "<p>Fairness taxonomy for ML.</p>",
                        }
                    },
                )
            return httpx.Response(404)

        with _mock_client(handler) as client:
            res = verify_reference(ref, client=client, use_cache=False, sleep_fn=lambda _: None)
        self.assertEqual(res.verdict, "verified")
        self.assertEqual(res.reason, "matched_doi")
        self.assertEqual(res.matched_source, "crossref")
        self.assertEqual(res.title_similarity, 1.0)
        self.assertEqual(res.abstract, "Fairness taxonomy for ML.")

    def test_verified_by_title_openalex_and_preserves_abstract(self) -> None:
        ref = ParsedReference(
            ref_id="R2",
            raw_text='Smith, "Efficient Sparse Attention for Long Sequences," 2023.',
            title="Efficient Sparse Attention for Long Sequences",
            authors=["Smith"],
            year=2023,
        )

        def handler(request: httpx.Request) -> httpx.Response:
            if "api.crossref.org" in str(request.url):
                return httpx.Response(200, json={"message": {"items": []}})
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "id": "https://openalex.org/W4400001",
                            "doi": "https://doi.org/10.48550/arXiv.2301.00001",
                            "title": "Efficient Sparse Attention for Long Sequences",
                            "publication_year": 2023,
                            "is_retracted": False,
                            "authorships": [{"author": {"display_name": "Jane Smith"}}],
                            "abstract_inverted_index": {"Sparse": [0], "attention": [1], "scales": [2], "linearly.": [3]},
                        }
                    ]
                },
            )

        with _mock_client(handler) as client:
            res = verify_reference(ref, client=client, use_cache=False, sleep_fn=lambda _: None)
        self.assertEqual(res.verdict, "verified")
        self.assertEqual(res.reason, "matched_title")
        self.assertEqual(res.matched_source, "openalex")
        self.assertEqual(res.abstract, "Sparse attention scales linearly.")

    def test_contaminated_retracted_openalex(self) -> None:
        ref = ParsedReference(
            ref_id="R3",
            raw_text='Doe, "Flawed Benchmark Study," 2021. doi:10.1000/bad1',
            doi="10.1000/bad1",
            title="Flawed Benchmark Study",
            authors=["Doe"],
            year=2021,
        )

        def handler(request: httpx.Request) -> httpx.Response:
            if "api.crossref.org" in str(request.url):
                return httpx.Response(404)
            return httpx.Response(
                200,
                json={
                    "id": "https://openalex.org/W999999",
                    "doi": "https://doi.org/10.1000/bad1",
                    "title": "Flawed Benchmark Study",
                    "publication_year": 2021,
                    "is_retracted": True,
                    "authorships": [{"author": {"display_name": "John Doe"}}],
                },
            )

        with _mock_client(handler) as client:
            res = verify_reference(ref, client=client, use_cache=False, sleep_fn=lambda _: None)
        self.assertEqual(res.verdict, "contaminated")
        self.assertEqual(res.reason, "retracted")
        self.assertTrue(res.is_retracted)

    def test_contaminated_retracted_crossref_update_to(self) -> None:
        ref = ParsedReference(
            ref_id="R4",
            raw_text='Roe, "Retracted Synthesis Method," 2019. doi:10.1000/ret9',
            doi="10.1000/ret9",
            title="Retracted Synthesis Method",
            authors=["Roe"],
            year=2019,
        )

        def handler(request: httpx.Request) -> httpx.Response:
            if "api.crossref.org" in str(request.url):
                return httpx.Response(
                    200,
                    json={
                        "message": {
                            "DOI": "10.1000/ret9",
                            "title": ["Retracted Synthesis Method"],
                            "issued": {"date-parts": [[2019]]},
                            "update-to": [{"type": "retraction", "label": "Retraction", "DOI": "10.1000/ret-notice"}],
                        }
                    },
                )
            return httpx.Response(404)

        with _mock_client(handler) as client:
            res = verify_reference(ref, client=client, use_cache=False, sleep_fn=lambda _: None)
        self.assertEqual(res.verdict, "contaminated")
        self.assertEqual(res.reason, "retracted")
        self.assertTrue(res.is_retracted)
        self.assertIn("retraction", res.retraction_details.lower())

    def test_contaminated_doi_metadata_mismatch(self) -> None:
        ref = ParsedReference(
            ref_id="R5",
            raw_text='FakeAuthor, "Quantum Neural Gravity Proofs," 2024. doi:10.1145/3457607',
            doi="10.1145/3457607",
            title="Quantum Neural Gravity Proofs",
            authors=["FakeAuthor"],
            year=2024,
        )

        def handler(request: httpx.Request) -> httpx.Response:
            if "api.crossref.org" in str(request.url):
                return httpx.Response(
                    200,
                    json={
                        "message": {
                            "DOI": "10.1145/3457607",
                            "title": ["A Survey on Bias and Fairness in Machine Learning"],
                            "author": [{"given": "Ninareh", "family": "Mehrabi"}],
                            "issued": {"date-parts": [[2021]]},
                        }
                    },
                )
            return httpx.Response(404)

        with _mock_client(handler) as client:
            res = verify_reference(ref, client=client, use_cache=False, sleep_fn=lambda _: None)
        self.assertEqual(res.verdict, "contaminated")
        self.assertEqual(res.reason, "metadata_mismatch")

    def test_contaminated_clean_miss_both_sources(self) -> None:
        ref = ParsedReference(
            ref_id="R6",
            raw_text='Ghost, "Completely Fabricated Hallucinated Monograph on Nonexistent Theory," 2025.',
            title="Completely Fabricated Hallucinated Monograph on Nonexistent Theory",
            authors=["Ghost"],
            year=2025,
        )

        def handler(request: httpx.Request) -> httpx.Response:
            if "api.crossref.org" in str(request.url):
                return httpx.Response(200, json={"message": {"items": []}})
            return httpx.Response(200, json={"results": []})

        with _mock_client(handler) as client:
            res = verify_reference(ref, client=client, use_cache=False, sleep_fn=lambda _: None)
        self.assertEqual(res.verdict, "contaminated")
        self.assertEqual(res.reason, "not_found")

    def test_unverified_on_429_and_timeout_and_partial_api_failure(self) -> None:
        ref = ParsedReference(
            ref_id="R7",
            raw_text='Lee, "Distributed Snapshots Under Failure," 2022.',
            title="Distributed Snapshots Under Failure",
            authors=["Lee"],
            year=2022,
        )

        # Case 1: 429 rate limit on OpenAlex, clean miss on Crossref -> MUST stay unverified
        def partial_fail(request: httpx.Request) -> httpx.Response:
            if "api.crossref.org" in str(request.url):
                return httpx.Response(200, json={"message": {"items": []}})
            return httpx.Response(429, headers={"Retry-After": "0.1"})

        with _mock_client(partial_fail) as client:
            r_429 = verify_reference(ref, client=client, use_cache=False, max_retries=1, sleep_fn=lambda _: None)
        self.assertEqual(r_429.verdict, "unverified")
        self.assertEqual(r_429.reason, "api_unavailable")

        # Case 2: ReadTimeout -> MUST stay unverified
        def timeout_handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ReadTimeout("timed out")

        with _mock_client(timeout_handler) as client:
            r_to = verify_reference(ref, client=client, use_cache=False, max_retries=0, sleep_fn=lambda _: None)
        self.assertEqual(r_to.verdict, "unverified")
        self.assertEqual(r_to.reason, "api_unavailable")

    def test_unverified_on_short_ambiguous_entry(self) -> None:
        ref = ParsedReference(
            ref_id="R8",
            raw_text="Manual, 2020.",
            title="Manual",
            year=2020,
        )

        def fail_if_called(request: httpx.Request) -> httpx.Response:
            raise AssertionError(f"Should not query external APIs for short ambiguous entry: {request.url}")

        with _mock_client(fail_if_called) as client:
            res = verify_reference(ref, client=client, use_cache=False)
        self.assertEqual(res.verdict, "unverified")
        self.assertEqual(res.reason, "insufficient_metadata")

    def test_verify_references_preserves_order(self) -> None:
        refs = [
            ParsedReference(ref_id="R1", raw_text="Short.", title="Short", year=2021),
            ParsedReference(ref_id="R2", raw_text="Manual.", title="Manual", year=2022),
        ]
        with _mock_client(lambda _: httpx.Response(500)) as client:
            results = verify_references(refs, client=client, use_cache=False)
        self.assertEqual([r.ref_id for r in results], ["R1", "R2"])


class TestClaimIntegrityPropagation(unittest.TestCase):
    def setUp(self) -> None:
        self.ref_results = [
            ReferenceCheckResult(
                ref_id="R1",
                verdict="verified",
                reason="matched_doi",
                matched_doi="10.1145/3457607",
            ),
            ReferenceCheckResult(
                ref_id="R2",
                verdict="verified",
                reason="matched_title",
                matched_doi="10.1000/clean2",
            ),
            ReferenceCheckResult(
                ref_id="R3",
                verdict="unverified",
                reason="api_unavailable",
            ),
            ReferenceCheckResult(
                ref_id="R4",
                verdict="contaminated",
                reason="retracted",
                matched_doi="10.1000/bad4",
                is_retracted=True,
            ),
        ]

    def test_all_verified_links_yield_verified(self) -> None:
        links = [{"claim_id": "U1", "evidence_ids": ["R1", "R2"]}]
        results = propagate_claim_integrity(links, self.ref_results)
        self.assertEqual(len(results), 1)
        r = results[0]
        self.assertEqual(r.worst_verdict, "verified")
        self.assertEqual(r.verified_ref_ids, ["R1", "R2"])
        self.assertEqual(r.unverified_ref_ids, [])
        self.assertEqual(r.contaminated_ref_ids, [])
        self.assertEqual(r.reasons, ["matched_doi", "matched_title"])

    def test_mixed_verified_and_unverified_yields_unverified(self) -> None:
        links = [{"claim_id": "U2", "evidence_ids": ["R1", "R3"]}]
        results = propagate_claim_integrity(links, self.ref_results)
        self.assertEqual(results[0].worst_verdict, "unverified")
        self.assertEqual(results[0].verified_ref_ids, ["R1"])
        self.assertEqual(results[0].unverified_ref_ids, ["R3"])
        self.assertIn("api_unavailable", results[0].reasons)

    def test_any_contaminated_link_dominates_verified_and_unverified(self) -> None:
        links = [{"claim_id": "U3", "evidence_ids": ["R1", "R3", "R4"]}]
        results = propagate_claim_integrity(links, self.ref_results)
        r = results[0]
        self.assertEqual(r.worst_verdict, "contaminated")
        self.assertEqual(r.contaminated_ref_ids, ["R4"])
        self.assertEqual(r.verified_ref_ids, ["R1"])
        self.assertEqual(r.unverified_ref_ids, ["R3"])
        self.assertIn("retracted", r.reasons)
        self.assertTrue(any(b.ref_id == "R4" and b.is_retracted for b in r.breakdown))

    def test_claim_with_no_linked_references(self) -> None:
        links = [{"claim_id": "U4", "evidence_ids": []}]
        results = propagate_claim_integrity(links, self.ref_results)
        r = results[0]
        self.assertEqual(r.worst_verdict, "unverified")
        self.assertEqual(r.linked_ref_ids, [])
        self.assertEqual(r.reasons, ["no_linked_references"])
        self.assertEqual(r.breakdown, [])

    def test_unknown_ref_id_marked_unverified(self) -> None:
        links = [{"claim_id": "U5", "evidence_ids": ["R1", "R99"]}]
        results = propagate_claim_integrity(links, self.ref_results)
        r = results[0]
        self.assertEqual(r.worst_verdict, "unverified")
        self.assertEqual(r.verified_ref_ids, ["R1"])
        self.assertEqual(r.unverified_ref_ids, ["R99"])
        self.assertIn("unknown_reference", r.reasons)

    def test_p_id_resolves_via_explicit_map_and_doi_plus_summary(self) -> None:
        links = [
            {"claim_id": "U6", "evidence_ids": ["P1", "P2"]},
            {"claim_id": "U7", "evidence_ids": ["P3"]},
        ]
        evidence_facts = [
            {"evidence_id": "P2", "doi": "https://doi.org/10.1000/bad4"},
        ]
        results = propagate_claim_integrity(
            links,
            self.ref_results,
            evidence_facts=evidence_facts,
            evidence_to_ref_map={"P1": "R1", "P3": "R1"},
        )
        self.assertEqual(results[0].worst_verdict, "contaminated")
        self.assertEqual(results[0].breakdown[1].resolved_ref_id, "R4")
        self.assertEqual(results[1].worst_verdict, "verified")
        self.assertEqual(
            summarize_claim_integrity(results),
            {"total": 2, "verified": 1, "unverified": 0, "contaminated": 1},
        )


class TestEvidenceSensitivity(unittest.TestCase):
    def _sample_assessment(self) -> dict:
        return {
            "novelty_assessment": {
                "novelty_score": 4,
                "novelty_tier": "moderate",
                "overlaps": [
                    {
                        "dimension": "method",
                        "severity": "direct_collision",
                        "explanation": "Matches prior work.",
                        "citations": [{"paper_id": "R2", "evidence": "Same method."}],
                    },
                    {
                        "dimension": "dataset",
                        "severity": "partial_overlap",
                        "explanation": "Partial dataset overlap.",
                        "citations": [
                            {"paper_id": "R1", "evidence": "Clean dataset cite."},
                            {"paper_id": "R3", "evidence": "Unverified dataset cite."},
                        ],
                    },
                ],
            },
            "feasibility_assessment": {
                "feasibility_score": 9,
                "overall_feasibility": "high",
                "missing_specifications": [],
                "factors": [
                    {
                        "factor": "methodological_viability",
                        "rating": "high",
                        "supporting_spans": [{"source": "evidence_paper", "ref_id": "R1"}],
                    },
                    {
                        "factor": "data_availability",
                        "rating": "high",
                        "supporting_spans": [{"source": "evidence_paper", "ref_id": "R2"}],
                    },
                    {
                        "factor": "compute_realism",
                        "rating": "high",
                        "supporting_spans": [{"source": "uploaded_pdf", "ref_id": "U1"}],
                    },
                    {
                        "factor": "technical_risk",
                        "rating": "low",  # inverted polarity: low risk = 9 pts
                        "supporting_spans": [{"source": "evidence_paper", "ref_id": "R2"}],
                    },
                    {
                        "factor": "evaluation_clarity",
                        "rating": "high",
                        "supporting_spans": [
                            {"source": "evidence_paper", "ref_id": "R1"},
                            {"source": "evidence_paper", "ref_id": "R3"},
                        ],
                    },
                ],
            },
        }

    def test_clean_paper_has_zero_delta_everywhere(self) -> None:
        clean_refs = [
            ReferenceCheckResult(ref_id="R1", verdict="verified", reason="matched_doi"),
            ReferenceCheckResult(ref_id="R2", verdict="verified", reason="matched_doi"),
            ReferenceCheckResult(ref_id="R3", verdict="verified", reason="matched_title"),
        ]
        delta = compute_evidence_sensitivity(self._sample_assessment(), clean_refs)
        self.assertEqual(delta.scoring_method, "deterministic_sensitivity_bound")
        self.assertEqual(delta.removed_ref_ids, [])
        self.assertEqual(delta.delta_novelty, 0)
        self.assertEqual(delta.delta_feasibility, 0)
        self.assertTrue(all(a.delta_points == 0 for a in delta.axis_shifts))

    def test_contaminated_ref_shifts_novelty_and_feasibility_including_inverted_risk(self) -> None:
        refs = [
            ReferenceCheckResult(ref_id="R1", verdict="verified", reason="matched_doi"),
            ReferenceCheckResult(ref_id="R2", verdict="contaminated", reason="retracted", is_retracted=True),
            ReferenceCheckResult(ref_id="R3", verdict="unverified", reason="api_unavailable"),
        ]
        claim_res = propagate_claim_integrity(
            [{"claim_id": "U2", "evidence_ids": ["R2"]}],
            refs,
        )
        delta = compute_evidence_sensitivity(
            self._sample_assessment(),
            refs,
            claim_integrity=claim_res,
            exclude_unverified=False,
        )
        self.assertEqual(delta.removed_ref_ids, ["R2"])
        self.assertEqual(delta.removed_claim_ids, ["U2"])
        # Removing direct_collision citation R2 rebounds novelty from 4 -> 7 (+3)
        self.assertEqual(delta.all_evidence.novelty_score, 4)
        self.assertEqual(delta.clean_only.novelty_score, 7)
        self.assertEqual(delta.delta_novelty, 3)

        # data_availability (9->3) and inverted technical_risk (low=9 -> high=3) both drop!
        by_axis = {a.factor: a for a in delta.axis_shifts}
        self.assertEqual(by_axis["data_availability"].clean_rating, "low")
        self.assertEqual(by_axis["data_availability"].delta_points, -6)
        self.assertTrue(by_axis["technical_risk"].inverted_polarity)
        self.assertEqual(by_axis["technical_risk"].clean_rating, "high")
        self.assertEqual(by_axis["technical_risk"].delta_points, -6)
        # Uploaded PDF span untouched
        self.assertEqual(by_axis["compute_realism"].delta_points, 0)
        # Overall feasibility: (9+9+9+9+9)/5 = 9 -> (9+3+9+3+9)/5 = 6.6 -> 7 (-2)
        self.assertEqual(delta.all_evidence.feasibility_score, 9)
        self.assertEqual(delta.clean_only.feasibility_score, 7)
        self.assertEqual(delta.delta_feasibility, -2)

    def test_exclude_unverified_toggle_removes_r3_and_shifts_further(self) -> None:
        refs = [
            ReferenceCheckResult(ref_id="R1", verdict="verified", reason="matched_doi"),
            ReferenceCheckResult(ref_id="R2", verdict="contaminated", reason="retracted", is_retracted=True),
            ReferenceCheckResult(ref_id="R3", verdict="unverified", reason="api_unavailable"),
        ]
        delta_strict = compute_evidence_sensitivity(
            self._sample_assessment(),
            refs,
            exclude_unverified=True,
        )
        self.assertEqual(delta_strict.removed_ref_ids, ["R2", "R3"])
        # evaluation_clarity loses 1 of 2 spans (50%) -> downgrades high (9) -> medium (6)
        by_axis = {a.factor: a for a in delta_strict.axis_shifts}
        self.assertEqual(by_axis["evaluation_clarity"].clean_rating, "medium")
        self.assertEqual(by_axis["evaluation_clarity"].delta_points, -3)
        # Novelty rebounds 3.0 (R2) + 0.75 (half of R3 partial_overlap) = 3.75 -> +4 (4 -> 8)
        self.assertEqual(delta_strict.delta_novelty, 4)


class TestMisquotationDetection(unittest.TestCase):
    def setUp(self) -> None:
        self.source_abstract = (
            "Large pre-trained language models store factual knowledge in their parameters. "
            "Our proposed retrieval-augmented method achieves 92.4% accuracy on clean validation "
            "splits using efficient fine-tuning without domain shift evaluation."
        )

    def test_exact_quote_with_ligature_and_whitespace_normalization(self) -> None:
        flag = check_quote_fidelity(
            cited_ref_id="R1",
            attributed_quote="ef\ufb01cient   \ufb01ne-tuning without domain shift evaluation",
            source_text=self.source_abstract,
            page=4,
            line_start=10,
            line_end=11,
        )
        self.assertEqual(flag.flag_type, "exact")
        self.assertEqual(flag.similarity_score, 1.0)
        self.assertEqual(flag.token_containment, 1.0)
        self.assertEqual(flag.page, 4)
        self.assertEqual(flag.line_start, 10)
        self.assertEqual(flag.line_end, 11)

    def test_minor_paraphrase_quote(self) -> None:
        flag = check_quote_fidelity(
            cited_ref_id="R1",
            attributed_quote="Large pre-trained language models hold factual knowledge within their parameters",
            source_text=self.source_abstract,
        )
        self.assertEqual(flag.flag_type, "minor_paraphrase")
        self.assertIsNotNone(flag.similarity_score)
        assert flag.similarity_score is not None
        self.assertGreaterEqual(flag.similarity_score, 0.80)

    def test_distorted_numeric_value_flagged_even_with_high_word_overlap(self) -> None:
        flag = check_quote_fidelity(
            cited_ref_id="R1",
            attributed_quote="achieves 98.4% accuracy on clean validation splits",
            source_text=self.source_abstract,
        )
        self.assertEqual(flag.flag_type, "distorted")
        self.assertIn("98.4%", flag.note)

    def test_distorted_wording_match(self) -> None:
        flag = check_quote_fidelity(
            cited_ref_id="R1",
            attributed_quote="our retrieval method completely solves all validation and robustness tasks",
            source_text=self.source_abstract,
        )
        self.assertEqual(flag.flag_type, "distorted")

    def test_completely_fabricated_quote_unmatched(self) -> None:
        flag = check_quote_fidelity(
            cited_ref_id="R1",
            attributed_quote="superconducting qubits teleport quantum states across orbital satellites",
            source_text=self.source_abstract,
        )
        self.assertEqual(flag.flag_type, "unmatched")
        self.assertLess(flag.similarity_score or 0.0, 0.45)

    def test_missing_source_text_returns_source_text_unavailable(self) -> None:
        refs = [ReferenceCheckResult(ref_id="R2", verdict="verified", reason="matched_doi", abstract="")]
        flags = detect_misquotations(
            [{"cited_ref_id": "R2", "quote": "Some quote from a closed-access paper."}],
            ref_results=refs,
        )
        self.assertEqual(len(flags), 1)
        self.assertEqual(flags[0].flag_type, "source_text_unavailable")
        self.assertIsNone(flags[0].similarity_score)
        self.assertEqual(
            summarize_misquotations(flags),
            {
                "total": 1,
                "exact": 0,
                "minor_paraphrase": 0,
                "distorted": 0,
                "unmatched": 0,
                "source_text_unavailable": 1,
            },
        )


class TestReferenceRouter(unittest.TestCase):
    def setUp(self) -> None:
        test_app = FastAPI()
        test_app.include_router(reference_router)
        self.client = TestClient(test_app)

    @patch("research_intelligence.reference_integrity.router.verify_references")
    def test_audit_text_endpoint_returns_valid_report(self, mock_verify) -> None:
        mock_verify.return_value = [
            ReferenceCheckResult(
                ref_id="R1",
                verdict="verified",
                reason="matched_doi",
                matched_source="crossref",
                matched_doi="10.1145/3457607",
                matched_title="A Survey on Bias and Fairness in Machine Learning",
                abstract="Fairness definitions for machine learning systems.",
            )
        ]
        resp = self.client.post(
            "/references/audit-text",
            json={
                "text": '[1] N. Mehrabi et al., "A Survey on Bias and Fairness in Machine Learning," 2021. doi:10.1145/3457607',
                "use_cache": False,
                "claim_links": [{"claim_id": "U1", "evidence_ids": ["R1"]}],
                "attributed_quotes": [{"cited_ref_id": "R1", "quote": "Fairness definitions for machine learning systems."}],
            },
        )
        self.assertEqual(resp.status_code, 200)
        report = ReferenceAuditReport.model_validate(resp.json())
        self.assertEqual(report.summary["verified"], 1)
        self.assertEqual(report.claim_statuses[0].worst_verdict, "verified")
        self.assertEqual(report.misquotations[0].flag_type, "exact")

    @patch("research_intelligence.reference_integrity.router.verify_references")
    def test_audit_pdf_endpoint_and_rejects_non_pdf(self, mock_verify) -> None:
        bad = self.client.post(
            "/references/audit-pdf",
            files={"file": ("notes.txt", b"hello", "text/plain")},
        )
        self.assertEqual(bad.status_code, 400)

        doc = fitz.open()
        page = doc.new_page()
        page.insert_text(
            (72, 72),
            'References\n[1] J. Smith, "Valid Paper Title," 2022. doi:10.1000/ok1\n',
        )
        pdf_bytes = doc.tobytes()
        doc.close()

        mock_verify.return_value = [
            ReferenceCheckResult(
                ref_id="R1",
                verdict="contaminated",
                reason="retracted",
                is_retracted=True,
                matched_doi="10.1000/ok1",
            )
        ]
        resp = self.client.post(
            "/references/audit-pdf",
            files={"file": ("sample.pdf", pdf_bytes, "application/pdf")},
            data={"use_cache": "false"},
        )
        self.assertEqual(resp.status_code, 200)
        report = ReferenceAuditReport.model_validate(resp.json())
        self.assertEqual(report.summary["contaminated"], 1)
        self.assertEqual(report.verdicts[0].reason, "retracted")

    def test_sensitivity_endpoint_returns_valid_delta(self) -> None:
        payload = {
            "assessment": {
                "novelty_assessment": {
                    "novelty_score": 4,
                    "novelty_tier": "moderate",
                    "overlaps": [
                        {
                            "dimension": "method",
                            "severity": "direct_collision",
                            "explanation": "Overlap.",
                            "citations": [{"paper_id": "R1", "evidence": "Same."}],
                        }
                    ],
                },
                "feasibility_assessment": {
                    "feasibility_score": 9,
                    "overall_feasibility": "high",
                    "factors": [
                        {
                            "factor": "data_availability",
                            "rating": "high",
                            "supporting_spans": [{"source": "evidence_paper", "ref_id": "R1"}],
                        }
                    ],
                },
            },
            "verdicts": [
                {"ref_id": "R1", "verdict": "contaminated", "reason": "retracted", "is_retracted": True}
            ],
        }
        resp = self.client.post("/references/sensitivity", json=payload)
        self.assertEqual(resp.status_code, 200)
        delta = SensitivityDelta.model_validate(resp.json())
        self.assertEqual(delta.scoring_method, "deterministic_sensitivity_bound")
        self.assertEqual(delta.delta_novelty, 3)
        self.assertEqual(delta.removed_ref_ids, ["R1"])


class TestMultiStyleExtractorAndGuard(unittest.TestCase):
    def test_extracts_titles_across_five_citation_styles_and_line_wrap_hyphens(self) -> None:
        text = (
            "References\n"
            '[1] P. Lewis, E. Perez, "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks," NeurIPS, 2020.\n'
            "2. Mehrabi, N., Morstatter, F., & Lerman, K. (2021). A Survey on Bias and Fairness in Machine Learning. ACM Computing Surveys, 54(6), 1-35.\n"
            "3. Smith, J., Lee, K.: Scalable Graph Partitioning for Distributed Training. In: Proc. LNCS 13452, pp. 112-128 (2022)\n"
            "4. Brown, T. B. 2020. Language Models Are Few-Shot Learners. In Proceedings of the 34th Conference on Neural Information Processing Systems, pp. 1877-1901.\n"
            "5. OpenAI Research Dataset. (2023). Benchmark Evaluation Corpus for Reasoning Tasks. https://example.org/dataset. Last accessed 2024/05/10.\n"
            "[6] A. Patel, \"Adaptive segmen- tation and optimiza- tion in medical imaging,\" IEEE Trans. Med., 2024.\n"
        )
        refs = extract_references_from_text(text, page=10, require_heading=True)
        self.assertEqual(len(refs), 6)

        # IEEE quoted
        self.assertEqual(refs[0].title, "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks")
        # APA author-year
        self.assertEqual(refs[1].title, "A Survey on Bias and Fairness in Machine Learning")
        # Springer / LNCS
        self.assertEqual(refs[2].title, "Scalable Graph Partitioning for Distributed Training")
        # ACM
        self.assertEqual(refs[3].title, "Language Models Are Few-Shot Learners")
        # Web / dataset with Last accessed + URL stripped
        self.assertEqual(refs[4].title, "Benchmark Evaluation Corpus for Reasoning Tasks")
        self.assertNotIn("accessed", refs[4].title.lower())
        self.assertNotIn("http", refs[4].title.lower())
        # Mid-word line-wrap hyphens rejoined
        self.assertEqual(refs[5].title, "Adaptive segmentation and optimization in medical imaging")

    def test_verifier_downgrades_implausible_title_clean_miss_to_unverified(self) -> None:
        noisy_ref = ParsedReference(
            ref_id="R9",
            raw_text="In: Proceedings of the International Workshop, pp. 12-20, 2021.",
            title="In: Proceedings of the International Workshop, pp. 12-20",
            authors=["Workshop"],
            year=2021,
        )

        def clean_miss(request: httpx.Request) -> httpx.Response:
            if "api.crossref.org" in str(request.url):
                return httpx.Response(200, json={"message": {"items": []}})
            return httpx.Response(200, json={"results": []})

        with _mock_client(clean_miss) as client:
            res = verify_reference(noisy_ref, client=client, use_cache=False, sleep_fn=lambda _: None)
        self.assertEqual(res.verdict, "unverified")
        self.assertEqual(res.reason, "insufficient_metadata")

    def test_unnumbered_leading_capitals_retained_and_markers_stripped(self) -> None:
        text = (
            "References\n"
            "Carter, A. (2022). Distributed Caching Under High Concurrency. Journal of Systems.\n"
            "[1] Henderson, M. (2021). Adaptive Routing Protocols for Edge Networks. IEEE Press.\n"
            "2. Miller, R. (2020). Reliable Consensus in Asynchronous Clusters. ACM Press.\n"
            "• Nelson, S. (2023). Formal Verification of Memory Allocators. Tech Report.\n"
        )
        refs = extract_references_from_text(text, page=5, require_heading=True)
        self.assertEqual(len(refs), 4)
        self.assertEqual(refs[0].authors[0], "Carter")
        self.assertEqual(refs[0].title, "Distributed Caching Under High Concurrency")
        self.assertEqual(refs[1].authors[0], "Henderson")
        self.assertEqual(refs[1].title, "Adaptive Routing Protocols for Edge Networks")
        self.assertEqual(refs[2].authors[0], "Miller")
        self.assertEqual(refs[2].title, "Reliable Consensus in Asynchronous Clusters")
        self.assertEqual(refs[3].authors[0], "Nelson")
        self.assertEqual(refs[3].title, "Formal Verification of Memory Allocators")

    def test_exact_title_year_match_with_initials_only_authors_not_contaminated(self) -> None:
        ref = ParsedReference(
            ref_id="R10",
            raw_text="A. B., C. D. (2022). Scalable Indexing for Streaming Time Series.",
            title="Scalable Indexing for Streaming Time Series",
            authors=["A. B.", "C. D."],
            year=2022,
        )

        def handler(request: httpx.Request) -> httpx.Response:
            if "api.crossref.org" in str(request.url):
                return httpx.Response(200, json={"message": {"items": []}})
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "id": "https://openalex.org/W777777",
                            "title": "Scalable Indexing for Streaming Time Series",
                            "publication_year": 2022,
                            "is_retracted": False,
                            "authorships": [{"author": {"display_name": "Jordan Example"}}],
                        }
                    ]
                },
            )

        with _mock_client(handler) as client:
            res = verify_reference(ref, client=client, use_cache=False, sleep_fn=lambda _: None)
        self.assertEqual(res.verdict, "verified")
        self.assertEqual(res.reason, "matched_title")

    def test_url_only_web_resource_clean_miss_returns_unverified(self) -> None:
        ref = ParsedReference(
            ref_id="R11",
            raw_text="Example Org. (2024). Developer Documentation Guide for Data Pipelines. https://example.org/docs/guide",
            title="Developer Documentation Guide for Data Pipelines",
            authors=["Example Org"],
            year=2024,
        )

        def clean_miss(request: httpx.Request) -> httpx.Response:
            if "api.crossref.org" in str(request.url):
                return httpx.Response(200, json={"message": {"items": []}})
            return httpx.Response(200, json={"results": []})

        with _mock_client(clean_miss) as client:
            res = verify_reference(ref, client=client, use_cache=False, sleep_fn=lambda _: None)
        self.assertEqual(res.verdict, "unverified")
        self.assertEqual(res.reason, "insufficient_metadata")

    def test_line_wrapped_dois_rejoined_and_trailing_hyphen_falls_back_to_title(self) -> None:
        text = (
            "References\n"
            '[1] J. Rivera, "Adaptive Graph Sampling for Streaming Data," 2023. doi:10.1000/abc-\n'
            "def123.\n"
            '[2] K. Tanaka, "Structured Retrieval Under Noise," 2024. https://doi.org/10.1145/\n'
            "9876543]\n"
        )
        refs = extract_references_from_text(text, page=7, require_heading=True)
        self.assertEqual(len(refs), 2)
        self.assertEqual(refs[0].doi, "10.1000/abc-def123")
        self.assertEqual(refs[1].doi, "10.1145/9876543")

        # Truncated DOI ending in '-' must NOT return contaminated (not_found); falls back to title search.
        trunc_ref = ParsedReference(
            ref_id="R1",
            raw_text='K. Tanaka, "Structured Retrieval Under Noise," 2024. doi:10.1145/9876-',
            doi="10.1145/9876-",
            title="Structured Retrieval Under Noise",
            authors=["Tanaka"],
            year=2024,
        )

        def handler(request: httpx.Request) -> httpx.Response:
            url = str(request.url)
            if "/works/10.1145" in url or "doi.org/10.1145" in url:
                return httpx.Response(404)
            if "api.crossref.org" in url:
                return httpx.Response(200, json={"message": {"items": []}})
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "id": "https://openalex.org/W55555",
                            "title": "Structured Retrieval Under Noise",
                            "publication_year": 2024,
                            "is_retracted": False,
                            "authorships": [{"author": {"display_name": "K. Tanaka"}}],
                        }
                    ]
                },
            )

        with _mock_client(handler) as client:
            res = verify_reference(trunc_ref, client=client, use_cache=False, sleep_fn=lambda _: None)
        self.assertEqual(res.verdict, "verified")
        self.assertEqual(res.reason, "matched_title")

    def test_org_or_title_first_year_entries_split_cleanly(self) -> None:
        text = (
            "References\n"
            "Carter, A. (2021). Distributed Indexing Methods. Journal of Systems, 12(3), 10-25.\n"
            "National Data Standards Board (2023). Technical Guidelines for Citation Quality. https://example.org/spec\n"
            "Global Benchmarking Consortium (2024). Open Evaluation Suite Manual. pp. 1-40.\n"
        )
        refs = extract_references_from_text(text, page=8, require_heading=True)
        self.assertEqual(len(refs), 3)
        self.assertEqual(refs[0].authors[0], "Carter")
        self.assertEqual(refs[1].year, 2023)
        self.assertEqual(refs[1].title, "Technical Guidelines for Citation Quality")
        self.assertEqual(refs[2].year, 2024)
        self.assertEqual(refs[2].title, "Open Evaluation Suite Manual")

    def test_living_encyclopedia_reference_year_delta_returns_unverified(self) -> None:
        # Both URL-less and URL-bearing living/encyclopedia refs with a large year delta stay unverified.
        cases = [
            ParsedReference(
                ref_id="R12",
                raw_text="Online Encyclopedia of Algorithms (2024). Graph Partitioning Methods.",
                title="Graph Partitioning Methods",
                authors=["Online Encyclopedia"],
                year=2024,
            ),
            ParsedReference(
                ref_id="R13",
                raw_text="Wikipedia (2024). Graph Partitioning Methods. https://en.wikipedia.org/wiki/Graph_partition",
                title="Graph Partitioning Methods",
                authors=["Wikipedia"],
                year=2024,
            ),
        ]

        def handler(request: httpx.Request) -> httpx.Response:
            if "api.crossref.org" in str(request.url):
                return httpx.Response(200, json={"message": {"items": []}})
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "id": "https://openalex.org/W88888",
                            "title": "Graph Partitioning Methods",
                            "publication_year": 2010,
                            "is_retracted": False,
                            "authorships": [{"author": {"display_name": "Alex Example"}}],
                        }
                    ]
                },
            )

        with _mock_client(handler) as client:
            for ref in cases:
                res = verify_reference(ref, client=client, use_cache=False, sleep_fn=lambda _: None)
                self.assertEqual(res.verdict, "unverified")
                self.assertEqual(res.reason, "insufficient_metadata")

    def test_cache_key_separates_same_doi_with_mismatched_title_and_year(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache = ReferenceCache(cache_dir=Path(tmp), ttl_seconds=3600)
            clean_ref = ParsedReference(
                ref_id="R1",
                raw_text='N. Mehrabi, "A Survey on Bias and Fairness in Machine Learning," 2021. doi:10.1145/3457607',
                doi="10.1145/3457607",
                title="A Survey on Bias and Fairness in Machine Learning",
                authors=["Mehrabi"],
                year=2021,
            )
            bad_ref = ParsedReference(
                ref_id="R2",
                raw_text='FakeAuthor, "A Survey on Bias and Fairness in Machine Learning," 2013. doi:10.1145/3457607',
                doi="10.1145/3457607",
                title="A Survey on Bias and Fairness in Machine Learning",
                authors=["FakeAuthor"],
                year=2013,
            )

            def handler(request: httpx.Request) -> httpx.Response:
                if "api.crossref.org" in str(request.url):
                    return httpx.Response(
                        200,
                        json={
                            "message": {
                                "DOI": "10.1145/3457607",
                                "title": ["A Survey on Bias and Fairness in Machine Learning"],
                                "author": [{"given": "Ninareh", "family": "Mehrabi"}],
                                "issued": {"date-parts": [[2021]]},
                            }
                        },
                    )
                return httpx.Response(404)

            with _mock_client(handler) as client:
                r_clean = verify_reference(clean_ref, client=client, cache=cache, sleep_fn=lambda _: None)
                self.assertEqual(r_clean.verdict, "verified")
                # Must NOT reuse clean_ref's cached 'verified' verdict!
                self.assertIsNone(cache.get(bad_ref))
                r_bad = verify_reference(bad_ref, client=client, cache=cache, sleep_fn=lambda _: None)
                self.assertEqual(r_bad.verdict, "contaminated")
                self.assertEqual(r_bad.reason, "metadata_mismatch")

    def test_partial_doiless_title_match_with_year_delta_stays_unverified(self) -> None:
        # 0.82-range fuzzy title match with year delta 6 on a DOI-less book/report is ambiguous, not contaminated.
        ref = ParsedReference(
            ref_id="R14",
            raw_text='R. Carter, "Foundations of Empirical Software Engineering," Technical Report, 2018.',
            title="Foundations of Empirical Software Engineering",
            authors=["Carter"],
            year=2018,
        )

        def handler(request: httpx.Request) -> httpx.Response:
            if "api.crossref.org" in str(request.url):
                return httpx.Response(200, json={"message": {"items": []}})
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "id": "https://openalex.org/W44444",
                            "title": "Foundations of Empirical Software",
                            "publication_year": 2012,
                            "is_retracted": False,
                            "authorships": [{"author": {"display_name": "Other Author"}}],
                        }
                    ]
                },
            )

        with _mock_client(handler) as client:
            res = verify_reference(ref, client=client, use_cache=False, sleep_fn=lambda _: None)
        self.assertEqual(res.verdict, "unverified")
        self.assertEqual(res.reason, "insufficient_metadata")

    def test_verify_references_wall_clock_cap_marks_remaining_unverified(self) -> None:
        refs = [
            ParsedReference(ref_id="R1", raw_text='A. Smith, "First Long Title," 2022.', title="First Long Title", authors=["Smith"], year=2022),
            ParsedReference(ref_id="R2", raw_text='B. Jones, "Second Long Title," 2023.', title="Second Long Title", authors=["Jones"], year=2023),
        ]
        with _mock_client(lambda _: httpx.Response(200, json={"message": {"items": []}, "results": []})) as client:
            # max_total_seconds=0 forces immediate deadline expiry without network delay
            results = verify_references(refs, client=client, use_cache=False, max_total_seconds=0.0)
        self.assertEqual(len(results), 2)
        self.assertTrue(all(r.verdict == "unverified" and r.reason == "api_unavailable" for r in results))


class TestJoinedAssessmentReferenceIntegrity(unittest.TestCase):
    @patch("research_intelligence.reference_integrity.router.verify_references")
    def test_assess_pdf_attaches_reference_integrity_on_fresh_and_v9_cache_hit(self, mock_verify) -> None:
        from research_intelligence import api as ri_api

        doc = fitz.open()
        page = doc.new_page()
        page.insert_text(
            (72, 72),
            'References\n[1] J. Smith, "Clean Survey of Graph Methods," 2022. doi:10.1000/ok1\n',
        )
        pdf_bytes = doc.tobytes()
        doc.close()

        mock_verify.return_value = [
            ReferenceCheckResult(
                ref_id="R1",
                verdict="contaminated",
                reason="retracted",
                is_retracted=True,
                matched_doi="10.1000/ok1",
                abstract="Graph indexing scales well on large corpora.",
            )
        ]

        fake_assessment = {
            "idea": "Assess uploaded paper: demo.pdf",
            "provider": "gemini",
            "active_collection": "ai_ml_papers",
            "retrieved_evidence": [],
            "novelty_assessment": {
                "novelty_score": 5,
                "novelty_tier": "moderate",
                "core_verdict": "Ok.",
                "overlaps": [
                    {
                        "dimension": "method",
                        "severity": "direct_collision",
                        "explanation": "Overlap.",
                        "citations": [{"paper_id": "R1", "evidence": "Same."}],
                    }
                ],
            },
            "feasibility_assessment": {
                "feasibility_score": 8,
                "overall_feasibility": "high",
                "estimated_compute": "1 GPU",
                "factors": [
                    {
                        "factor": "data_availability",
                        "rating": "high",
                        "supporting_spans": [{"source": "evidence_paper", "ref_id": "R1"}],
                    }
                ],
            },
            "gaps": {"gap_confidence": "low", "summary": "Ok.", "gaps": [], "corpus_blind_spots": []},
            "claim_evidence_links": [
                {
                    "claim_id": "U1",
                    "evidence_ids": ["R1"],
                    "supporting_spans": [
                        {
                            "source": "evidence_paper",
                            "ref_id": "R1",
                            "quote": "Graph indexing scales well on large corpora.",
                        }
                    ],
                }
            ],
            "markdown_report": "# Report",
        }

        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(ri_api, "REPORTS_DIR", Path(tmp)), \
                 patch.object(ri_api, "run_assessment", return_value=dict(fake_assessment)) as mock_run:
                client = TestClient(ri_api.app)
                # 1. Fresh run attaches reference_integrity + sensitivity delta
                r1 = client.post(
                    "/assess-pdf",
                    data={"idea": "Assess uploaded paper: demo.pdf"},
                    files={"file": ("demo.pdf", pdf_bytes, "application/pdf")},
                )
                self.assertEqual(r1.status_code, 200)
                body1 = r1.json()
                self.assertIn("reference_integrity", body1)
                report1 = ReferenceAuditReport.model_validate(body1["reference_integrity"])
                self.assertEqual(report1.summary["contaminated"], 1)
                self.assertEqual(report1.claim_statuses[0].worst_verdict, "contaminated")
                self.assertEqual(report1.misquotations[0].flag_type, "exact")
                self.assertIsNotNone(report1.sensitivity)
                assert report1.sensitivity is not None
                self.assertEqual(report1.sensitivity.delta_novelty, 3)
                self.assertEqual(mock_run.call_count, 1)

                # 2. Simulate a legacy v9 cache entry WITHOUT reference_integrity -> still reused (0 LLM calls)
                cache_files = list((Path(tmp) / "cache").glob("*.json"))
                self.assertEqual(len(cache_files), 1)
                cached_payload = json.loads(cache_files[0].read_text(encoding="utf-8"))
                cached_payload.pop("reference_integrity", None)
                cache_files[0].write_text(json.dumps(cached_payload), encoding="utf-8")

                r2 = client.post(
                    "/assess-pdf",
                    data={"idea": "Assess uploaded paper: demo.pdf"},
                    files={"file": ("demo.pdf", pdf_bytes, "application/pdf")},
                )
                self.assertEqual(r2.status_code, 200)
                body2 = r2.json()
                self.assertTrue(body2["cached"])
                self.assertIn("reference_integrity", body2)
                self.assertEqual(mock_run.call_count, 1)  # Zero extra LLM calls!


if __name__ == "__main__":
    unittest.main()
