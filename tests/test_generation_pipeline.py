"""
Integration tests for the GenerationPipeline.

All LLM calls are mocked — no real API calls are made.
Tests verify the full orchestration flow: prompt building → generation →
citation parsing → verification → confidence scoring → result structure.
"""

from __future__ import annotations

import pytest
from unittest.mock import MagicMock

from src.generation.citation_parser import VerifiedCitation
from src.generation.pipeline import GenerationPipeline, GenerationResult, IDontKnowDetail
from src.retrieval.fusion import FusedResult
from src.retrieval.retriever import RetrievalResult


# ── Helpers ───────────────────────────────────────────────────────────────────

def _make_chunk(
    chunk_id: str = "c1",
    text: str = "Docker is a containerisation platform used to package applications.",
    source: str = "/docs/docker.md",
    rerank_score: float = 0.85,
) -> FusedResult:
    return FusedResult(
        id=chunk_id,
        text=text,
        metadata={"source_file": source, "section_heading": "Overview"},
        rrf_score=0.05,
        rerank_score=rerank_score,
    )


def _make_retrieval_result(chunks: list[FusedResult], query: str = "What is Docker?") -> RetrievalResult:
    return RetrievalResult(
        query=query,
        results=chunks,
        total_dense_candidates=len(chunks),
        total_sparse_candidates=len(chunks),
        total_fused_candidates=len(chunks),
        reranker_applied=True,
        elapsed_ms=50.0,
    )


def _make_settings(
    judge_enabled: bool = True,
    threshold: float = 0.25,
    ret_w: float = 0.4,
    cit_w: float = 0.4,
    comp_w: float = 0.2,
):
    s = MagicMock()
    s.JUDGE_ENABLED = judge_enabled
    s.CONFIDENCE_RETRIEVAL_THRESHOLD = threshold
    s.CONFIDENCE_RETRIEVAL_WEIGHT = ret_w
    s.CONFIDENCE_CITATION_WEIGHT = cit_w
    s.CONFIDENCE_COMPLETENESS_WEIGHT = comp_w
    return s


def _build_pipeline(
    llm_answer: str = "Docker is a platform [1]. It enables containerisation [1].",
    judge_verdict: str = "SUPPORTED",
    completeness: str = "COMPLETE",
    judge_enabled: bool = True,
    threshold: float = 0.25,
) -> tuple[GenerationPipeline, MagicMock, MagicMock]:
    """
    Build a GenerationPipeline with fully mocked LLM and judge clients.
    Returns (pipeline, mock_llm, mock_judge).
    """
    mock_llm = MagicMock()
    mock_llm.complete.return_value = llm_answer

    mock_judge = MagicMock()
    # Alternate between citation verdict and completeness verdict based on call count.
    call_count = {"n": 0}
    def _judge_response(system, user):
        call_count["n"] += 1
        if "COMPLETE" in system:
            return f"VERDICT: {completeness}"
        return f"VERDICT: {judge_verdict}\nRATIONALE: The passage supports this."
    mock_judge.complete.side_effect = _judge_response

    settings = _make_settings(judge_enabled=judge_enabled, threshold=threshold)

    pipeline = GenerationPipeline(
        llm_client=mock_llm,
        judge_client=mock_judge,
        settings=settings,
    )
    return pipeline, mock_llm, mock_judge


# ── Happy path ────────────────────────────────────────────────────────────────

class TestGenerationPipelineHappy:
    def test_returns_generation_result(self):
        pipeline, _, _ = _build_pipeline()
        chunks = [_make_chunk()]
        result = pipeline.generate("What is Docker?", _make_retrieval_result(chunks))
        assert isinstance(result, GenerationResult)

    def test_answer_is_llm_output(self):
        answer = "Docker enables containers [1]."
        pipeline, _, _ = _build_pipeline(llm_answer=answer)
        chunks = [_make_chunk()]
        result = pipeline.generate("What is Docker?", _make_retrieval_result(chunks))
        assert result.answer == answer

    def test_is_idk_false_on_happy_path(self):
        pipeline, _, _ = _build_pipeline()
        chunks = [_make_chunk(rerank_score=0.9)]
        result = pipeline.generate("q?", _make_retrieval_result(chunks))
        assert result.is_idk is False

    def test_query_in_result(self):
        pipeline, _, _ = _build_pipeline()
        chunks = [_make_chunk()]
        query = "How does Docker work?"
        result = pipeline.generate(query, _make_retrieval_result(chunks, query))
        assert result.query == query

    def test_chunks_used_populated(self):
        pipeline, _, _ = _build_pipeline()
        chunks = [_make_chunk("c1"), _make_chunk("c2")]
        result = pipeline.generate("q?", _make_retrieval_result(chunks))
        assert len(result.chunks_used) == 2

    def test_elapsed_ms_positive(self):
        pipeline, _, _ = _build_pipeline()
        result = pipeline.generate("q?", _make_retrieval_result([_make_chunk()]))
        assert result.elapsed_ms > 0

    def test_llm_called_once(self):
        pipeline, mock_llm, _ = _build_pipeline()
        pipeline.generate("q?", _make_retrieval_result([_make_chunk()]))
        mock_llm.complete.assert_called_once()

    def test_confidence_report_populated(self):
        pipeline, _, _ = _build_pipeline()
        result = pipeline.generate("q?", _make_retrieval_result([_make_chunk()]))
        assert result.confidence.composite_score >= 0.0
        assert result.confidence.composite_score <= 1.0


# ── Citation parsing integration ──────────────────────────────────────────────

class TestCitationIntegration:
    def test_parsed_citations_found(self):
        pipeline, _, _ = _build_pipeline(llm_answer="Docker uses layers [1].")
        result = pipeline.generate("q?", _make_retrieval_result([_make_chunk()]))
        assert len(result.parsed_citations) >= 1
        assert result.parsed_citations[0].index == 1

    def test_verified_citations_with_judge(self):
        pipeline, _, _ = _build_pipeline(
            llm_answer="Docker uses layers [1].",
            judge_verdict="SUPPORTED",
            judge_enabled=True,
        )
        result = pipeline.generate("q?", _make_retrieval_result([_make_chunk()]))
        assert len(result.verified_citations) >= 1
        assert result.verified_citations[0].supported is True

    def test_unsupported_citation_flagged(self):
        pipeline, _, _ = _build_pipeline(
            llm_answer="Docker uses magic [1].",
            judge_verdict="UNSUPPORTED",
            judge_enabled=True,
        )
        result = pipeline.generate("q?", _make_retrieval_result([_make_chunk()]))
        assert any(not vc.supported for vc in result.verified_citations)

    def test_no_judge_when_disabled(self):
        pipeline, _, mock_judge = _build_pipeline(
            llm_answer="Answer without citations.",
            judge_enabled=False,
        )
        result = pipeline.generate("q?", _make_retrieval_result([_make_chunk()]))
        assert result.verified_citations == []

    def test_no_citations_in_answer(self):
        pipeline, _, _ = _build_pipeline(llm_answer="A general answer with no refs.")
        result = pipeline.generate("q?", _make_retrieval_result([_make_chunk()]))
        assert result.parsed_citations == []
        assert result.verified_citations == []


# ── IDK path ──────────────────────────────────────────────────────────────────

class TestIDKPath:
    def test_idk_triggered_when_low_retrieval(self):
        """Threshold=0.9; chunks with rerank_score=0.1 → IDK path."""
        pipeline, _, _ = _build_pipeline(threshold=0.9)
        chunks = [_make_chunk(rerank_score=0.1)]
        result = pipeline.generate("q?", _make_retrieval_result(chunks))
        assert result.is_idk is True

    def test_idk_result_has_detail(self):
        pipeline, _, _ = _build_pipeline(threshold=0.9)
        chunks = [_make_chunk(rerank_score=0.1)]
        result = pipeline.generate("q?", _make_retrieval_result(chunks))
        assert result.idk_detail is not None
        assert isinstance(result.idk_detail, IDontKnowDetail)

    def test_idk_no_llm_generation_called_with_empty_corpus(self):
        """If there are NO chunks at all and threshold > 0, LLM should not be called
        for the main generation step."""
        pipeline, mock_llm, _ = _build_pipeline(threshold=0.5)
        result = pipeline.generate("q?", _make_retrieval_result([]))  # zero chunks
        assert result.is_idk is True
        # LLM may be called for partial answer if chunks exist; not called for main gen
        main_gen_calls = [
            call for call in mock_llm.complete.call_args_list
            if "Answer ONLY using the numbered context" in str(call)
        ]
        assert len(main_gen_calls) == 0

    def test_idk_suggested_sources(self):
        pipeline, _, _ = _build_pipeline(threshold=0.9)
        chunks = [_make_chunk(source="/docs/onboarding.md", rerank_score=0.1)]
        result = pipeline.generate("q?", _make_retrieval_result(chunks))
        assert "/docs/onboarding.md" in result.idk_detail.suggested_sources

    def test_idk_confidence_below_threshold(self):
        threshold = 0.9
        pipeline, _, _ = _build_pipeline(threshold=threshold)
        chunks = [_make_chunk(rerank_score=0.1)]
        result = pipeline.generate("q?", _make_retrieval_result(chunks))
        assert result.confidence.retrieval_confidence < threshold

    def test_no_verified_citations_on_idk_path(self):
        pipeline, _, _ = _build_pipeline(threshold=0.9)
        chunks = [_make_chunk(rerank_score=0.05)]
        result = pipeline.generate("q?", _make_retrieval_result(chunks))
        assert result.verified_citations == []


# ── Output format ─────────────────────────────────────────────────────────────

class TestGenerationResultOutput:
    def test_pretty_print_contains_query(self):
        pipeline, _, _ = _build_pipeline()
        query = "How does Redis work?"
        result = pipeline.generate(query, _make_retrieval_result([_make_chunk()], query))
        output = result.pretty_print()
        assert query in output

    def test_pretty_print_contains_confidence(self):
        pipeline, _, _ = _build_pipeline()
        result = pipeline.generate("q?", _make_retrieval_result([_make_chunk()]))
        assert "Confidence:" in result.pretty_print()

    def test_to_dict_has_required_keys(self):
        pipeline, _, _ = _build_pipeline()
        result = pipeline.generate("q?", _make_retrieval_result([_make_chunk()]))
        d = result.to_dict()
        for key in ("query", "answer", "is_idk", "confidence", "citations", "chunks_used", "elapsed_ms"):
            assert key in d, f"Missing key in to_dict(): {key}"

    def test_to_dict_confidence_structure(self):
        pipeline, _, _ = _build_pipeline()
        result = pipeline.generate("q?", _make_retrieval_result([_make_chunk()]))
        conf = result.to_dict()["confidence"]
        for key in ("composite", "retrieval", "citation_coverage", "answer_completeness"):
            assert key in conf
