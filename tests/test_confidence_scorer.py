"""Unit tests for the confidence scorer."""

from __future__ import annotations

import pytest
from unittest.mock import MagicMock

from src.generation.citation_parser import VerifiedCitation
from src.generation.confidence_scorer import ConfidenceReport, ConfidenceScorer
from src.retrieval.fusion import FusedResult


# ── Helpers ───────────────────────────────────────────────────────────────────

def _make_settings(
    ret_w: float = 0.4,
    cit_w: float = 0.4,
    comp_w: float = 0.2,
    threshold: float = 0.25,
):
    settings = MagicMock()
    settings.CONFIDENCE_RETRIEVAL_WEIGHT = ret_w
    settings.CONFIDENCE_CITATION_WEIGHT = cit_w
    settings.CONFIDENCE_COMPLETENESS_WEIGHT = comp_w
    settings.CONFIDENCE_RETRIEVAL_THRESHOLD = threshold
    return settings


def _make_chunk(rerank_score: float = 0.8, rrf_score: float = 0.05) -> FusedResult:
    chunk = MagicMock(spec=FusedResult)
    chunk.rerank_score = rerank_score
    chunk.rrf_score = rrf_score
    chunk.metadata = {}
    return chunk


def _make_verified(supported: bool) -> VerifiedCitation:
    vc = MagicMock(spec=VerifiedCitation)
    vc.supported = supported
    return vc


def _mock_judge(verdict: str = "COMPLETE") -> MagicMock:
    judge = MagicMock()
    judge.complete.return_value = f"VERDICT: {verdict}"
    return judge


# ── Retrieval confidence ──────────────────────────────────────────────────────

class TestRetrievalConfidence:
    def test_perfect_rerank_scores(self):
        scorer = ConfidenceScorer(_make_settings(), _mock_judge())
        chunks = [_make_chunk(1.0), _make_chunk(1.0)]
        score = scorer._retrieval_confidence(chunks)
        assert score == pytest.approx(1.0)

    def test_zero_rerank_scores(self):
        scorer = ConfidenceScorer(_make_settings(), _mock_judge())
        chunks = [_make_chunk(0.0), _make_chunk(0.0)]
        score = scorer._retrieval_confidence(chunks)
        assert score == pytest.approx(0.0)

    def test_mean_of_mixed_scores(self):
        scorer = ConfidenceScorer(_make_settings(), _mock_judge())
        chunks = [_make_chunk(0.6), _make_chunk(0.8)]
        score = scorer._retrieval_confidence(chunks)
        assert score == pytest.approx(0.7, abs=0.01)

    def test_empty_chunks_returns_zero(self):
        scorer = ConfidenceScorer(_make_settings(), _mock_judge())
        assert scorer._retrieval_confidence([]) == pytest.approx(0.0)

    def test_fallback_to_rrf_when_no_rerank(self):
        scorer = ConfidenceScorer(_make_settings(), _mock_judge())
        chunk = _make_chunk()
        chunk.rerank_score = None
        chunk.rrf_score = 0.05
        score = scorer._retrieval_confidence([chunk])
        assert 0.0 <= score <= 1.0

    def test_clamped_to_one(self):
        scorer = ConfidenceScorer(_make_settings(), _mock_judge())
        chunks = [_make_chunk(2.0)]  # unreasonably high
        score = scorer._retrieval_confidence(chunks)
        assert score <= 1.0


# ── Citation coverage ─────────────────────────────────────────────────────────

class TestCitationCoverage:
    def test_all_supported_returns_one(self):
        scorer = ConfidenceScorer(_make_settings(), _mock_judge())
        verified = [_make_verified(True), _make_verified(True)]
        assert scorer._citation_coverage(verified) == pytest.approx(1.0)

    def test_none_supported_returns_zero(self):
        scorer = ConfidenceScorer(_make_settings(), _mock_judge())
        verified = [_make_verified(False), _make_verified(False)]
        assert scorer._citation_coverage(verified) == pytest.approx(0.0)

    def test_half_supported(self):
        scorer = ConfidenceScorer(_make_settings(), _mock_judge())
        verified = [_make_verified(True), _make_verified(False)]
        assert scorer._citation_coverage(verified) == pytest.approx(0.5)

    def test_no_citations_returns_one(self):
        """No citations = no unsupported claims = full citation coverage."""
        scorer = ConfidenceScorer(_make_settings(), _mock_judge())
        assert scorer._citation_coverage([]) == pytest.approx(1.0)


# ── Answer completeness ───────────────────────────────────────────────────────

class TestAnswerCompleteness:
    def test_complete_verdict_returns_one(self):
        scorer = ConfidenceScorer(_make_settings(), _mock_judge("COMPLETE"))
        score = scorer._answer_completeness("q?", "answer")
        assert score == pytest.approx(1.0)

    def test_incomplete_verdict_returns_zero(self):
        scorer = ConfidenceScorer(_make_settings(), _mock_judge("INCOMPLETE"))
        score = scorer._answer_completeness("q?", "answer")
        assert score == pytest.approx(0.0)

    def test_judge_failure_returns_half(self):
        bad_judge = MagicMock()
        bad_judge.complete.side_effect = RuntimeError("timeout")
        scorer = ConfidenceScorer(_make_settings(), bad_judge)
        score = scorer._answer_completeness("q?", "answer")
        assert score == pytest.approx(0.5)

    def test_unparseable_response_returns_half(self):
        unclear_judge = MagicMock()
        unclear_judge.complete.return_value = "I'm not sure about this."
        scorer = ConfidenceScorer(_make_settings(), unclear_judge)
        score = scorer._answer_completeness("q?", "answer")
        assert score == pytest.approx(0.5)


# ── Composite scoring ─────────────────────────────────────────────────────────

class TestCompositeScore:
    def test_perfect_score(self):
        scorer = ConfidenceScorer(_make_settings(), _mock_judge("COMPLETE"))
        chunks = [_make_chunk(1.0)]
        verified = [_make_verified(True)]
        report = scorer.score("q?", "answer", chunks, verified)
        assert report.composite_score == pytest.approx(1.0, abs=0.05)

    def test_zero_score_when_all_zero(self):
        scorer = ConfidenceScorer(_make_settings(), _mock_judge("INCOMPLETE"))
        chunks = [_make_chunk(0.0)]
        verified = [_make_verified(False)]
        report = scorer.score("q?", "answer", chunks, verified)
        # retrieval=0, citation=0, completeness=0 → composite=0
        assert report.composite_score == pytest.approx(0.0)

    def test_weighted_combination(self):
        # ret=1.0, cit=0.0, comp=1.0, weights 0.4/0.4/0.2 → 0.4*1 + 0.4*0 + 0.2*1 = 0.6
        scorer = ConfidenceScorer(_make_settings(0.4, 0.4, 0.2), _mock_judge("COMPLETE"))
        chunks = [_make_chunk(1.0)]
        verified = [_make_verified(False)]
        report = scorer.score("q?", "answer", chunks, verified)
        assert report.composite_score == pytest.approx(0.6, abs=0.05)

    def test_composite_clamped_to_one(self):
        scorer = ConfidenceScorer(_make_settings(0.5, 0.5, 0.5), _mock_judge("COMPLETE"))
        chunks = [_make_chunk(1.0)]
        verified = [_make_verified(True)]
        report = scorer.score("q?", "answer", chunks, verified)
        assert report.composite_score <= 1.0

    def test_returns_confidence_report(self):
        scorer = ConfidenceScorer(_make_settings(), _mock_judge())
        report = scorer.score("q?", "answer", [_make_chunk()], [])
        assert isinstance(report, ConfidenceReport)

    def test_weights_in_report(self):
        scorer = ConfidenceScorer(_make_settings(0.3, 0.5, 0.2), _mock_judge())
        report = scorer.score("q?", "answer", [_make_chunk()], [])
        assert report.weights["retrieval"] == pytest.approx(0.3)
        assert report.weights["citation"] == pytest.approx(0.5)

    def test_is_low_confidence(self):
        scorer = ConfidenceScorer(_make_settings(), _mock_judge("INCOMPLETE"))
        chunks = [_make_chunk(0.1)]
        verified = [_make_verified(False)]
        report = scorer.score("q?", "answer", chunks, verified)
        assert report.is_low_confidence(0.5) is True

    def test_summary_string(self):
        scorer = ConfidenceScorer(_make_settings(), _mock_judge("COMPLETE"))
        report = scorer.score("q?", "answer", [_make_chunk(0.8)], [_make_verified(True)])
        summary = report.summary()
        assert "Confidence:" in summary
        assert "retrieval=" in summary
