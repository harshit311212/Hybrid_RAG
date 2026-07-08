"""Unit tests for the evaluation framework."""

from __future__ import annotations

import pytest
from unittest.mock import MagicMock

from src.evaluation.dataset import EvalTestCase
from src.evaluation.metrics import Evaluator, MetricScores
from src.generation.pipeline import GenerationResult
from src.generation.confidence_scorer import ConfidenceReport
from src.retrieval.fusion import FusedResult
from src.generation.citation_parser import VerifiedCitation


# ── Helpers ───────────────────────────────────────────────────────────────────

def _make_test_case(qtype="straightforward") -> EvalTestCase:
    return EvalTestCase(
        id="q1",
        query="What is Docker?",
        golden_answer="Docker is a containerisation platform.",
        question_type=qtype,
        source_files=["docker.md"]
    )

def _make_gen_result(answer="Docker uses containers.", is_idk=False, chunks=None, citations=None) -> GenerationResult:
    if chunks is None:
        chunks = [
            FusedResult(id="c1", text="Docker is a container platform.", rrf_score=0.1, rerank_score=0.9, metadata={})
        ]
    if citations is None:
        citations = []
        
    return GenerationResult(
        query="What is Docker?",
        answer=answer,
        chunks_used=chunks,
        parsed_citations=[],
        verified_citations=citations,
        confidence=ConfidenceReport(0.9, 1.0, 1.0, 0.95, {}),
        is_idk=is_idk,
        elapsed_ms=100.0
    )

def _mock_judge(score: int) -> MagicMock:
    judge = MagicMock()
    judge.complete.return_value = f"SCORE: {score}\nREASON: Test reason."
    return judge


# ── Evaluator tests ───────────────────────────────────────────────────────────

class TestEvaluator:
    def test_correctness_happy_path(self):
        evaluator = Evaluator(_mock_judge(5))
        scores = evaluator.evaluate(_make_test_case(), _make_gen_result())
        assert scores.correctness_score == 5

    def test_correctness_unanswerable_correctly_identified(self):
        evaluator = Evaluator(_mock_judge(1))
        case = _make_test_case(qtype="unanswerable")
        res = _make_gen_result(is_idk=True)
        scores = evaluator.evaluate(case, res)
        assert scores.correctness_score == 5

    def test_correctness_unanswerable_hallucinated(self):
        evaluator = Evaluator(_mock_judge(5))
        case = _make_test_case(qtype="unanswerable")
        res = _make_gen_result(is_idk=False, answer="I made this up.")
        scores = evaluator.evaluate(case, res)
        assert scores.correctness_score == 1

    def test_faithfulness_score(self):
        evaluator = Evaluator(_mock_judge(1))
        scores = evaluator.evaluate(_make_test_case(), _make_gen_result())
        assert scores.faithfulness_score == 1.0
        
    def test_retrieval_relevance(self):
        evaluator = Evaluator(_mock_judge(1))
        scores = evaluator.evaluate(_make_test_case(), _make_gen_result())
        assert scores.retrieval_relevance == 1

    def test_retrieval_relevance_unanswerable(self):
        evaluator = Evaluator(_mock_judge(1))
        case = _make_test_case(qtype="unanswerable")
        res = _make_gen_result(chunks=[])
        scores = evaluator.evaluate(case, res)
        # Should be 1 because it's unanswerable and chunks are empty
        assert scores.retrieval_relevance == 1

    def test_citation_accuracy_no_citations(self):
        evaluator = Evaluator(_mock_judge(5))
        res = _make_gen_result(citations=[])
        scores = evaluator.evaluate(_make_test_case(), res)
        assert scores.citation_accuracy == 1.0

    def test_citation_accuracy_with_citations(self):
        evaluator = Evaluator(_mock_judge(5))
        citations = [
            VerifiedCitation(1, "claim", "text", "source", True, "reason", "[1]"),
            VerifiedCitation(2, "claim2", "text2", "source2", False, "reason2", "[2]")
        ]
        res = _make_gen_result(citations=citations)
        scores = evaluator.evaluate(_make_test_case(), res)
        assert scores.citation_accuracy == 0.5
