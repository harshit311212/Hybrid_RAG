"""Unit tests for CrossEncoderReranker."""

from __future__ import annotations

import pytest
from unittest.mock import MagicMock, patch

from src.retrieval.fusion import FusedResult


# ── Helpers ───────────────────────────────────────────────────────────────────

def _make_candidates(n: int, rrf_base: float = 0.05) -> list[FusedResult]:
    return [
        FusedResult(
            id=f"chunk-{i}",
            text=f"This is the text of chunk {i}. It contains some relevant information.",
            metadata={"source_file": f"/doc/{i}.md"},
            rrf_score=rrf_base - 0.001 * i,
        )
        for i in range(n)
    ]


# ── Construction ──────────────────────────────────────────────────────────────

class TestRerankerConstruction:
    def test_model_not_loaded_at_init(self):
        from src.retrieval.reranker import CrossEncoderReranker
        reranker = CrossEncoderReranker("BAAI/bge-reranker-v2-m3")
        assert reranker._model is None  # lazy loading

    def test_raises_on_missing_flag_embedding(self):
        """When FlagEmbedding is not installed, a clear RuntimeError is raised."""
        from src.retrieval.reranker import CrossEncoderReranker
        reranker = CrossEncoderReranker("fake-model")
        with patch.dict("sys.modules", {"FlagEmbedding": None}):
            with pytest.raises(RuntimeError, match="FlagEmbedding"):
                reranker._get_model()


# ── Reranking logic ───────────────────────────────────────────────────────────

class TestRerankerLogic:
    @pytest.fixture
    def mock_reranker(self):
        """A CrossEncoderReranker with the FlagReranker model replaced by a mock."""
        from src.retrieval.reranker import CrossEncoderReranker

        reranker = CrossEncoderReranker.__new__(CrossEncoderReranker)
        reranker._model_name = "BAAI/bge-reranker-v2-m3"
        reranker._use_fp16 = False

        # Inject mock model: scores in REVERSE order of input so we can detect resorting.
        mock_model = MagicMock()
        def _fake_score(pairs, normalize=True):
            # Score highest for the LAST candidate to ensure resorting is verified.
            return [float(i) / len(pairs) for i in range(len(pairs))]
        mock_model.compute_score.side_effect = _fake_score
        reranker._model = mock_model

        return reranker

    def test_returns_top_k(self, mock_reranker):
        candidates = _make_candidates(10)
        results = mock_reranker.rerank("what is docker?", candidates, top_k=3)
        assert len(results) == 3

    def test_sets_rerank_score(self, mock_reranker):
        candidates = _make_candidates(5)
        results = mock_reranker.rerank("test query", candidates, top_k=5)
        for r in results:
            assert r.rerank_score is not None
            assert isinstance(r.rerank_score, float)

    def test_sorted_by_rerank_score_descending(self, mock_reranker):
        candidates = _make_candidates(8)
        results = mock_reranker.rerank("test query", candidates, top_k=8)
        scores = [r.rerank_score for r in results]
        assert scores == sorted(scores, reverse=True)

    def test_resorting_differs_from_input_order(self, mock_reranker):
        """Mock scores in reverse order → first output chunk should be the last input."""
        candidates = _make_candidates(5)
        results = mock_reranker.rerank("test query", candidates, top_k=5)
        # Mock assigns highest score to last candidate (index 4).
        assert results[0].id == "chunk-4"

    def test_empty_candidates_returns_empty(self, mock_reranker):
        results = mock_reranker.rerank("test query", [], top_k=5)
        assert results == []

    def test_top_k_larger_than_candidates(self, mock_reranker):
        candidates = _make_candidates(3)
        results = mock_reranker.rerank("test query", candidates, top_k=10)
        assert len(results) == 3  # can't return more than we have

    def test_compute_score_called_once(self, mock_reranker):
        candidates = _make_candidates(4)
        mock_reranker.rerank("query", candidates, top_k=4)
        mock_reranker._model.compute_score.assert_called_once()

    def test_query_passed_to_all_pairs(self, mock_reranker):
        query = "very specific unique query"
        candidates = _make_candidates(3)
        mock_reranker.rerank(query, candidates, top_k=3)

        call_args = mock_reranker._model.compute_score.call_args
        pairs = call_args[0][0]
        assert len(pairs) == 3
        for pair in pairs:
            assert pair[0] == query

    def test_graceful_degradation_on_score_error(self):
        """If compute_score raises, the reranker falls back to RRF order."""
        from src.retrieval.reranker import CrossEncoderReranker

        reranker = CrossEncoderReranker.__new__(CrossEncoderReranker)
        reranker._model_name = "test"
        reranker._use_fp16 = False

        bad_model = MagicMock()
        bad_model.compute_score.side_effect = RuntimeError("GPU OOM")
        reranker._model = bad_model

        candidates = _make_candidates(5)
        results = reranker.rerank("query", candidates, top_k=3)
        # Should return first 3 in original order, not crash.
        assert len(results) == 3
        assert results[0].id == "chunk-0"
