"""Unit tests for Reciprocal Rank Fusion."""

from __future__ import annotations

import pytest
from src.retrieval.fusion import FusedResult, reciprocal_rank_fusion


# ── Helpers ───────────────────────────────────────────────────────────────────

def _dense(ids: list[str], scores: list[float] | None = None) -> list[dict]:
    """Build fake dense results (ChromaDB-style dicts)."""
    if scores is None:
        scores = [1.0 - 0.1 * i for i in range(len(ids))]
    return [
        {"id": cid, "text": f"text-{cid}", "metadata": {"source_file": f"/doc/{cid}.md"}, "score": s}
        for cid, s in zip(ids, scores)
    ]


def _sparse(ids: list[str], scores: list[float] | None = None) -> list[dict]:
    """Build fake sparse results (BM25-style dicts with 'chunk_id')."""
    if scores is None:
        scores = [10.0 - i for i in range(len(ids))]
    return [
        {"chunk_id": cid, "text": f"text-{cid}", "metadata": {}, "score": s}
        for cid, s in zip(ids, scores)
    ]


# ── Basic correctness ─────────────────────────────────────────────────────────

class TestRRFBasic:
    def test_returns_fused_results(self):
        dense = _dense(["a", "b", "c"])
        sparse = _sparse(["a", "d", "e"])
        results = reciprocal_rank_fusion(dense, sparse)
        assert isinstance(results, list)
        assert all(isinstance(r, FusedResult) for r in results)

    def test_all_ids_in_output(self):
        """Every unique chunk ID from both lists should appear in the output."""
        dense = _dense(["a", "b", "c"])
        sparse = _sparse(["c", "d"])
        results = reciprocal_rank_fusion(dense, sparse)
        ids = {r.id for r in results}
        assert ids == {"a", "b", "c", "d"}

    def test_sorted_descending(self):
        dense = _dense(["a", "b", "c", "d"])
        sparse = _sparse(["b", "c", "a", "e"])
        results = reciprocal_rank_fusion(dense, sparse)
        scores = [r.rrf_score for r in results]
        assert scores == sorted(scores, reverse=True)

    def test_shared_top_chunk_scores_higher(self):
        """A chunk that appears #1 in BOTH lists should outrank any exclusive chunk."""
        shared = "x"
        dense = _dense([shared, "only_dense"])
        sparse = _sparse([shared, "only_sparse"])
        results = reciprocal_rank_fusion(dense, sparse)
        top = results[0]
        assert top.id == shared

    def test_empty_sparse_still_works(self):
        dense = _dense(["a", "b"])
        results = reciprocal_rank_fusion(dense, [])
        assert len(results) == 2
        assert {r.id for r in results} == {"a", "b"}

    def test_empty_dense_still_works(self):
        sparse = _sparse(["a", "b"])
        results = reciprocal_rank_fusion([], sparse)
        assert len(results) == 2

    def test_both_empty_returns_empty(self):
        assert reciprocal_rank_fusion([], []) == []


# ── Candidate limit ───────────────────────────────────────────────────────────

class TestRRFCandidateLimit:
    def test_candidate_limit_applied(self):
        dense = _dense([f"d{i}" for i in range(15)])
        sparse = _sparse([f"s{i}" for i in range(15)])
        results = reciprocal_rank_fusion(dense, sparse, candidate_limit=5)
        assert len(results) <= 5

    def test_default_candidate_limit_is_20(self):
        dense = _dense([f"d{i}" for i in range(25)])
        sparse = _sparse([f"s{i}" for i in range(25)])
        results = reciprocal_rank_fusion(dense, sparse)
        assert len(results) <= 20


# ── Weighting ─────────────────────────────────────────────────────────────────

class TestRRFWeighting:
    def test_dense_only_weighting(self):
        """With weight_sparse=0, dense-only chunks should score > 0."""
        dense = _dense(["a", "b"])
        sparse = _sparse(["c"])
        results = reciprocal_rank_fusion(dense, sparse, weight_dense=1.0, weight_sparse=0.0)
        sparse_result = next(r for r in results if r.id == "c")
        assert sparse_result.rrf_score == pytest.approx(0.0)

    def test_equal_weighting_symmetric(self):
        """Same chunk at rank-1 in both lists → both contributions are equal."""
        dense = _dense(["a"])
        sparse = _sparse(["a"])
        results_equal = reciprocal_rank_fusion(dense, sparse, weight_dense=0.5, weight_sparse=0.5, k=60)
        results_default = reciprocal_rank_fusion(dense, sparse, weight_dense=0.7, weight_sparse=0.3, k=60)
        # Equal weighting gives larger combined score only when chunk appears in both
        # (both contribute 0.5/(60+1) = 0.0082 each = 0.0164 total)
        # Default: 0.7/(61) + 0.3/(61) = 1.0/61 ≈ 0.0164 — same here!
        # But: for exclusive dense chunk, 0.7/(61) = 0.01148 vs 0.5/(61) = 0.0082
        assert results_equal[0].id == "a"
        assert results_default[0].id == "a"

    def test_higher_dense_weight_boosts_dense_exclusive(self):
        """
        Dense-exclusive chunk should outscore sparse-exclusive chunk when
        weight_dense > weight_sparse.
        """
        dense = _dense(["only_dense"])
        sparse = _sparse(["only_sparse"])
        results = reciprocal_rank_fusion(
            dense, sparse, weight_dense=0.9, weight_sparse=0.1, k=60
        )
        assert results[0].id == "only_dense"
        assert results[1].id == "only_sparse"


# ── Provenance fields ─────────────────────────────────────────────────────────

class TestRRFProvenance:
    def test_dense_rank_set(self):
        dense = _dense(["a", "b", "c"])
        results = reciprocal_rank_fusion(dense, [])
        ranked = {r.id: r for r in results}
        assert ranked["a"].dense_rank == 1
        assert ranked["b"].dense_rank == 2
        assert ranked["c"].dense_rank == 3

    def test_sparse_rank_set(self):
        sparse = _sparse(["x", "y"])
        results = reciprocal_rank_fusion([], sparse)
        ranked = {r.id: r for r in results}
        assert ranked["x"].sparse_rank == 1
        assert ranked["y"].sparse_rank == 2

    def test_exclusive_chunk_has_none_rank_in_other_list(self):
        dense = _dense(["a"])
        sparse = _sparse(["b"])
        results = reciprocal_rank_fusion(dense, sparse)
        ranked = {r.id: r for r in results}
        assert ranked["a"].sparse_rank is None
        assert ranked["b"].dense_rank is None

    def test_dense_score_preserved(self):
        dense = _dense(["a"], scores=[0.95])
        results = reciprocal_rank_fusion(dense, [])
        assert results[0].dense_score == pytest.approx(0.95)

    def test_to_dict_contains_all_fields(self):
        dense = _dense(["a"])
        result = reciprocal_rank_fusion(dense, [])[0]
        d = result.to_dict()
        for key in ("id", "text", "metadata", "rrf_score", "dense_score",
                    "sparse_score", "dense_rank", "sparse_rank", "rerank_score"):
            assert key in d, f"Missing key: {key}"


# ── ScoredChunk namedtuple support ────────────────────────────────────────────

class TestRRFScoredChunkCompat:
    def test_accepts_scored_chunk_namedtuples(self):
        """fusion.py should accept BM25IndexStore.ScoredChunk namedtuples."""
        from src.indexing.bm25_store import ScoredChunk

        named = ScoredChunk(chunk_id="nc1", text="hello world", score=5.0, metadata={})
        results = reciprocal_rank_fusion([], [named])
        assert len(results) == 1
        assert results[0].id == "nc1"
        assert results[0].sparse_score == pytest.approx(5.0)
