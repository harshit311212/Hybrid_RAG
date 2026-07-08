"""
Integration tests for HybridRetriever.

All tests use:
- Mock embedder (deterministic random vectors, no model loading).
- Ephemeral in-process ChromaDB (no Docker).
- Real BM25IndexStore built from fixture text.
- Mock CrossEncoderReranker (no model loading).

These tests verify the full retrieve() flow: embed → dense → sparse → fuse → rerank.
"""

from __future__ import annotations

import numpy as np
import pytest
from unittest.mock import MagicMock

from src.retrieval.fusion import FusedResult
from src.retrieval.retriever import HybridRetriever, RetrievalResult


# ── Fixture helpers ───────────────────────────────────────────────────────────

SAMPLE_CHUNKS = [
    {
        "id": f"chunk-{i}",
        "text": text,
        "metadata": {"source_file": "/docs/test.md", "chunk_strategy": "recursive"},
    }
    for i, text in enumerate([
        "Docker is a containerisation platform used to package applications.",
        "PostgreSQL is a relational database management system.",
        "Redis is an in-memory data store used for caching.",
        "The deployment pipeline requires all tests to pass before merging.",
        "Environment variables must be configured before running services.",
        "Authentication uses Bearer tokens passed in the Authorization header.",
        "The BM25 algorithm ranks documents by term frequency and inverse document frequency.",
        "Reciprocal Rank Fusion combines multiple ranked lists into a single list.",
        "Cross-encoder models score query-document pairs jointly for higher accuracy.",
        "Vector stores enable semantic similarity search over dense embeddings.",
    ])
]


def _build_retriever(mock_settings, mock_embedder, ephemeral_chroma):
    """
    Build a HybridRetriever wired with mock components.

    - Inserts SAMPLE_CHUNKS into ephemeral ChromaDB.
    - Builds a real BM25 index over the same chunks.
    - Injects a mock reranker that scores in reverse input order.
    """
    # Insert sample chunks into ChromaDB with deterministic embeddings.
    rng = np.random.default_rng(seed=42)
    embeddings = rng.standard_normal((len(SAMPLE_CHUNKS), 768)).astype(np.float32)
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    embeddings /= norms

    from src.ingestion.chunkers.base import Chunk, ChunkMetadata
    from src.indexing.chroma_store import ChromaIndexStore

    chunks = []
    for i, rec in enumerate(SAMPLE_CHUNKS):
        meta = ChunkMetadata(
            source_file=rec["metadata"]["source_file"],
            file_type="markdown",
            section_heading=rec["metadata"].get("section_heading"),
            page_number=None,
            ingested_at="2025-01-01T00:00:00",
            loader_version="1.0",
            chunk_index=i,
            chunk_strategy="recursive",
            char_count=len(rec["text"]),
            token_count=len(rec["text"].split()),
        )
        c = Chunk(text=rec["text"], metadata=meta)
        chunks.append(c)

    ephemeral_chroma.upsert(chunks, embeddings)

    # Build a real BM25 index.
    from src.indexing.bm25_store import BM25IndexStore
    bm25 = BM25IndexStore(mock_settings.BM25_INDEX_PATH)
    bm25.build(SAMPLE_CHUNKS)

    # Mock reranker: gives BM25 chunk high score, others low score
    mock_reranker = MagicMock()
    def _rerank(query, candidates, top_k=5):
        for c in candidates:
            if "bm25" in c.text.lower():
                c.rerank_score = 1.0
            else:
                c.rerank_score = 0.0
        return sorted(candidates, key=lambda x: x.rerank_score, reverse=True)[:top_k]
    mock_reranker.rerank.side_effect = _rerank

    retriever = HybridRetriever(
        embedder=mock_embedder,
        chroma=ephemeral_chroma,
        bm25=bm25,
        settings=mock_settings,
        reranker=mock_reranker,
    )
    return retriever, mock_reranker


# ── Basic retrieval ───────────────────────────────────────────────────────────

class TestHybridRetrieverBasic:
    def test_returns_retrieval_result(self, mock_settings, mock_embedder, ephemeral_chroma):
        retriever, _ = _build_retriever(mock_settings, mock_embedder, ephemeral_chroma)
        result = retriever.retrieve("What is Docker?")
        assert isinstance(result, RetrievalResult)

    def test_result_has_query(self, mock_settings, mock_embedder, ephemeral_chroma):
        retriever, _ = _build_retriever(mock_settings, mock_embedder, ephemeral_chroma)
        query = "What is Docker?"
        result = retriever.retrieve(query)
        assert result.query == query

    def test_result_count_within_top_k(self, mock_settings, mock_embedder, ephemeral_chroma):
        retriever, _ = _build_retriever(mock_settings, mock_embedder, ephemeral_chroma)
        result = retriever.retrieve("deployment pipeline")
        assert len(result.results) <= mock_settings.RERANKER_TOP_K_FINAL

    def test_results_are_fused_results(self, mock_settings, mock_embedder, ephemeral_chroma):
        retriever, _ = _build_retriever(mock_settings, mock_embedder, ephemeral_chroma)
        result = retriever.retrieve("PostgreSQL database")
        for r in result.results:
            assert isinstance(r, FusedResult)

    def test_all_results_have_text(self, mock_settings, mock_embedder, ephemeral_chroma):
        retriever, _ = _build_retriever(mock_settings, mock_embedder, ephemeral_chroma)
        result = retriever.retrieve("authentication")
        for r in result.results:
            assert r.text.strip()

    def test_elapsed_ms_positive(self, mock_settings, mock_embedder, ephemeral_chroma):
        retriever, _ = _build_retriever(mock_settings, mock_embedder, ephemeral_chroma)
        result = retriever.retrieve("Redis caching")
        assert result.elapsed_ms > 0


# ── Retrieval metrics ─────────────────────────────────────────────────────────

class TestRetrieverMetrics:
    def test_dense_candidate_count(self, mock_settings, mock_embedder, ephemeral_chroma):
        retriever, _ = _build_retriever(mock_settings, mock_embedder, ephemeral_chroma)
        result = retriever.retrieve("vector search")
        assert result.total_dense_candidates <= mock_settings.RETRIEVAL_TOP_K_DENSE

    def test_fused_candidate_count_at_most_dense_plus_sparse(
        self, mock_settings, mock_embedder, ephemeral_chroma
    ):
        retriever, _ = _build_retriever(mock_settings, mock_embedder, ephemeral_chroma)
        result = retriever.retrieve("BM25 ranking")
        assert result.total_fused_candidates <= (
            mock_settings.RETRIEVAL_TOP_K_DENSE + mock_settings.RETRIEVAL_TOP_K_SPARSE
        )

    def test_reranker_applied_flag(self, mock_settings, mock_embedder, ephemeral_chroma):
        retriever, _ = _build_retriever(mock_settings, mock_embedder, ephemeral_chroma)
        result = retriever.retrieve("cross-encoder reranking")
        assert result.reranker_applied is True


# ── Reranker interaction ──────────────────────────────────────────────────────

class TestRetrieverRerankerIntegration:
    def test_reranker_called_once(self, mock_settings, mock_embedder, ephemeral_chroma):
        retriever, mock_reranker = _build_retriever(mock_settings, mock_embedder, ephemeral_chroma)
        retriever.retrieve("authentication")
        mock_reranker.rerank.assert_called_once()

    def test_rerank_score_populated(self, mock_settings, mock_embedder, ephemeral_chroma):
        retriever, _ = _build_retriever(mock_settings, mock_embedder, ephemeral_chroma)
        result = retriever.retrieve("environment variables")
        for r in result.results:
            assert r.rerank_score is not None

    def test_no_reranker_falls_back_to_fusion_order(
        self, mock_settings, mock_embedder, ephemeral_chroma
    ):
        """With reranker=None and RERANKER_ENABLED=False, fusion output is used directly."""
        mock_settings.__dict__["RERANKER_ENABLED"] = False
        from src.indexing.bm25_store import BM25IndexStore
        bm25 = BM25IndexStore(mock_settings.BM25_INDEX_PATH)
        bm25.build(SAMPLE_CHUNKS)

        retriever = HybridRetriever(
            embedder=mock_embedder,
            chroma=ephemeral_chroma,
            bm25=bm25,
            settings=mock_settings,
            reranker=None,
        )
        result = retriever.retrieve("Docker deployment")
        assert result.reranker_applied is False
        assert len(result.results) <= mock_settings.RERANKER_TOP_K_FINAL


# ── Sparse keyword boost ──────────────────────────────────────────────────────

class TestSparseBoost:
    def test_exact_keyword_appears_in_results(
        self, mock_settings, mock_embedder, ephemeral_chroma
    ):
        """
        'bm25' is a very specific token present only in chunk-6.
        BM25 should surface it even if the random embedding doesn't.
        """
        retriever, _ = _build_retriever(mock_settings, mock_embedder, ephemeral_chroma)
        result = retriever.retrieve("bm25 algorithm")
        ids = {r.id for r in result.results}
        # chunk-6 contains "BM25 algorithm" — it should appear in sparse results
        # and thus in fused results (even if dense doesn't rank it highly).
        assert any("bm25" in r.text.lower() for r in result.results), (
            f"Expected the BM25 chunk in results"
        )


# ── Output format ─────────────────────────────────────────────────────────────

class TestRetrievalResultOutput:
    def test_pretty_print_returns_string(self, mock_settings, mock_embedder, ephemeral_chroma):
        retriever, _ = _build_retriever(mock_settings, mock_embedder, ephemeral_chroma)
        result = retriever.retrieve("Redis")
        output = result.pretty_print()
        assert isinstance(output, str)
        assert "QUERY" in output

    def test_pretty_print_contains_query(self, mock_settings, mock_embedder, ephemeral_chroma):
        retriever, _ = _build_retriever(mock_settings, mock_embedder, ephemeral_chroma)
        query = "vector stores and embeddings"
        result = retriever.retrieve(query)
        assert query in result.pretty_print()
