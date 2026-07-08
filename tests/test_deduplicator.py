"""Tests for the near-duplicate detection module."""

from __future__ import annotations

import numpy as np
import pytest

from src.ingestion.deduplicator import Deduplicator, DedupResult


def _make_unit_vector(dim: int = 768, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(dim).astype(np.float32)
    return v / np.linalg.norm(v)


def _make_corpus(n: int, dim: int = 768) -> np.ndarray:
    rng = np.random.default_rng(99)
    vecs = rng.standard_normal((n, dim)).astype(np.float32)
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    return vecs / norms


# ── Basic check ───────────────────────────────────────────────────────────────

class TestDeduplicatorCheck:
    @pytest.fixture
    def dedup(self, mock_settings):
        return Deduplicator(mock_settings)

    def test_empty_corpus_not_duplicate(self, dedup):
        embedding = _make_unit_vector()
        result = dedup.check(embedding, np.empty((0, 768), dtype=np.float32), [])
        assert not result.is_duplicate
        assert result.max_similarity == 0.0

    def test_exact_duplicate_detected(self, dedup):
        """Cosine similarity of a vector with itself = 1.0 → duplicate."""
        vec = _make_unit_vector()
        corpus = np.stack([vec])
        result = dedup.check(vec, corpus, ["id-0"])
        assert result.is_duplicate
        assert pytest.approx(result.max_similarity, abs=1e-5) == 1.0
        assert result.closest_id == "id-0"

    def test_near_duplicate_above_threshold(self, dedup):
        """A slightly perturbed vector should still be flagged as duplicate."""
        vec = _make_unit_vector(seed=1)
        # Add tiny noise and renormalise — similarity will be > 0.95.
        noise = np.random.default_rng(seed=2).standard_normal(768).astype(np.float32) * 0.01
        near_dup = vec + noise
        near_dup /= np.linalg.norm(near_dup)

        corpus = np.stack([vec])
        result = dedup.check(near_dup, corpus, ["id-0"])
        assert result.is_duplicate, f"Expected duplicate but got sim={result.max_similarity:.4f}"

    def test_distinct_chunk_not_duplicate(self, dedup):
        """Two random unit vectors from different seeds should have low similarity."""
        vec_a = _make_unit_vector(seed=1)
        vec_b = _make_unit_vector(seed=100)  # very different seed
        corpus = np.stack([vec_a])
        result = dedup.check(vec_b, corpus, ["id-0"])
        # For 768-dim random unit vectors, similarity is almost always < 0.1.
        assert not result.is_duplicate or result.max_similarity < 0.95

    def test_closest_id_returned(self, dedup):
        """closest_id should match the index of the highest-similarity vector."""
        target = _make_unit_vector(seed=7)
        distractors = _make_corpus(5, 768)
        corpus = np.vstack([target, distractors])
        ids = ["target"] + [f"dist-{i}" for i in range(5)]
        result = dedup.check(target, corpus, ids)
        assert result.closest_id == "target"

    def test_disabled_dedup_never_flags(self, mock_settings):
        mock_settings.__dict__["DEDUP_ENABLED"] = False
        dedup = Deduplicator(mock_settings)
        vec = _make_unit_vector()
        corpus = np.stack([vec])
        result = dedup.check(vec, corpus, ["id-0"])
        assert not result.is_duplicate


# ── Batch filtering ───────────────────────────────────────────────────────────

class TestDeduplicatorFilterBatch:
    @pytest.fixture
    def dedup(self, mock_settings):
        return Deduplicator(mock_settings)

    def test_all_distinct_all_accepted(self, dedup):
        embeddings = _make_corpus(5)
        ids = [f"chunk-{i}" for i in range(5)]
        accepted, results = dedup.filter_batch(
            embeddings, ids,
            np.empty((0, 768), dtype=np.float32), []
        )
        assert len(accepted) == 5
        assert all(not r.is_duplicate for r in results)

    def test_exact_duplicates_within_batch_caught(self, dedup):
        """If a batch contains the same vector twice, second should be rejected."""
        vec = _make_unit_vector(seed=3)
        embeddings = np.stack([vec, vec])  # exact duplicate
        ids = ["chunk-0", "chunk-1"]
        accepted, results = dedup.filter_batch(
            embeddings, ids,
            np.empty((0, 768), dtype=np.float32), []
        )
        assert len(accepted) == 1
        assert accepted[0] == 0  # first one accepted

    def test_existing_duplicates_caught(self, dedup):
        """Vectors already in the corpus should be rejected."""
        existing = _make_corpus(3)
        existing_ids = ["e-0", "e-1", "e-2"]

        # Candidate batch = exact copy of existing[0]
        candidate = existing[0:1]
        candidate_ids = ["new-0"]
        accepted, results = dedup.filter_batch(
            candidate, candidate_ids, existing, existing_ids
        )
        assert len(accepted) == 0
        assert results[0].is_duplicate

    def test_mixed_batch_partial_acceptance(self, dedup):
        """A batch with some duplicates and some new chunks."""
        existing = _make_corpus(2)
        existing_ids = ["e-0", "e-1"]

        new_vec = _make_unit_vector(seed=500)
        dup_vec = existing[0]

        embeddings = np.stack([new_vec, dup_vec])
        ids = ["new", "dup"]
        accepted, results = dedup.filter_batch(
            embeddings, ids, existing, existing_ids
        )
        assert 0 in accepted     # new_vec accepted
        assert 1 not in accepted  # dup_vec rejected


# ── FAISS backend ─────────────────────────────────────────────────────────────

class TestDeduplicatorFAISS:
    def test_faiss_backend_matches_numpy(self, mock_settings):
        """FAISS and NumPy backends should agree on near-duplicate detection."""
        pytest.importorskip("faiss", reason="faiss-cpu not installed")

        mock_settings.__dict__["DEDUP_FAISS_THRESHOLD"] = 0  # force FAISS always
        dedup_faiss = Deduplicator(mock_settings)

        mock_settings_np = mock_settings.__class__(**{
            **mock_settings.model_dump(),
            "DEDUP_FAISS_THRESHOLD": 10_000,  # force NumPy
        })
        dedup_np = Deduplicator(mock_settings_np)

        corpus = _make_corpus(20)
        ids = [f"c-{i}" for i in range(20)]

        # Check a duplicate
        dup = corpus[0]
        r_faiss = dedup_faiss.check(dup, corpus, ids)
        r_np = dedup_np.check(dup, corpus, ids)
        assert r_faiss.is_duplicate == r_np.is_duplicate

        # Check a distinct vector
        distinct = _make_unit_vector(seed=9999)
        r_faiss = dedup_faiss.check(distinct, corpus, ids)
        r_np = dedup_np.check(distinct, corpus, ids)
        assert r_faiss.is_duplicate == r_np.is_duplicate
