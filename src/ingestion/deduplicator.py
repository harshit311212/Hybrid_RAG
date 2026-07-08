"""
Near-duplicate detection.

Before a new chunk is inserted into ChromaDB, its embedding is compared
against all existing embeddings in the collection.  If the maximum cosine
similarity exceeds ``DEDUP_THRESHOLD`` (default 0.95), the chunk is
considered a near-duplicate and skipped.

Implementation
--------------
- **Small collections** (< ``DEDUP_FAISS_THRESHOLD``): vectorised NumPy dot
  product over normalised embeddings.  O(N·D) per chunk — fast up to tens
  of thousands of vectors.

- **Large collections** (≥ ``DEDUP_FAISS_THRESHOLD``): FAISS ``IndexFlatIP``
  on normalised embeddings.  FAISS inner product on unit vectors equals
  cosine similarity.  Building the index takes O(N·D); each query is O(N·D)
  with FAISS's BLAS acceleration — substantially faster than pure NumPy for
  large N.

The existing embeddings are loaded once per ingestion run and cached by the
caller (``IngestionPipeline``) to avoid redundant ChromaDB round-trips.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from loguru import logger

from config.settings import Settings


@dataclass
class DedupResult:
    """Result of a single deduplication check."""

    is_duplicate: bool
    max_similarity: float
    closest_id: Optional[str] = None


class Deduplicator:
    """Near-duplicate detection using cosine similarity."""

    def __init__(self, settings: Settings) -> None:
        self._threshold = settings.DEDUP_THRESHOLD
        self._faiss_threshold = settings.DEDUP_FAISS_THRESHOLD
        self._enabled = settings.DEDUP_ENABLED

    # ── Public API ────────────────────────────────────────────────────────────

    def check(
        self,
        embedding: np.ndarray,
        existing_embeddings: np.ndarray,
        existing_ids: list[str],
    ) -> DedupResult:
        """
        Check whether ``embedding`` is a near-duplicate of any existing vector.

        Parameters
        ----------
        embedding:
            1-D float32 array for the candidate chunk.
        existing_embeddings:
            (N, D) float32 array of already-indexed embeddings.
        existing_ids:
            Matching list of chunk IDs (same row order as ``existing_embeddings``).

        Returns
        -------
        ``DedupResult`` with ``is_duplicate=True`` if max cosine similarity
        exceeds ``DEDUP_THRESHOLD``.
        """
        if not self._enabled:
            return DedupResult(is_duplicate=False, max_similarity=0.0)

        n = existing_embeddings.shape[0] if existing_embeddings.ndim == 2 else 0
        if n == 0:
            return DedupResult(is_duplicate=False, max_similarity=0.0)

        if n >= self._faiss_threshold:
            return self._check_faiss(embedding, existing_embeddings, existing_ids)
        else:
            return self._check_numpy(embedding, existing_embeddings, existing_ids)

    def filter_batch(
        self,
        embeddings: np.ndarray,
        chunk_ids: list[str],
        existing_embeddings: np.ndarray,
        existing_ids: list[str],
    ) -> tuple[list[int], list[DedupResult]]:
        """
        Filter a batch of embeddings, returning indices of non-duplicates.

        This method grows ``existing_embeddings`` as accepted embeddings are
        processed, so duplicates *within the same batch* are also caught.

        Returns
        -------
        accepted_indices:
            Indices into ``embeddings`` that are NOT near-duplicates.
        results:
            ``DedupResult`` for every embedding (same order as input).
        """
        # Work with a dynamic pool: existing store + accepted from this batch.
        pool_embeddings = (
            existing_embeddings
            if existing_embeddings.shape[0] > 0
            else np.empty((0, embeddings.shape[1]), dtype=np.float32)
        )
        pool_ids = list(existing_ids)

        accepted_indices: list[int] = []
        results: list[DedupResult] = []

        for i, (emb, cid) in enumerate(zip(embeddings, chunk_ids)):
            result = self.check(emb, pool_embeddings, pool_ids)
            results.append(result)

            if not result.is_duplicate:
                accepted_indices.append(i)
                # Add to pool so intra-batch duplicates are caught.
                pool_embeddings = np.vstack([pool_embeddings, emb[np.newaxis, :]])
                pool_ids.append(cid)

        return accepted_indices, results

    # ── Backends ──────────────────────────────────────────────────────────────

    def _check_numpy(
        self,
        embedding: np.ndarray,
        existing: np.ndarray,
        ids: list[str],
    ) -> DedupResult:
        """Vectorised cosine similarity scan via NumPy."""
        q = self._normalize(embedding)
        corpus_norms = np.linalg.norm(existing, axis=1, keepdims=True) + 1e-10
        corpus_normed = existing / corpus_norms
        similarities = corpus_normed @ q

        max_idx = int(np.argmax(similarities))
        max_sim = float(similarities[max_idx])

        if max_sim >= self._threshold:
            closest = ids[max_idx] if ids else None
            logger.info(
                f"Dedup: near-duplicate detected "
                f"(sim={max_sim:.4f}, closest={closest})"
            )
            return DedupResult(is_duplicate=True, max_similarity=max_sim, closest_id=closest)

        return DedupResult(is_duplicate=False, max_similarity=max_sim)

    def _check_faiss(
        self,
        embedding: np.ndarray,
        existing: np.ndarray,
        ids: list[str],
    ) -> DedupResult:
        """FAISS ANN scan for large collections (unit-vector inner product = cosine)."""
        try:
            import faiss  # type: ignore[import]

            d = existing.shape[1]
            index = faiss.IndexFlatIP(d)

            corpus_norms = np.linalg.norm(existing, axis=1, keepdims=True) + 1e-10
            corpus_normed = (existing / corpus_norms).astype(np.float32)
            index.add(corpus_normed)

            q = self._normalize(embedding).astype(np.float32).reshape(1, -1)
            distances, indices = index.search(q, 1)

            max_sim = float(distances[0][0])
            max_idx = int(indices[0][0])

            if max_sim >= self._threshold:
                closest = ids[max_idx] if max_idx < len(ids) else None
                logger.info(
                    f"Dedup (FAISS): near-duplicate detected "
                    f"(sim={max_sim:.4f}, closest={closest})"
                )
                return DedupResult(is_duplicate=True, max_similarity=max_sim, closest_id=closest)

            return DedupResult(is_duplicate=False, max_similarity=max_sim)

        except ImportError:
            logger.warning(
                "FAISS not available; falling back to NumPy for large-collection dedup. "
                "Install faiss-cpu for better performance."
            )
            return self._check_numpy(embedding, existing, ids)

    @staticmethod
    def _normalize(v: np.ndarray) -> np.ndarray:
        norm = np.linalg.norm(v)
        return v / (norm + 1e-10)
