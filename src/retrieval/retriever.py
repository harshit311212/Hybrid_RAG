"""
HybridRetriever — the top-level query orchestrator for Phase 2.

Full retrieval pipeline per query
----------------------------------
1. Embed the user query with ``BGEEmbedder`` (dense, 1024-dim).
2. Dense search  : top-k via ``ChromaIndexStore.search()``.
3. Sparse search : top-k via ``BM25IndexStore.search()``.
4. Fusion        : Weighted RRF merges both lists into ≤ 20 candidates.
5. Rerank        : ``CrossEncoderReranker`` scores each (query, chunk) pair
                   and keeps the best ``RERANKER_TOP_K_FINAL`` results.

All parameters are configurable through ``Settings``.

Design decisions
----------------
- The embedder, stores, and reranker are injected rather than created
  internally, so they can be shared across pipeline components and easily
  mocked in tests.
- The reranker is optional (``RERANKER_ENABLED=false``); if disabled the
  fusion output is returned directly (capped at ``RERANKER_TOP_K_FINAL``).
- Result provenance (original dense/sparse ranks and scores) is preserved
  in each ``FusedResult`` object for observability and debugging.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional

from loguru import logger

from config.settings import Settings
from src.indexing.bm25_store import BM25IndexStore
from src.indexing.chroma_store import ChromaIndexStore
from src.indexing.embedder import BaseEmbedder, get_embedder
from src.retrieval.fusion import FusedResult, reciprocal_rank_fusion
from src.retrieval.reranker import BaseReranker, get_reranker


@dataclass
class RetrievalResult:
    """
    Complete result returned to the caller.

    Wraps the ranked list with timing and diagnostic counters so the
    application layer can log / display relevant metrics.
    """

    query: str
    results: list[FusedResult]
    total_dense_candidates: int
    total_sparse_candidates: int
    total_fused_candidates: int
    reranker_applied: bool
    elapsed_ms: float

    def pretty_print(self, max_text_chars: int = 300) -> str:
        lines = [
            "─" * 70,
            f"  QUERY : {self.query}",
            f"  Dense : {self.total_dense_candidates} | "
            f"Sparse: {self.total_sparse_candidates} | "
            f"Fused: {self.total_fused_candidates} | "
            f"Reranked: {'yes' if self.reranker_applied else 'no'} | "
            f"Elapsed: {self.elapsed_ms:.0f}ms",
            "─" * 70,
        ]
        for i, r in enumerate(self.results, start=1):
            snippet = r.text[:max_text_chars].replace("\n", " ")
            if len(r.text) > max_text_chars:
                snippet += "…"

            score_parts = [f"RRF={r.rrf_score:.4f}"]
            if r.dense_rank is not None:
                score_parts.append(f"dense_rank={r.dense_rank}(sim={r.dense_score:.3f})")
            if r.sparse_rank is not None:
                score_parts.append(f"sparse_rank={r.sparse_rank}(bm25={r.sparse_score:.3f})")
            if r.rerank_score is not None:
                score_parts.append(f"rerank={r.rerank_score:.4f}")

            src = r.metadata.get("source_file", "unknown")
            heading = r.metadata.get("section_heading", "")
            provenance = f"{src}"
            if heading:
                provenance += f" § {heading}"

            lines.append(f"\n  [{i}] {provenance}")
            lines.append(f"       Scores: {' | '.join(score_parts)}")
            lines.append(f"       {snippet}")

        lines.append("─" * 70)
        return "\n".join(lines)


class HybridRetriever:
    """
    Orchestrates dense search, sparse search, fusion, and reranking.

    Parameters
    ----------
    embedder:
        ``BGEEmbedder`` instance for query embedding.
    chroma:
        Connected ``ChromaIndexStore`` instance.
    bm25:
        Loaded ``BM25IndexStore`` instance.
    reranker:
        ``CrossEncoderReranker`` instance (or ``None`` to disable reranking).
    settings:
        Pipeline settings; controls top_k values, RRF weights, etc.
    """

    def __init__(
        self,
        embedder: BaseEmbedder,
        chroma: ChromaIndexStore,
        bm25: BM25IndexStore,
        settings: Settings,
        reranker: Optional[BaseReranker] = None,
    ) -> None:
        self._embedder = embedder
        self._chroma = chroma
        self._bm25 = bm25
        self._reranker = reranker
        self._settings = settings

    # ── Public API ────────────────────────────────────────────────────────────

    def retrieve(self, query: str, dense_only: bool = False) -> RetrievalResult:
        """
        Run the full hybrid retrieval pipeline for ``query``.

        Parameters
        ----------
        query:
            The user's natural-language question.
        dense_only:
            If true, skips sparse (BM25) search and relies entirely on dense search.

        Returns
        -------
        ``RetrievalResult`` with the ranked chunks.
        """
        t0 = time.perf_counter()
        cfg = self._settings

        # ── Step 1: Embed query ────────────────────────────────────────────────
        logger.debug(f"HybridRetriever: embedding query ({len(query)} chars)…")
        query_embedding = self._embedder.embed_query(query)

        # ── Step 2: Dense retrieval ────────────────────────────────────────────
        dense_results = self._chroma.search(
            query_embedding,
            top_k=cfg.RETRIEVAL_TOP_K_DENSE,
        )
        logger.debug(f"Dense: {len(dense_results)} results")

        # ── Step 3: Sparse retrieval ───────────────────────────────────────────
        if dense_only:
            sparse_results = []
            logger.debug("Sparse: skipped (dense_only mode)")
        else:
            sparse_results = self._bm25.search(
                query,
                top_k=cfg.RETRIEVAL_TOP_K_SPARSE,
            )
            logger.debug(f"Sparse: {len(sparse_results)} results")

        # ── Step 4: RRF fusion / Passthrough ──────────────────────────────────
        if dense_only:
            # When dense only, we can just convert the dense dicts to FusedResults directly
            fused = []
            for i, d in enumerate(dense_results):
                fused.append(
                    FusedResult(
                        id=d["id"],
                        text=d["text"],
                        metadata=d["metadata"],
                        dense_rank=i + 1,
                        dense_score=d["score"],
                        sparse_rank=None,
                        sparse_score=None,
                        rrf_score=d["score"],  # Use cosine similarity directly
                    )
                )
            logger.debug(f"Fusion: {len(fused)} candidates passed through (dense only)")
        else:
            fused = reciprocal_rank_fusion(
                dense_results=dense_results,
                sparse_results=sparse_results,
                k=cfg.RRF_K_CONSTANT,
                weight_dense=cfg.FUSION_WEIGHT_DENSE,
                weight_sparse=cfg.FUSION_WEIGHT_SPARSE,
                candidate_limit=cfg.RRF_CANDIDATE_LIMIT,
            )
            logger.debug(f"Fusion: {len(fused)} candidates after RRF")

        # ── Step 5: Reranking ─────────────────────────────────────────────────
        reranker_applied = False
        if cfg.RERANKER_ENABLED and self._reranker is not None and fused:
            final_results = self._reranker.rerank(
                query=query,
                candidates=fused,
                top_k=cfg.RERANKER_TOP_K_FINAL,
            )
            reranker_applied = True
        else:
            final_results = fused[: cfg.RERANKER_TOP_K_FINAL]
            if not cfg.RERANKER_ENABLED:
                logger.debug("Reranker disabled — returning fusion top-k directly.")

        elapsed_ms = (time.perf_counter() - t0) * 1000
        logger.info(
            f"Retrieved {len(final_results)} chunk(s) "
            f"for query '{query[:60]}…' in {elapsed_ms:.0f}ms"
        )

        return RetrievalResult(
            query=query,
            results=final_results,
            total_dense_candidates=len(dense_results),
            total_sparse_candidates=len(sparse_results),
            total_fused_candidates=len(fused),
            reranker_applied=reranker_applied,
            elapsed_ms=elapsed_ms,
        )

    # ── Factory classmethod ───────────────────────────────────────────────────

    @classmethod
    def from_settings(cls, settings: Settings) -> "HybridRetriever":
        """
        Convenience constructor: build a fully wired ``HybridRetriever``
        from a ``Settings`` object, loading all models and indexes.

        Use this in the CLI and application code.  In tests, inject mocks
        directly via the normal constructor.
        """
        embedder = get_embedder(settings)

        chroma = ChromaIndexStore(settings)
        chroma.connect()

        bm25 = BM25IndexStore(settings.BM25_INDEX_PATH)
        if not bm25.load():
            logger.warning(
                "BM25 index not found or stale. "
                "Run `python -m src.main rebuild-bm25` or ingest documents first."
            )

        reranker = get_reranker(settings)

        return cls(
            embedder=embedder,
            chroma=chroma,
            bm25=bm25,
            settings=settings,
            reranker=reranker,
        )
