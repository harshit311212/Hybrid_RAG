"""
Reciprocal Rank Fusion (RRF) for hybrid retrieval.

Theory
------
Standard RRF (Cormack et al., 2009) assigns a score to each candidate by
summing ``1 / (k + rank)`` across all ranked lists, where ``k`` is a
damping constant (typically 60) that prevents the very top rank from
dominating.

Weighted RRF extends this to weight each list separately:

    rrf_score(d, list_i) = weight_i * (1 / (k + rank(d, list_i)))

This lets the caller tune how much to trust the dense (vector) vs. the
sparse (BM25) rankings.  The pipeline default is 70 % dense / 30 % sparse,
tunable via ``Settings.FUSION_WEIGHT_DENSE`` and ``FUSION_WEIGHT_SPARSE``.

Output format
-------------
Each result in the fused list is a dict with at minimum:
    - ``id``         : chunk ID
    - ``text``       : chunk text
    - ``metadata``   : flat metadata dict
    - ``rrf_score``  : fused score (higher → more relevant)
    - ``dense_score``: original cosine similarity (None if not in dense list)
    - ``sparse_score``: original BM25 score (None if not in sparse list)
    - ``dense_rank`` : 1-based rank in the dense list (None if absent)
    - ``sparse_rank``: 1-based rank in the sparse list (None if absent)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class FusedResult:
    """A single candidate after RRF fusion."""

    id: str
    text: str
    metadata: dict = field(default_factory=dict)
    rrf_score: float = 0.0
    dense_score: Optional[float] = None
    sparse_score: Optional[float] = None
    dense_rank: Optional[int] = None
    sparse_rank: Optional[int] = None
    rerank_score: Optional[float] = None  # filled in by the reranker

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "text": self.text,
            "metadata": self.metadata,
            "rrf_score": self.rrf_score,
            "dense_score": self.dense_score,
            "sparse_score": self.sparse_score,
            "dense_rank": self.dense_rank,
            "sparse_rank": self.sparse_rank,
            "rerank_score": self.rerank_score,
        }


def reciprocal_rank_fusion(
    dense_results: list[dict],
    sparse_results: list[dict],
    *,
    k: int = 60,
    weight_dense: float = 0.7,
    weight_sparse: float = 0.3,
    candidate_limit: int = 20,
) -> list[FusedResult]:
    """
    Merge two ranked lists via Weighted Reciprocal Rank Fusion.

    Parameters
    ----------
    dense_results:
        Ordered list of dicts from ``ChromaIndexStore.search()``.
        Each dict must have keys: ``id``, ``text``, ``metadata``, ``score``.
    sparse_results:
        Ordered list of dicts from ``BM25IndexStore.search()`` (``ScoredChunk``
        namedtuples also accepted — accessed via dict-like attribute fallback).
    k:
        RRF damping constant.  Standard value is 60.
    weight_dense:
        Multiplicative weight for the dense list's RRF contribution.
    weight_sparse:
        Multiplicative weight for the sparse list's RRF contribution.
    candidate_limit:
        Maximum number of candidates returned (sorted by rrf_score desc).

    Returns
    -------
    Sorted list of ``FusedResult`` objects, up to ``candidate_limit`` items.
    """
    # Accumulate per-chunk data keyed by chunk ID.
    scores: dict[str, float] = {}
    data: dict[str, dict] = {}      # id → {text, metadata, dense_score, sparse_score, …}

    # ── Dense pass ────────────────────────────────────────────────────────────
    for rank_0, item in enumerate(dense_results):
        cid = item["id"]
        rrf_contrib = weight_dense / (k + rank_0 + 1)  # rank_0 is 0-based
        scores[cid] = scores.get(cid, 0.0) + rrf_contrib

        if cid not in data:
            data[cid] = {
                "text": item["text"],
                "metadata": item.get("metadata", {}),
                "dense_score": item.get("score"),
                "sparse_score": None,
                "dense_rank": rank_0 + 1,
                "sparse_rank": None,
            }
        else:
            data[cid]["dense_score"] = item.get("score")
            data[cid]["dense_rank"] = rank_0 + 1

    # ── Sparse pass ───────────────────────────────────────────────────────────
    for rank_0, item in enumerate(sparse_results):
        # Support both plain dicts and ScoredChunk namedtuples.
        if hasattr(item, "_asdict"):
            item = item._asdict()

        cid = item.get("chunk_id") or item.get("id", "")
        rrf_contrib = weight_sparse / (k + rank_0 + 1)
        scores[cid] = scores.get(cid, 0.0) + rrf_contrib

        if cid not in data:
            data[cid] = {
                "text": item.get("text", ""),
                "metadata": item.get("metadata", {}),
                "dense_score": None,
                "sparse_score": item.get("score"),
                "dense_rank": None,
                "sparse_rank": rank_0 + 1,
            }
        else:
            data[cid]["sparse_score"] = item.get("score")
            data[cid]["sparse_rank"] = rank_0 + 1

    # ── Sort and cap ──────────────────────────────────────────────────────────
    sorted_ids = sorted(scores.keys(), key=lambda cid: scores[cid], reverse=True)
    top_ids = sorted_ids[:candidate_limit]

    return [
        FusedResult(
            id=cid,
            text=data[cid]["text"],
            metadata=data[cid]["metadata"],
            rrf_score=scores[cid],
            dense_score=data[cid]["dense_score"],
            sparse_score=data[cid]["sparse_score"],
            dense_rank=data[cid]["dense_rank"],
            sparse_rank=data[cid]["sparse_rank"],
        )
        for cid in top_ids
    ]
