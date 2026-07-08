"""
BM25 sparse index store.

Wraps ``rank_bm25.BM25Okapi`` with persistence (pickle) and versioning.

The BM25 index is *rebuilt from scratch* after every ingestion run to
guarantee it stays in sync with ChromaDB.  This avoids incremental-update
bugs and keeps the code simple — BM25 index builds are cheap (milliseconds
for tens of thousands of chunks).

Tokenisation: whitespace + punctuation splitting, lowercased.  Future
versions could swap in a more sophisticated tokeniser (e.g., BM25+ with
stemming) without changing the interface.
"""

from __future__ import annotations

import pickle
import re
from pathlib import Path
from typing import NamedTuple, Optional

from loguru import logger
from rank_bm25 import BM25Okapi

# Simple tokeniser: lowercase, split on non-alphanumeric runs, drop empty tokens.
_TOKEN_RE = re.compile(r"[^a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.split(text.lower()) if t]


class ScoredChunk(NamedTuple):
    """A chunk with its BM25 relevance score, returned by ``search``."""
    chunk_id: str
    text: str
    score: float
    metadata: dict


# Pickle format version — bump if the stored schema changes.
_PICKLE_VERSION = "bm25_v1"


class BM25IndexStore:
    """Persistent BM25 sparse index over all indexed chunks."""

    def __init__(self, index_path: Path) -> None:
        self._index_path = index_path
        self._bm25: Optional[BM25Okapi] = None
        self._chunk_ids: list[str] = []
        self._chunk_texts: list[str] = []
        self._chunk_metas: list[dict] = []

    # ── Build / Rebuild ───────────────────────────────────────────────────────

    def build(self, chunk_records: list[dict]) -> None:
        """
        (Re)build the BM25 index from a list of chunk records.

        Parameters
        ----------
        chunk_records:
            Each record is a dict with keys: ``id``, ``text``, ``metadata``.
            Typically produced by ``ChromaIndexStore.get_all_chunks()``.
        """
        if not chunk_records:
            logger.warning("BM25: build called with 0 chunks — index is now empty.")
            self._bm25 = None
            self._chunk_ids = []
            self._chunk_texts = []
            self._chunk_metas = []
            return

        self._chunk_ids = [r["id"] for r in chunk_records]
        self._chunk_texts = [r["text"] for r in chunk_records]
        self._chunk_metas = [r["metadata"] for r in chunk_records]

        tokenised_corpus = [_tokenize(t) for t in self._chunk_texts]
        self._bm25 = BM25Okapi(tokenised_corpus)

        logger.info(f"BM25: index built over {len(chunk_records)} chunk(s)")

    # ── Persistence ───────────────────────────────────────────────────────────

    def save(self) -> None:
        """Serialise the index to disk."""
        self._index_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": _PICKLE_VERSION,
            "bm25": self._bm25,
            "chunk_ids": self._chunk_ids,
            "chunk_texts": self._chunk_texts,
            "chunk_metas": self._chunk_metas,
        }
        with open(self._index_path, "wb") as f:
            pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
        logger.info(f"BM25: index saved to {self._index_path}")

    def load(self) -> bool:
        """
        Load the index from disk.

        Returns ``True`` on success, ``False`` if file is missing or the
        version tag doesn't match (caller should rebuild).
        """
        if not self._index_path.exists():
            logger.info("BM25: no saved index found; will rebuild after first ingestion.")
            return False

        try:
            with open(self._index_path, "rb") as f:
                payload = pickle.load(f)

            if payload.get("version") != _PICKLE_VERSION:
                logger.warning(
                    f"BM25: index version mismatch "
                    f"(stored={payload.get('version')}, expected={_PICKLE_VERSION}). "
                    "Rebuilding."
                )
                return False

            self._bm25 = payload["bm25"]
            self._chunk_ids = payload["chunk_ids"]
            self._chunk_texts = payload["chunk_texts"]
            self._chunk_metas = payload.get("chunk_metas", [])
            logger.info(
                f"BM25: loaded index with {len(self._chunk_ids)} chunk(s) "
                f"from {self._index_path}"
            )
            return True

        except Exception as exc:
            logger.error(f"BM25: failed to load index: {exc}. Will rebuild.")
            return False

    # ── Search ────────────────────────────────────────────────────────────────

    def search(self, query: str, top_k: int = 10) -> list[ScoredChunk]:
        """
        Return the top-k chunks by BM25 score.

        Parameters
        ----------
        query:
            Natural-language query string.
        top_k:
            Maximum number of results to return.
        """
        if self._bm25 is None:
            logger.warning("BM25: search called on empty index.")
            return []

        query_tokens = _tokenize(query)
        scores = self._bm25.get_scores(query_tokens)

        # Get indices of top_k highest scores.
        import numpy as np
        top_indices = np.argsort(scores)[::-1][:top_k]

        return [
            ScoredChunk(
                chunk_id=self._chunk_ids[i],
                text=self._chunk_texts[i],
                score=float(scores[i]),
                metadata=self._chunk_metas[i] if self._chunk_metas else {},
            )
            for i in top_indices
            if scores[i] > 0
        ]

    # ── Info ──────────────────────────────────────────────────────────────────

    def __len__(self) -> int:
        return len(self._chunk_ids)

    def is_loaded(self) -> bool:
        return self._bm25 is not None
