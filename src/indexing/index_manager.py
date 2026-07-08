"""
Index manager.

Orchestrates atomic writes to the ChromaDB dense index and BM25 sparse index,
guaranteeing they stay in sync at all times.

Invariant: after every call to ``upsert_source``, the BM25 index reflects
the full content of the ChromaDB collection.

Rollback: if the BM25 rebuild fails after a successful ChromaDB upsert, the
newly inserted ChromaDB records are deleted to restore consistency.

Re-indexing: ``upsert_source`` always deletes existing chunks for the source
file before inserting new ones (full-replacement strategy).
"""

from __future__ import annotations

import numpy as np
from loguru import logger

from config.settings import Settings
from src.indexing.bm25_store import BM25IndexStore
from src.indexing.chroma_store import ChromaIndexStore
from src.ingestion.chunkers.base import Chunk


class IndexManager:
    """
    Coordinates writes to ChromaDB and BM25, ensuring they remain in sync.
    """

    def __init__(
        self,
        chroma: ChromaIndexStore,
        bm25: BM25IndexStore,
        settings: Settings,
    ) -> None:
        self._chroma = chroma
        self._bm25 = bm25
        self._settings = settings

    # ── Public API ────────────────────────────────────────────────────────────

    def upsert_source(
        self,
        source_file: str,
        chunks: list[Chunk],
        embeddings: np.ndarray,
    ) -> dict:
        """
        Replace all chunks for ``source_file`` with the new batch.

        Steps
        -----
        1. Delete existing chunks for ``source_file`` from ChromaDB.
        2. Insert new chunks + embeddings into ChromaDB.
        3. Rebuild BM25 from the full ChromaDB collection.
        4. Persist BM25 to disk.
        5. On BM25 failure, roll back step 2 and re-raise.

        Returns
        -------
        dict with keys: ``deleted``, ``inserted``, ``bm25_total``.
        """
        if not chunks:
            logger.info(f"IndexManager: no chunks to insert for '{source_file}'")
            return {"deleted": 0, "inserted": 0, "bm25_total": len(self._bm25)}

        # Step 1: Delete existing chunks for this source.
        deleted = self._chroma.delete_by_source(source_file)

        inserted_ids: list[str] = []
        try:
            # Step 2: Insert new chunks.
            self._chroma.upsert(chunks, embeddings)
            inserted_ids = [c.id for c in chunks]
            logger.info(
                f"IndexManager: inserted {len(chunks)} chunk(s) for '{source_file}' "
                f"(replaced {deleted} old)"
            )

            # Step 3: Rebuild BM25 from full collection.
            self._rebuild_bm25()

        except Exception as exc:
            # Rollback: remove the chunks we just inserted.
            if inserted_ids:
                logger.error(
                    f"IndexManager: error after ChromaDB insert — rolling back "
                    f"{len(inserted_ids)} chunk(s). Cause: {exc}"
                )
                try:
                    self._chroma._collection.delete(ids=inserted_ids)
                except Exception as rollback_exc:
                    logger.critical(
                        f"IndexManager: rollback failed! ChromaDB and BM25 may be "
                        f"out of sync. Manual intervention required. "
                        f"Rollback error: {rollback_exc}"
                    )
            raise

        return {
            "deleted": deleted,
            "inserted": len(chunks),
            "bm25_total": len(self._bm25),
        }

    def rebuild_all(self) -> None:
        """Force a full BM25 rebuild from the current ChromaDB state."""
        self._rebuild_bm25()

    # ── Private helpers ───────────────────────────────────────────────────────

    def _rebuild_bm25(self) -> None:
        """Rebuild BM25 from the entire ChromaDB collection, then persist."""
        all_chunks = self._chroma.get_all_chunks()
        self._bm25.build(all_chunks)
        self._bm25.save()
        logger.info(
            f"IndexManager: BM25 rebuilt and saved "
            f"({len(all_chunks)} total chunk(s))"
        )
