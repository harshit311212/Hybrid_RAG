"""
ChromaDB index store.

Manages the ChromaDB collection used as the dense vector store.

Design decisions:
- Uses ``cosine`` HNSW space so similarity scores are human-readable (0–1).
- Chunk IDs are deterministic (source + index hash) so re-ingesting the
  same file performs an *upsert* (update) rather than accumulating duplicates.
- ``delete_by_source`` enables the full-replacement re-indexing strategy:
  delete all chunks for a source, then insert the fresh batch.
- ``get_all_embeddings`` retrieves existing vectors for global deduplication.
  For collections > DEDUP_FAISS_THRESHOLD this is called once per ingestion
  run (the deduplicator caches the result).
"""

from __future__ import annotations

from typing import Optional

import chromadb
import numpy as np
from loguru import logger

from config.settings import Settings
from src.ingestion.chunkers.base import Chunk


class ChromaIndexStore:
    """Wrapper around a ChromaDB collection."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._collection = None

    # ── Connection ────────────────────────────────────────────────────────────

    def connect(self) -> None:
        """Establish connection to ChromaDB and get/create the collection."""
        if self._settings.CHROMA_USE_SERVER:
            client = chromadb.HttpClient(
                host=self._settings.CHROMA_HOST,
                port=self._settings.CHROMA_PORT,
            )
            logger.info(
                f"ChromaDB: connected to server at "
                f"{self._settings.CHROMA_HOST}:{self._settings.CHROMA_PORT}"
            )
        else:
            client = chromadb.EphemeralClient()
            logger.info("ChromaDB: using in-process EphemeralClient (dev / test mode)")

        self._collection = client.get_or_create_collection(
            name=self._settings.CHROMA_COLLECTION,
            metadata={"hnsw:space": "cosine"},
        )
        logger.info(
            f"ChromaDB: collection '{self._settings.CHROMA_COLLECTION}' "
            f"— {self._collection.count()} existing chunk(s)"
        )

    def _ensure_connected(self) -> None:
        if self._collection is None:
            self.connect()

    # ── Write ──────────────────────────────────────────────────────────────────

    def upsert(self, chunks: list[Chunk], embeddings: np.ndarray) -> None:
        """
        Insert or update chunks in the collection.

        Parameters
        ----------
        chunks:
            Chunk objects whose ``id`` property is used as the ChromaDB ID.
        embeddings:
            (N, D) float32 array — one embedding per chunk, same order.
        """
        self._ensure_connected()

        if not chunks:
            return

        ids = [c.id for c in chunks]
        documents = [c.text for c in chunks]
        metadatas = [c.metadata.to_dict() for c in chunks]
        emb_list = embeddings.tolist()

        self._collection.upsert(
            ids=ids,
            documents=documents,
            metadatas=metadatas,
            embeddings=emb_list,
        )
        logger.debug(f"ChromaDB: upserted {len(chunks)} chunk(s)")

    def delete_by_source(self, source_file: str) -> int:
        """
        Delete all chunks whose ``source_file`` metadata matches.

        Returns the number of chunks deleted.
        """
        self._ensure_connected()

        result = self._collection.get(
            where={"source_file": source_file},
            include=[],
        )
        ids_to_delete: list[str] = result.get("ids", [])

        if ids_to_delete:
            self._collection.delete(ids=ids_to_delete)
            logger.info(
                f"ChromaDB: deleted {len(ids_to_delete)} chunk(s) "
                f"for source '{source_file}'"
            )
        return len(ids_to_delete)

    # ── Read ──────────────────────────────────────────────────────────────────

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 10,
    ) -> list[dict]:
        """
        Dense vector search: find the top-k most similar chunks to
        ``query_embedding`` using cosine similarity (HNSW).

        Parameters
        ----------
        query_embedding:
            1-D float32 embedding of the user query.
        top_k:
            Number of results to retrieve.

        Returns
        -------
        list of dicts, each containing:
            - ``id``       : chunk ID
            - ``text``     : chunk text
            - ``metadata`` : flat metadata dict
            - ``score``    : cosine similarity (0–1); higher is better
        """
        self._ensure_connected()

        results = self._collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=min(top_k, self._collection.count() or 1),
            include=["documents", "metadatas", "distances"],
        )

        ids = results.get("ids", [[]])[0]
        docs = results.get("documents", [[]])[0]
        metas = results.get("metadatas", [[]])[0]
        # ChromaDB returns cosine *distance* (0 = identical, 2 = opposite)
        # when hnsw:space is "cosine".  Convert to similarity: sim = 1 - dist.
        distances = results.get("distances", [[]])[0]

        return [
            {
                "id": cid,
                "text": doc,
                "metadata": meta,
                "score": float(1.0 - dist),
            }
            for cid, doc, meta, dist in zip(ids, docs, metas, distances)
        ]

    def get_all_embeddings(self) -> tuple[np.ndarray, list[str]]:
        """
        Retrieve all embeddings and their IDs from the collection.

        Returns
        -------
        embeddings:
            (N, D) float32 array, or empty array if collection is empty.
        ids:
            Matching list of chunk IDs (same order as embeddings rows).
        """
        self._ensure_connected()

        result = self._collection.get(include=["embeddings"])
        ids: list[str] = result.get("ids", [])
        raw_embeddings = result.get("embeddings")
        if raw_embeddings is None:
            raw_embeddings = []

        if len(raw_embeddings) == 0:
            return np.array([], dtype=np.float32), []

        return np.array(raw_embeddings, dtype=np.float32), ids

    def get_all_chunks(self) -> list[dict]:
        """
        Retrieve all documents + metadata (no embeddings) for BM25 index rebuild.
        """
        self._ensure_connected()

        result = self._collection.get(include=["documents", "metadatas"])
        ids = result.get("ids", [])
        docs = result.get("documents", [])
        metas = result.get("metadatas", [])

        return [
            {"id": cid, "text": doc, "metadata": meta}
            for cid, doc, meta in zip(ids, docs, metas)
        ]

    def count(self) -> int:
        """Return the total number of chunks in the collection."""
        self._ensure_connected()
        return self._collection.count()

    def collection_stats(self) -> dict:
        """Return summary statistics about the collection."""
        self._ensure_connected()

        all_items = self.get_all_chunks()
        total = len(all_items)

        sources: set[str] = set()
        strategy_counts: dict[str, int] = {}
        file_types: dict[str, int] = {}

        for item in all_items:
            meta = item["metadata"]
            sources.add(meta.get("source_file", ""))
            strat = meta.get("chunk_strategy", "unknown")
            strategy_counts[strat] = strategy_counts.get(strat, 0) + 1
            ftype = meta.get("file_type", "unknown")
            file_types[ftype] = file_types.get(ftype, 0) + 1

        return {
            "total_chunks": total,
            "unique_sources": len(sources),
            "sources": sorted(sources),
            "strategy_distribution": strategy_counts,
            "file_type_distribution": file_types,
        }
