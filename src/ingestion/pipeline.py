"""
Ingestion pipeline.

Top-level orchestrator that wires together loaders → storage → chunkers →
embedder → deduplicator → index manager for one or more input files.

Pipeline per file
-----------------
1.  **Load**: Run the format-specific loader (or restore from cache).
2.  **Store**: Persist raw file + processed sidecar to ``DocumentStore``.
3.  **Chunk**: Split every ``RawDocument`` into ``Chunk`` objects using the
    configured strategy.
4.  **Embed**: Batch-embed all chunk texts via ``GeminiEmbedder``.
5.  **Dedup**: Filter out near-duplicates using ``Deduplicator.filter_batch``.
6.  **Index**: Call ``IndexManager.upsert_source`` (ChromaDB + BM25 sync).
7.  **Report**: Accumulate per-file stats into ``IngestionReport``.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
from loguru import logger
from tqdm import tqdm

from config.settings import Settings
from src.indexing.bm25_store import BM25IndexStore
from src.indexing.chroma_store import ChromaIndexStore
from src.indexing.embedder import get_embedder
from src.indexing.index_manager import IndexManager
from src.ingestion.chunkers.chunker_factory import ChunkerFactory
from src.ingestion.deduplicator import Deduplicator
from src.ingestion.loaders.loader_factory import LoaderFactory
from src.ingestion.storage import DocumentStore


# ── Report dataclass ──────────────────────────────────────────────────────────

@dataclass
class FileResult:
    """Per-file ingestion outcome."""

    path: str
    status: str               # "ok" | "skipped" | "error"
    documents_loaded: int = 0
    chunks_total: int = 0
    chunks_inserted: int = 0
    chunks_skipped_dedup: int = 0
    elapsed_seconds: float = 0.0
    error: Optional[str] = None


@dataclass
class IngestionReport:
    """Aggregated report for a full ingestion run."""

    files_processed: int = 0
    files_errored: int = 0
    chunks_total: int = 0
    chunks_inserted: int = 0
    chunks_skipped_dedup: int = 0
    elapsed_seconds: float = 0.0
    file_results: list[FileResult] = field(default_factory=list)

    def add(self, result: FileResult) -> None:
        self.file_results.append(result)
        if result.status == "error":
            self.files_errored += 1
        else:
            self.files_processed += 1
            self.chunks_total += result.chunks_total
            self.chunks_inserted += result.chunks_inserted
            self.chunks_skipped_dedup += result.chunks_skipped_dedup

    def summary(self) -> str:
        lines = [
            "─" * 60,
            "  INGESTION REPORT",
            "─" * 60,
            f"  Files processed : {self.files_processed}",
            f"  Files errored   : {self.files_errored}",
            f"  Chunks total    : {self.chunks_total}",
            f"  Chunks inserted : {self.chunks_inserted}",
            f"  Dedup skipped   : {self.chunks_skipped_dedup}",
            f"  Elapsed         : {self.elapsed_seconds:.1f}s",
            "─" * 60,
        ]
        for r in self.file_results:
            icon = "✓" if r.status == "ok" else ("!" if r.status == "skipped" else "✗")
            lines.append(
                f"  {icon} {Path(r.path).name}: "
                f"{r.chunks_inserted} inserted, "
                f"{r.chunks_skipped_dedup} dedup-skipped"
                + (f"  [ERROR: {r.error}]" if r.error else "")
            )
        lines.append("─" * 60)
        return "\n".join(lines)


# ── Pipeline ──────────────────────────────────────────────────────────────────

class IngestionPipeline:
    """
    End-to-end document ingestion pipeline.

    Parameters
    ----------
    settings:
        Pipeline configuration.
    strategy:
        Override the chunking strategy (defaults to ``settings.CHUNKING_STRATEGY``).
    force_reindex:
        If ``True``, skip the processed-document cache and re-run loaders.
    """

    def __init__(
        self,
        settings: Settings,
        strategy: Optional[str] = None,
        force_reindex: bool = False,
    ) -> None:
        self._settings = settings
        self._strategy = strategy or settings.CHUNKING_STRATEGY
        self._force_reindex = force_reindex

        # Initialise components
        self._embedder = get_embedder(settings)
        self._doc_store = DocumentStore(settings)
        self._deduplicator = Deduplicator(settings)

        chroma = ChromaIndexStore(settings)
        chroma.connect()

        bm25 = BM25IndexStore(settings.BM25_INDEX_PATH)
        if not bm25.load():
            # No saved index — will be built after first successful upsert.
            pass

        self._index_manager = IndexManager(chroma, bm25, settings)
        self._chroma = chroma

        # Build the chunker (semantic strategy needs the embedder).
        self._chunker = ChunkerFactory.get(
            strategy=self._strategy,
            settings=settings,
            embedder=self._embedder if self._strategy == "semantic" else None,
        )

        logger.info(
            f"IngestionPipeline ready "
            f"(strategy={self._strategy}, force_reindex={self._force_reindex})"
        )

    # ── Public API ────────────────────────────────────────────────────────────

    def ingest_files(self, paths: list[Path]) -> IngestionReport:
        """
        Ingest a list of files and return a consolidated report.
        """
        run_start = time.perf_counter()
        report = IngestionReport()

        # Load existing embeddings once — used for global dedup across all files.
        logger.info("Loading existing embeddings for dedup check…")
        existing_embeddings, existing_ids = self._chroma.get_all_embeddings()
        logger.info(f"  {len(existing_ids)} existing chunk(s) in collection.")

        for path in tqdm(paths, desc="Ingesting files", unit="file"):
            result = self._ingest_single(path, existing_embeddings, existing_ids)
            report.add(result)
            report.elapsed_seconds = time.perf_counter() - run_start

            # Update the existing pool with newly accepted embeddings so that
            # the next file in this run also benefits from global dedup.
            if result.chunks_inserted > 0:
                fresh_embs, fresh_ids = self._chroma.get_all_embeddings()
                existing_embeddings = fresh_embs
                existing_ids = fresh_ids

        report.elapsed_seconds = time.perf_counter() - run_start
        logger.info(report.summary())
        return report

    def ingest_directory(
        self,
        directory: Path,
        recursive: bool = True,
    ) -> IngestionReport:
        """
        Ingest all supported files under ``directory``.
        """
        supported = set(LoaderFactory.supported_extensions())
        glob_fn = directory.rglob if recursive else directory.glob
        paths = sorted(
            p for p in glob_fn("*")
            if p.is_file() and p.suffix.lower() in supported
        )
        logger.info(f"Found {len(paths)} supported file(s) in {directory}")
        return self.ingest_files(paths)

    # ── Private per-file logic ────────────────────────────────────────────────

    def _ingest_single(
        self,
        path: Path,
        existing_embeddings: np.ndarray,
        existing_ids: list[str],
    ) -> FileResult:
        t0 = time.perf_counter()

        # ── Step 1: Load ──────────────────────────────────────────────────────
        try:
            cached = (
                None if self._force_reindex
                else self._doc_store.load_processed(path)
            )

            if cached is not None:
                documents = cached
                logger.info(f"[{path.name}] Using cached processed documents.")
            else:
                loader = LoaderFactory.get(path)
                documents = loader.load(path)

                # Persist raw + processed.
                raw_text = path.read_text(encoding="utf-8", errors="replace") \
                    if path.suffix.lower() != ".pdf" else f"<binary PDF: {path.name}>"
                self._doc_store.save(path, raw_text, documents)

        except Exception as exc:
            logger.error(f"[{path.name}] Load failed: {exc}")
            return FileResult(
                path=str(path), status="error",
                elapsed_seconds=time.perf_counter() - t0,
                error=str(exc),
            )

        if not documents:
            logger.warning(f"[{path.name}] Loader returned 0 documents — skipping.")
            return FileResult(path=str(path), status="skipped",
                              elapsed_seconds=time.perf_counter() - t0)

        # ── Step 2: Chunk ─────────────────────────────────────────────────────
        try:
            all_chunks = []
            for doc in documents:
                all_chunks.extend(self._chunker.chunk(doc))
            
            # Re-assign chunk_index to ensure global uniqueness per file
            for idx, chunk in enumerate(all_chunks):
                chunk.metadata.chunk_index = idx
        except Exception as exc:
            logger.error(f"[{path.name}] Chunking failed: {exc}")
            return FileResult(
                path=str(path), status="error",
                documents_loaded=len(documents),
                elapsed_seconds=time.perf_counter() - t0,
                error=str(exc),
            )

        if not all_chunks:
            logger.warning(f"[{path.name}] Chunker returned 0 chunks — skipping.")
            return FileResult(path=str(path), status="skipped",
                              documents_loaded=len(documents),
                              elapsed_seconds=time.perf_counter() - t0)

        # ── Step 3: Embed ─────────────────────────────────────────────────────
        try:
            texts = [c.text for c in all_chunks]
            embeddings = self._embedder.embed_batch(texts, show_progress=len(texts) > 50)
        except Exception as exc:
            logger.error(f"[{path.name}] Embedding failed: {exc}")
            return FileResult(
                path=str(path), status="error",
                documents_loaded=len(documents),
                chunks_total=len(all_chunks),
                elapsed_seconds=time.perf_counter() - t0,
                error=str(exc),
            )

        # ── Step 4: Dedup ─────────────────────────────────────────────────────
        chunk_ids = [c.id for c in all_chunks]
        accepted_indices, dedup_results = self._deduplicator.filter_batch(
            embeddings, chunk_ids, existing_embeddings, existing_ids
        )
        skipped = len(all_chunks) - len(accepted_indices)

        if skipped:
            logger.info(f"[{path.name}] Dedup: {skipped} near-duplicate(s) skipped.")

        accepted_chunks = [all_chunks[i] for i in accepted_indices]
        accepted_embeddings = embeddings[accepted_indices]

        if not accepted_chunks:
            logger.info(f"[{path.name}] All chunks are near-duplicates — nothing inserted.")
            return FileResult(
                path=str(path), status="ok",
                documents_loaded=len(documents),
                chunks_total=len(all_chunks),
                chunks_inserted=0,
                chunks_skipped_dedup=skipped,
                elapsed_seconds=time.perf_counter() - t0,
            )

        # ── Step 5: Index ─────────────────────────────────────────────────────
        try:
            result = self._index_manager.upsert_source(
                source_file=str(path.resolve()),
                chunks=accepted_chunks,
                embeddings=accepted_embeddings,
            )
        except Exception as exc:
            logger.error(f"[{path.name}] Indexing failed: {exc}")
            return FileResult(
                path=str(path), status="error",
                documents_loaded=len(documents),
                chunks_total=len(all_chunks),
                chunks_skipped_dedup=skipped,
                elapsed_seconds=time.perf_counter() - t0,
                error=str(exc),
            )

        elapsed = time.perf_counter() - t0
        logger.info(
            f"[{path.name}] Done in {elapsed:.1f}s — "
            f"{result['inserted']} inserted, {skipped} dedup-skipped"
        )
        return FileResult(
            path=str(path),
            status="ok",
            documents_loaded=len(documents),
            chunks_total=len(all_chunks),
            chunks_inserted=result["inserted"],
            chunks_skipped_dedup=skipped,
            elapsed_seconds=elapsed,
        )
