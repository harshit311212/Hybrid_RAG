"""
Document store.

Persists raw and processed documents to the local filesystem alongside the
original files so that re-indexing can happen without re-uploading.

Layout
------
``DATA_RAW_DIR/``
    Original file bytes copied here on first ingest (for files provided as
    paths outside the raw dir; already-raw-dir files are left in-place).

``DATA_PROCESSED_DIR/``
    One JSON sidecar per source file: ``{stem}.json``
    Contains the list of ``RawDocument`` dicts (content + metadata) produced
    by the loader.

Usage
-----
Before ingesting, call ``load_processed(path)`` — if it returns a list,
the documents are cached and the loader can be skipped.  If it returns
``None``, run the loader and call ``save(path, raw_text, documents)`` to
populate the cache.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Optional

from loguru import logger

from config.settings import Settings
from src.ingestion.loaders.base import RawDocument


class DocumentStore:
    """Filesystem-backed store for raw and processed documents."""

    def __init__(self, settings: Settings) -> None:
        self._raw_dir = settings.DATA_RAW_DIR
        self._processed_dir = settings.DATA_PROCESSED_DIR
        settings.ensure_dirs()

    # ── Public API ────────────────────────────────────────────────────────────

    def save(
        self,
        original_path: Path,
        raw_text: str,
        documents: list[RawDocument],
    ) -> None:
        """
        Persist a copy of the raw file and the processed document list.

        Parameters
        ----------
        original_path:
            The file that was loaded (may live anywhere on the filesystem).
        raw_text:
            The raw string content of the file (or a placeholder for binary
            formats like PDF).
        documents:
            The list of ``RawDocument`` objects produced by the loader.
        """
        # 1. Copy raw file to DATA_RAW_DIR (skip if already there).
        raw_dest = self._raw_dir / original_path.name
        if not raw_dest.exists() or raw_dest.resolve() != original_path.resolve():
            if original_path.suffix.lower() == ".pdf":
                shutil.copy2(original_path, raw_dest)
            else:
                raw_dest.write_text(raw_text, encoding="utf-8")
            logger.debug(f"DocumentStore: saved raw → {raw_dest}")

        # 2. Save processed JSON sidecar.
        sidecar_path = self._sidecar_path(original_path)
        payload = {
            "source_file": str(original_path.resolve()),
            "doc_count": len(documents),
            "documents": [d.to_dict() for d in documents],
        }
        sidecar_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        logger.debug(
            f"DocumentStore: saved processed sidecar → {sidecar_path} "
            f"({len(documents)} doc(s))"
        )

    def load_processed(self, original_path: Path) -> Optional[list[RawDocument]]:
        """
        Load cached processed documents for ``original_path``.

        Returns ``None`` if no sidecar exists yet (caller must run the loader).
        """
        sidecar_path = self._sidecar_path(original_path)
        if not sidecar_path.exists():
            return None

        try:
            payload = json.loads(sidecar_path.read_text(encoding="utf-8"))
            documents = [RawDocument.from_dict(d) for d in payload["documents"]]
            logger.debug(
                f"DocumentStore: loaded {len(documents)} cached doc(s) "
                f"for {original_path.name}"
            )
            return documents
        except Exception as exc:
            logger.warning(
                f"DocumentStore: failed to load sidecar for {original_path.name}: {exc}. "
                "Will re-process."
            )
            return None

    def has_processed(self, original_path: Path) -> bool:
        """Return ``True`` if a valid processed sidecar exists."""
        return self._sidecar_path(original_path).exists()

    def delete_processed(self, original_path: Path) -> None:
        """Delete the cached sidecar (forces re-processing on next ingest)."""
        sidecar = self._sidecar_path(original_path)
        if sidecar.exists():
            sidecar.unlink()
            logger.info(f"DocumentStore: deleted sidecar for {original_path.name}")

    # ── Private helpers ───────────────────────────────────────────────────────

    def _sidecar_path(self, original_path: Path) -> Path:
        """Return the expected sidecar path for a given source file."""
        return self._processed_dir / f"{original_path.stem}.json"
