"""
Fixed-size chunker (Strategy: ``fixed``).

Splits document text into chunks of exactly ``CHUNK_SIZE`` characters with
``CHUNK_OVERLAP`` characters of overlap between adjacent chunks.  This is the
language-agnostic baseline — fast, predictable, but does not respect sentence
or paragraph boundaries.

Uses LangChain's ``CharacterTextSplitter`` under the hood.
"""

from __future__ import annotations

from langchain_text_splitters import CharacterTextSplitter
from loguru import logger

from config.settings import Settings
from src.ingestion.chunkers.base import BaseChunker, Chunk
from src.ingestion.loaders.base import RawDocument


class FixedChunker(BaseChunker):
    """Baseline chunker: fixed character-count windows with overlap."""

    STRATEGY = "fixed"

    def __init__(self, settings: Settings) -> None:
        self._splitter = CharacterTextSplitter(
            separator="",           # split on any boundary
            chunk_size=settings.CHUNK_SIZE,
            chunk_overlap=settings.CHUNK_OVERLAP,
            length_function=len,
            is_separator_regex=False,
        )

    def chunk(self, document: RawDocument) -> list[Chunk]:
        raw_chunks = self._splitter.split_text(document.content)

        if not raw_chunks:
            logger.warning(
                f"FixedChunker produced 0 chunks for {document.metadata.source_file}"
            )
            return []

        chunks = [
            self._make_chunk(text, document, idx, self.STRATEGY)
            for idx, text in enumerate(raw_chunks)
            if text.strip()
        ]

        logger.debug(
            f"FixedChunker: {document.metadata.source_file!r} "
            f"({document.metadata.section_heading or 'no heading'}) "
            f"→ {len(chunks)} chunk(s)"
        )
        return chunks
