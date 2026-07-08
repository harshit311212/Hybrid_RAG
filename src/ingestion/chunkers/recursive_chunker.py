"""
Recursive character-splitting chunker (Strategy: ``recursive``).

Uses LangChain's ``RecursiveCharacterTextSplitter`` with a separator
hierarchy that respects document structure:

  1. Markdown / RST section headers (``\\n## ``, ``\\n### ``, etc.)
  2. Double newline (paragraph boundary)
  3. Single newline (line boundary)
  4. Sentence-ending punctuation followed by space
  5. Space (word boundary)
  6. Empty string (character-level last resort)

This approach produces coherent, semantically meaningful chunks that tend
to align with paragraph/section boundaries, significantly improving
retrieval quality over fixed-size splitting.
"""

from __future__ import annotations

from langchain_text_splitters import RecursiveCharacterTextSplitter
from loguru import logger

from config.settings import Settings
from src.ingestion.chunkers.base import BaseChunker, Chunk
from src.ingestion.loaders.base import RawDocument

# Separator priority list — ordered from coarsest to finest granularity.
_SEPARATORS: list[str] = [
    # Markdown heading boundaries (prefer splitting here first)
    "\n# ",
    "\n## ",
    "\n### ",
    "\n#### ",
    "\n##### ",
    "\n###### ",
    # Paragraph and line breaks
    "\n\n",
    "\n",
    # Sentence terminators followed by space
    ". ",
    "! ",
    "? ",
    # Word boundary
    " ",
    # Last resort: character-level
    "",
]


class RecursiveChunker(BaseChunker):
    """Structure-aware chunker using a separator hierarchy."""

    STRATEGY = "recursive"

    def __init__(self, settings: Settings) -> None:
        self._splitter = RecursiveCharacterTextSplitter(
            separators=_SEPARATORS,
            chunk_size=settings.CHUNK_SIZE,
            chunk_overlap=settings.CHUNK_OVERLAP,
            length_function=len,
            is_separator_regex=False,
        )

    def chunk(self, document: RawDocument) -> list[Chunk]:
        raw_chunks = self._splitter.split_text(document.content)

        if not raw_chunks:
            logger.warning(
                f"RecursiveChunker produced 0 chunks for {document.metadata.source_file}"
            )
            return []

        chunks = [
            self._make_chunk(text, document, idx, self.STRATEGY)
            for idx, text in enumerate(raw_chunks)
            if text.strip()
        ]

        logger.debug(
            f"RecursiveChunker: {document.metadata.source_file!r} "
            f"({document.metadata.section_heading or 'no heading'}) "
            f"→ {len(chunks)} chunk(s)"
        )
        return chunks
