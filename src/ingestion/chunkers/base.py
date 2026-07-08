"""
Base types for all chunking strategies.

``ChunkMetadata`` extends ``DocumentMetadata`` with chunk-level fields:
chunk index within the source document, which strategy produced this chunk,
character count, and approximate token count.

``Chunk`` is the unit of data stored in ChromaDB and BM25.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from src.ingestion.loaders.base import DocumentMetadata, RawDocument
from abc import ABC, abstractmethod


@dataclass
class ChunkMetadata:
    """Full provenance metadata for a single chunk stored in the indexes."""

    # ── Inherited from document ───────────────────────────────────────────────
    source_file: str
    file_type: str
    section_heading: Optional[str]
    page_number: Optional[int]
    ingested_at: str          # ISO-8601 string (flattened from datetime)
    loader_version: str

    # ── Chunk-specific ────────────────────────────────────────────────────────
    chunk_index: int
    chunk_strategy: str       # fixed | recursive | semantic
    char_count: int
    token_count: int          # approximate, from tiktoken

    def to_dict(self) -> dict:
        """
        Serialise to a flat dict.

        ChromaDB metadata values must be str, int, float, or bool — no None,
        no nested objects.  We replace None with sentinel values here.
        """
        return {
            "source_file": self.source_file,
            "file_type": self.file_type,
            "section_heading": self.section_heading or "",
            "page_number": self.page_number if self.page_number is not None else -1,
            "ingested_at": self.ingested_at,
            "loader_version": self.loader_version,
            "chunk_index": self.chunk_index,
            "chunk_strategy": self.chunk_strategy,
            "char_count": self.char_count,
            "token_count": self.token_count,
        }

    @classmethod
    def from_document_metadata(
        cls,
        doc_meta: DocumentMetadata,
        *,
        chunk_index: int,
        chunk_strategy: str,
        char_count: int,
        token_count: int,
    ) -> "ChunkMetadata":
        return cls(
            source_file=doc_meta.source_file,
            file_type=doc_meta.file_type,
            section_heading=doc_meta.section_heading,
            page_number=doc_meta.page_number,
            ingested_at=doc_meta.ingested_at.isoformat(),
            loader_version=doc_meta.loader_version,
            chunk_index=chunk_index,
            chunk_strategy=chunk_strategy,
            char_count=char_count,
            token_count=token_count,
        )


@dataclass
class Chunk:
    """A single indexable unit of text derived from a ``RawDocument``."""

    text: str
    metadata: ChunkMetadata

    @property
    def id(self) -> str:
        """
        Deterministic chunk ID based on source + index.

        Using source + index (not content hash) means that re-ingesting a
        changed file with ``--force-reindex`` produces the same IDs and
        ChromaDB performs an *update* (upsert) rather than accumulating
        duplicate rows.
        """
        import hashlib
        key = f"{self.metadata.source_file}::{self.metadata.section_heading}::{self.metadata.page_number}::{self.metadata.chunk_index}"
        return hashlib.sha256(key.encode()).hexdigest()[:32]


def _count_tokens(text: str) -> int:
    """Approximate token count using tiktoken (cl100k_base encoding)."""
    try:
        import tiktoken
        enc = tiktoken.get_encoding("cl100k_base")
        return len(enc.encode(text, disallowed_special=()))
    except Exception:
        # Graceful fallback: rough word-based estimate.
        return max(1, len(text.split()) * 4 // 3)


class BaseChunker(ABC):
    """Abstract base for all chunking strategies."""

    @abstractmethod
    def chunk(self, document: RawDocument) -> list[Chunk]:
        """
        Split ``document`` into a list of ``Chunk`` objects.

        Each chunk must have a unique ``chunk_index`` within this document
        and must carry the document's ``section_heading`` in its metadata.
        """

    def _make_chunk(
        self,
        text: str,
        doc: RawDocument,
        chunk_index: int,
        strategy: str,
    ) -> Chunk:
        """Helper to construct a ``Chunk`` with correct metadata."""
        char_count = len(text)
        token_count = _count_tokens(text)
        meta = ChunkMetadata.from_document_metadata(
            doc.metadata,
            chunk_index=chunk_index,
            chunk_strategy=strategy,
            char_count=char_count,
            token_count=token_count,
        )
        return Chunk(text=text, metadata=meta)
