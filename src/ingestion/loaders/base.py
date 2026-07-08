"""
Base types and abstract interface for all document loaders.

Each loader converts a file on disk into a list of ``RawDocument`` objects,
one per logical section (markdown/HTML) or page (PDF), or one for the whole
file (plain text).  All text is normalised before being stored.

``DocumentMetadata`` captures provenance information that flows through the
entire pipeline and is ultimately stored as ChromaDB metadata on each chunk.
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional


@dataclass
class DocumentMetadata:
    """Provenance metadata attached to every raw document and inherited by chunks."""

    source_file: str
    """Absolute or relative path of the originating file."""

    file_type: str
    """One of: markdown, text, html, pdf."""

    section_heading: Optional[str] = None
    """Nearest section heading for this block of text, if detectable."""

    page_number: Optional[int] = None
    """1-based page number (PDF only)."""

    ingested_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    """UTC timestamp of when this document was ingested."""

    loader_version: str = "1.0"
    """Loader version tag — enables cache-invalidation on re-ingestion."""

    def to_dict(self) -> dict:
        """Serialise to a plain dict for JSON / ChromaDB metadata storage."""
        return {
            "source_file": self.source_file,
            "file_type": self.file_type,
            "section_heading": self.section_heading or "",
            "page_number": self.page_number if self.page_number is not None else -1,
            "ingested_at": self.ingested_at.isoformat(),
            "loader_version": self.loader_version,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "DocumentMetadata":
        return cls(
            source_file=d["source_file"],
            file_type=d["file_type"],
            section_heading=d.get("section_heading") or None,
            page_number=d.get("page_number") if d.get("page_number", -1) != -1 else None,
            ingested_at=datetime.fromisoformat(d["ingested_at"]),
            loader_version=d.get("loader_version", "1.0"),
        )


@dataclass
class RawDocument:
    """
    A single logical unit returned by a loader.

    ``content`` contains the cleaned, normalised text ready for chunking.
    ``raw_text`` preserves the original file bytes as a string so the file can
    be re-indexed without re-uploading.
    """

    content: str
    metadata: DocumentMetadata
    raw_text: str = ""

    def to_dict(self) -> dict:
        return {
            "content": self.content,
            "raw_text": self.raw_text,
            "metadata": self.metadata.to_dict(),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "RawDocument":
        return cls(
            content=d["content"],
            raw_text=d.get("raw_text", ""),
            metadata=DocumentMetadata.from_dict(d["metadata"]),
        )


class UnsupportedFormatError(ValueError):
    """Raised when no loader exists for a given file extension."""


class BaseLoader(ABC):
    """Abstract base for all format-specific document loaders."""

    @abstractmethod
    def load(self, path: Path) -> list[RawDocument]:
        """
        Parse ``path`` and return a list of ``RawDocument`` objects.

        Loaders should return one document per logical section (markdown / HTML)
        or per page (PDF).  For plain text, a single document is acceptable.
        """

    # ── Shared text-normalisation helpers ────────────────────────────────────

    @staticmethod
    def _normalize_text(text: str) -> str:
        """
        Normalise whitespace and line endings without destroying content.

        - Unify line endings to ``\\n``.
        - Collapse 3+ consecutive blank lines to 2.
        - Collapse runs of spaces/tabs within a line to a single space.
        """
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        text = re.sub(r"\n{3,}", "\n\n", text)
        text = re.sub(r"[ \t]+", " ", text)
        return text.strip()

    @staticmethod
    def _strip_control_chars(text: str) -> str:
        """Remove non-printable control characters (except \\n and \\t)."""
        return re.sub(r"[\x00-\x08\x0b-\x0c\x0e-\x1f\x7f]", "", text)

    def _clean(self, text: str) -> str:
        return BaseLoader._normalize_text(BaseLoader._strip_control_chars(text))
