"""
PDF loader.

Primary extractor: ``pypdf`` — fast, pure-Python, per-page text.
Fallback extractor: ``pdfminer.six`` — handles complex layouts, multi-column
                    text, and embedded fonts that confuse pypdf.

Section-heading heuristic: within a page's text, lines that are very short
(< 80 chars), preceded and followed by blank lines, and in title case or ALL
CAPS are treated as section headings.

Returns one ``RawDocument`` per page so that ``page_number`` metadata is
always accurate.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

from loguru import logger

from src.ingestion.loaders.base import BaseLoader, DocumentMetadata, RawDocument

# Heading heuristic — a line is a heading candidate if it:
# • is not empty
# • is ≤ 100 chars
# • is title-cased or ALL CAPS
# • does not end with typical sentence punctuation
_HEADING_RE = re.compile(r"^(?:[A-Z][A-Za-z0-9 \-,&()]{0,98}|[A-Z0-9 \-]{3,99})$")


def _detect_heading(text: str) -> Optional[str]:
    """Return the first heading-like line in a block, or None."""
    for line in text.splitlines():
        stripped = line.strip()
        if stripped and _HEADING_RE.match(stripped) and not stripped.endswith((".", ",", ";")):
            return stripped
    return None


class PDFLoader(BaseLoader):
    """Load a PDF file; one ``RawDocument`` per page."""

    def load(self, path: Path) -> list[RawDocument]:
        raw_bytes = path.read_bytes()
        pages = self._extract_with_pypdf(path)

        if not any(pages):
            logger.warning(f"pypdf extracted no text from {path}; falling back to pdfminer.")
            pages = self._extract_with_pdfminer(raw_bytes)

        documents: list[RawDocument] = []
        raw_text_repr = f"<binary PDF: {path.name}>"

        for page_num, page_text in enumerate(pages, start=1):
            cleaned = self._clean(page_text)
            if not cleaned:
                continue

            heading = _detect_heading(cleaned)

            documents.append(
                RawDocument(
                    content=cleaned,
                    raw_text=raw_text_repr,  # PDF bytes not stored as string
                    metadata=DocumentMetadata(
                        source_file=str(path.resolve()),
                        file_type="pdf",
                        section_heading=heading,
                        page_number=page_num,
                    ),
                )
            )

        if not documents:
            logger.error(f"PDFLoader: could not extract any text from {path}.")
        else:
            logger.info(f"PDFLoader: {path.name} → {len(documents)} page(s)")

        return documents

    # ── Extractors ────────────────────────────────────────────────────────────

    @staticmethod
    def _extract_with_pypdf(path: Path) -> list[str]:
        """Extract per-page text using pypdf."""
        try:
            from pypdf import PdfReader

            reader = PdfReader(str(path))
            return [
                page.extract_text() or ""
                for page in reader.pages
            ]
        except Exception as exc:
            logger.warning(f"pypdf failed for {path}: {exc}")
            return []

    @staticmethod
    def _extract_with_pdfminer(raw_bytes: bytes) -> list[str]:
        """Extract per-page text using pdfminer.six as fallback."""
        try:
            import io
            from pdfminer.high_level import extract_pages
            from pdfminer.layout import LTTextContainer

            pages: list[str] = []
            for page_layout in extract_pages(io.BytesIO(raw_bytes)):
                parts: list[str] = []
                for element in page_layout:
                    if isinstance(element, LTTextContainer):
                        parts.append(element.get_text())
                pages.append("".join(parts))
            return pages
        except Exception as exc:
            logger.error(f"pdfminer fallback also failed: {exc}")
            return []
