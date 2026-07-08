"""
Markdown loader.

Parses a ``.md`` file by converting it to HTML (via the ``markdown`` library),
then walking the DOM to split on heading boundaries.  Each top-level or
sub-section becomes its own ``RawDocument`` with the heading captured in
metadata.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import markdown as md_lib
from bs4 import BeautifulSoup, Tag
from loguru import logger

from src.ingestion.loaders.base import BaseLoader, DocumentMetadata, RawDocument


class MarkdownLoader(BaseLoader):
    """Load and section-split a Markdown file."""

    # Heading tags we recognise as section delimiters, ordered by precedence.
    _HEADING_TAGS: tuple[str, ...] = ("h1", "h2", "h3", "h4", "h5", "h6")

    def load(self, path: Path) -> list[RawDocument]:
        raw_text = path.read_text(encoding="utf-8", errors="replace")

        # Convert markdown → HTML so we can walk a structured DOM.
        html = md_lib.markdown(
            raw_text,
            extensions=["tables", "fenced_code", "toc"],
        )
        soup = BeautifulSoup(html, "lxml")

        sections = self._extract_sections(soup)
        documents: list[RawDocument] = []

        for heading, body_text in sections:
            cleaned = self._clean(body_text)
            if not cleaned:
                continue
            documents.append(
                RawDocument(
                    content=cleaned,
                    raw_text=raw_text,
                    metadata=DocumentMetadata(
                        source_file=str(path.resolve()),
                        file_type="markdown",
                        section_heading=heading,
                    ),
                )
            )

        if not documents:
            # Fallback: treat the whole file as a single document.
            logger.warning(f"No sections found in {path}; loading as single document.")
            documents.append(
                RawDocument(
                    content=self._clean(soup.get_text(separator="\n")),
                    raw_text=raw_text,
                    metadata=DocumentMetadata(
                        source_file=str(path.resolve()),
                        file_type="markdown",
                    ),
                )
            )

        logger.info(f"MarkdownLoader: {path.name} → {len(documents)} section(s)")
        return documents

    # ── Private helpers ───────────────────────────────────────────────────────

    def _extract_sections(
        self, soup: BeautifulSoup
    ) -> list[tuple[Optional[str], str]]:
        """
        Walk the flat DOM child list and group content by heading boundaries.

        Returns a list of (heading_text | None, body_text) tuples.
        """
        sections: list[tuple[Optional[str], str]] = []
        current_heading: Optional[str] = None
        current_parts: list[str] = []

        for element in soup.body.children if soup.body else soup.children:
            if not isinstance(element, Tag):
                continue

            if element.name in self._HEADING_TAGS:
                # Flush previous section.
                if current_parts:
                    sections.append((current_heading, "\n".join(current_parts)))
                current_heading = element.get_text(strip=True)
                current_parts = []
            else:
                text = element.get_text(separator=" ", strip=True)
                if text:
                    current_parts.append(text)

        # Flush the last section.
        if current_parts:
            sections.append((current_heading, "\n".join(current_parts)))

        return sections
