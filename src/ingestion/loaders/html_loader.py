"""
HTML loader.

Uses BeautifulSoup (lxml backend) to:
1. Strip boilerplate tags: <nav>, <footer>, <header>, <aside>, <script>, <style>.
2. Walk the remaining DOM, splitting on <h1>–<h6> boundaries.
3. Return one ``RawDocument`` per section, with the heading captured in metadata.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from bs4 import BeautifulSoup, NavigableString, Tag
from loguru import logger

from src.ingestion.loaders.base import BaseLoader, DocumentMetadata, RawDocument

# Tags stripped before text extraction (boilerplate / non-content).
_STRIP_TAGS: set[str] = {
    "nav", "footer", "header", "aside",
    "script", "style", "noscript",
    "form", "button", "select", "option",
    "meta", "link", "head",
}

_HEADING_TAGS: tuple[str, ...] = ("h1", "h2", "h3", "h4", "h5", "h6")


class HTMLLoader(BaseLoader):
    """Load an HTML file, splitting on heading boundaries after boilerplate removal."""

    def load(self, path: Path) -> list[RawDocument]:
        raw_text = path.read_text(encoding="utf-8", errors="replace")
        soup = BeautifulSoup(raw_text, "lxml")

        # Remove boilerplate elements in-place.
        for tag_name in _STRIP_TAGS:
            for tag in soup.find_all(tag_name):
                tag.decompose()

        # Work from <body> if present, otherwise the whole document.
        root = soup.body or soup

        sections = self._extract_sections(root)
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
                        file_type="html",
                        section_heading=heading,
                    ),
                )
            )

        if not documents:
            logger.warning(f"No sections found in {path}; loading as single document.")
            documents.append(
                RawDocument(
                    content=self._clean(root.get_text(separator="\n")),
                    raw_text=raw_text,
                    metadata=DocumentMetadata(
                        source_file=str(path.resolve()),
                        file_type="html",
                    ),
                )
            )

        logger.info(f"HTMLLoader: {path.name} → {len(documents)} section(s)")
        return documents

    # ── Private helpers ───────────────────────────────────────────────────────

    def _extract_sections(
        self, root: Tag
    ) -> list[tuple[Optional[str], str]]:
        """
        Walk the DOM depth-first and group text content by heading boundaries.

        Strategy: collect text nodes between heading elements.
        """
        sections: list[tuple[Optional[str], str]] = []
        current_heading: Optional[str] = None
        current_parts: list[str] = []

        def _flush() -> None:
            if current_parts:
                sections.append((current_heading, " ".join(current_parts)))

        def _walk(node: Tag) -> None:
            nonlocal current_heading, current_parts

            for child in node.children:
                if isinstance(child, NavigableString):
                    text = str(child).strip()
                    if text:
                        current_parts.append(text)
                elif isinstance(child, Tag):
                    if child.name in _HEADING_TAGS:
                        _flush()
                        sections.append((current_heading, " ".join(current_parts)))
                        # Only clear after flush
                        current_heading = child.get_text(strip=True)
                        current_parts = []
                    else:
                        _walk(child)

        _walk(root)
        _flush()

        # Remove empty entries produced by the initial flush call.
        return [(h, b) for h, b in sections if b.strip()]
