"""
Plain-text loader.

Reads UTF-8 text files and applies a heuristic section detector.  Sections
are delimited by lines that:
  - are ALL CAPS (and not empty),
  - end with a colon (``:``) and are short enough to be a label, or
  - are preceded and followed by blank lines and are under 80 characters.

If no structure is detected, the whole file is returned as a single document.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

from loguru import logger

from src.ingestion.loaders.base import BaseLoader, DocumentMetadata, RawDocument

# A line is treated as a heading if it matches any of these patterns.
_HEADING_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"^[A-Z][A-Z0-9 \-_]{3,}$"),          # ALL CAPS
    re.compile(r"^.{1,80}:$"),                         # Short line ending with colon
    re.compile(r"^={3,}$|^-{3,}$"),                   # RST-style underlines
]


def _is_heading_line(line: str) -> bool:
    stripped = line.strip()
    if not stripped or len(stripped) > 120:
        return False
    return any(p.match(stripped) for p in _HEADING_PATTERNS)


class TextLoader(BaseLoader):
    """Load a plain-text file, splitting on heuristically detected headings."""

    def load(self, path: Path) -> list[RawDocument]:
        raw_text = path.read_text(encoding="utf-8", errors="replace")
        lines = raw_text.splitlines()

        sections = self._split_sections(lines)
        documents: list[RawDocument] = []

        for heading, body in sections:
            cleaned = self._clean(body)
            if not cleaned:
                continue
            documents.append(
                RawDocument(
                    content=cleaned,
                    raw_text=raw_text,
                    metadata=DocumentMetadata(
                        source_file=str(path.resolve()),
                        file_type="text",
                        section_heading=heading,
                    ),
                )
            )

        if not documents:
            # Fallback: whole file as one document.
            logger.warning(f"No sections found in {path}; loading as single document.")
            documents.append(
                RawDocument(
                    content=self._clean(raw_text),
                    raw_text=raw_text,
                    metadata=DocumentMetadata(
                        source_file=str(path.resolve()),
                        file_type="text",
                    ),
                )
            )

        logger.info(f"TextLoader: {path.name} → {len(documents)} section(s)")
        return documents

    # ── Private helpers ───────────────────────────────────────────────────────

    def _split_sections(
        self, lines: list[str]
    ) -> list[tuple[Optional[str], str]]:
        """
        Walk lines and split into (heading, body) pairs.

        RST underline lines (===, ---) are consumed and attributed to the
        preceding title line.
        """
        sections: list[tuple[Optional[str], str]] = []
        current_heading: Optional[str] = None
        current_parts: list[str] = []
        i = 0

        while i < len(lines):
            line = lines[i]

            # Check for RST underline pattern (next line is ===/---).
            if (
                i + 1 < len(lines)
                and line.strip()
                and re.match(r"^[=\-]{3,}$", lines[i + 1].strip())
            ):
                # Flush current section.
                if current_parts:
                    sections.append((current_heading, "\n".join(current_parts)))
                current_heading = line.strip()
                current_parts = []
                i += 2  # skip underline
                continue

            if _is_heading_line(line):
                if current_parts:
                    sections.append((current_heading, "\n".join(current_parts)))
                current_heading = line.strip().rstrip(":")
                current_parts = []
            else:
                current_parts.append(line)

            i += 1

        if current_parts:
            sections.append((current_heading, "\n".join(current_parts)))

        # If only one section with no heading, return it unsplit.
        return sections
