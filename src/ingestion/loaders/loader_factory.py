"""
Loader factory.

Dispatches to the correct format-specific loader based on file extension.
Raises ``UnsupportedFormatError`` for unrecognised extensions.
"""

from __future__ import annotations

from pathlib import Path

from src.ingestion.loaders.base import BaseLoader, UnsupportedFormatError
from src.ingestion.loaders.html_loader import HTMLLoader
from src.ingestion.loaders.markdown_loader import MarkdownLoader
from src.ingestion.loaders.pdf_loader import PDFLoader
from src.ingestion.loaders.text_loader import TextLoader

# Maps lowercase file extensions (including the dot) to loader classes.
_EXTENSION_MAP: dict[str, type[BaseLoader]] = {
    ".md": MarkdownLoader,
    ".markdown": MarkdownLoader,
    ".txt": TextLoader,
    ".text": TextLoader,
    ".rst": TextLoader,      # RST treated as structured text
    ".html": HTMLLoader,
    ".htm": HTMLLoader,
    ".xhtml": HTMLLoader,
    ".pdf": PDFLoader,
}


class LoaderFactory:
    """Static factory — no instantiation needed."""

    @staticmethod
    def get(path: Path) -> BaseLoader:
        """
        Return an instantiated loader appropriate for ``path``'s extension.

        Parameters
        ----------
        path:
            The file whose extension determines the loader.

        Raises
        ------
        UnsupportedFormatError
            If the extension has no registered loader.
        """
        ext = path.suffix.lower()
        loader_cls = _EXTENSION_MAP.get(ext)
        if loader_cls is None:
            supported = sorted(_EXTENSION_MAP.keys())
            raise UnsupportedFormatError(
                f"No loader registered for extension '{ext}'. "
                f"Supported extensions: {supported}"
            )
        return loader_cls()

    @staticmethod
    def supported_extensions() -> list[str]:
        """Return a sorted list of supported file extensions."""
        return sorted(_EXTENSION_MAP.keys())
