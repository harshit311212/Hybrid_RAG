"""
Chunker factory.

Returns the correct chunker instance for a given strategy string.
The semantic chunker requires a ``BGEEmbedder`` to be passed in; all
other strategies have no external dependencies.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

from config.settings import Settings, settings as default_settings
from src.ingestion.chunkers.base import BaseChunker
from src.ingestion.chunkers.fixed_chunker import FixedChunker
from src.ingestion.chunkers.recursive_chunker import RecursiveChunker

if TYPE_CHECKING:
    from src.indexing.embedder import BGEEmbedder


class ChunkerFactory:
    """Static factory — no instantiation required."""

    @staticmethod
    def get(
        strategy: Optional[str] = None,
        settings: Settings = default_settings,
        embedder: Optional["BGEEmbedder"] = None,
    ) -> BaseChunker:
        """
        Return a configured chunker for ``strategy``.

        Parameters
        ----------
        strategy:
            One of ``"fixed"``, ``"recursive"``, ``"semantic"``.
            Defaults to ``settings.CHUNKING_STRATEGY`` when ``None``.
        settings:
            Pipeline settings (passed to the chunker constructor).
        embedder:
            Required only when ``strategy == "semantic"``.

        Raises
        ------
        ValueError
            If ``strategy`` is unknown or ``embedder`` is missing for semantic.
        """
        resolved = strategy or settings.CHUNKING_STRATEGY

        if resolved == "fixed":
            return FixedChunker(settings)

        if resolved == "recursive":
            return RecursiveChunker(settings)

        if resolved == "semantic":
            if embedder is None:
                raise ValueError(
                    "SemanticChunker requires an embedder instance. "
                    "Pass embedder=BGEEmbedder(settings) to ChunkerFactory.get()."
                )
                
            from src.ingestion.chunkers.semantic_chunker import SemanticChunker
            return SemanticChunker(settings, embedder)

        raise ValueError(
            f"Unknown chunking strategy: {resolved!r}. "
            "Valid options: 'fixed', 'recursive', 'semantic'."
        )
