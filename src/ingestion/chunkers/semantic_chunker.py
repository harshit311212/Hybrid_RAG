"""
Semantic chunker (Strategy: ``semantic``).

Splits documents at *topic boundaries* detected by a drop in embedding
similarity between consecutive text units.

Algorithm
---------
1. Split the document into small candidate units (sentences / short paragraphs)
   using ``RecursiveCharacterTextSplitter`` at a fine granularity (≈ 100 chars).
2. Embed every candidate unit (uses the injected ``BGEEmbedder``).
3. Compute cosine similarity between every consecutive pair of embeddings.
4. Identify *breakpoints*: positions where similarity drops below
   ``SEMANTIC_SIMILARITY_THRESHOLD``.
5. Merge consecutive candidate units between breakpoints into final chunks,
   respecting ``CHUNK_SIZE`` to avoid excessively long chunks.

The injected embedder is the same singleton used for indexing, so no
additional model loading occurs.
"""

from __future__ import annotations

import numpy as np
from langchain_text_splitters import RecursiveCharacterTextSplitter
from loguru import logger
from tqdm import tqdm

from config.settings import Settings
from src.ingestion.chunkers.base import BaseChunker, Chunk
from src.ingestion.loaders.base import RawDocument

# Fine-grained splitting for candidate units.
_CANDIDATE_SEPARATORS = ["\n\n", "\n", ". ", "! ", "? ", " ", ""]
_CANDIDATE_SIZE = 150   # characters per candidate unit
_CANDIDATE_OVERLAP = 0  # no overlap for boundary detection


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity between two 1-D arrays."""
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)


class SemanticChunker(BaseChunker):
    """Embedding-based chunker that splits on topic boundary drops."""

    STRATEGY = "semantic"

    def __init__(self, settings: Settings, embedder) -> None:  # type: ignore[annotation]
        """
        Parameters
        ----------
        settings:
            Pipeline settings (reads SEMANTIC_SIMILARITY_THRESHOLD, CHUNK_SIZE).
        embedder:
            An instance of ``BGEEmbedder`` (injected to avoid circular imports).
        """
        self._threshold = settings.SEMANTIC_SIMILARITY_THRESHOLD
        self._max_chunk_size = settings.CHUNK_SIZE
        self._embedder = embedder
        self._splitter = RecursiveCharacterTextSplitter(
            separators=_CANDIDATE_SEPARATORS,
            chunk_size=_CANDIDATE_SIZE,
            chunk_overlap=_CANDIDATE_OVERLAP,
            length_function=len,
        )

    def chunk(self, document: RawDocument) -> list[Chunk]:
        # Step 1: Fine-grained candidate units.
        candidates = [c for c in self._splitter.split_text(document.content) if c.strip()]

        if len(candidates) <= 1:
            # Too short to split semantically; return as-is.
            if candidates:
                return [self._make_chunk(candidates[0], document, 0, self.STRATEGY)]
            return []

        # Step 2: Embed all candidates.
        logger.debug(
            f"SemanticChunker: embedding {len(candidates)} candidate units "
            f"for {document.metadata.source_file!r}"
        )
        embeddings = self._embedder.embed_batch(candidates)

        # Step 3: Compute consecutive cosine similarities.
        similarities = [
            _cosine_sim(embeddings[i], embeddings[i + 1])
            for i in range(len(embeddings) - 1)
        ]

        # Step 4: Identify breakpoints (similarity < threshold).
        breakpoints: set[int] = set()
        for i, sim in enumerate(similarities):
            if sim < self._threshold:
                breakpoints.add(i + 1)  # split BEFORE index i+1

        # Step 5: Merge candidate units between breakpoints, respecting CHUNK_SIZE.
        chunks: list[Chunk] = []
        chunk_idx = 0
        group_start = 0

        split_points = sorted(breakpoints) + [len(candidates)]

        for split_at in split_points:
            group = candidates[group_start:split_at]
            merged = " ".join(group)

            # If merged group exceeds max chunk size, subdivide further.
            if len(merged) > self._max_chunk_size:
                sub_texts = self._hard_split(merged)
            else:
                sub_texts = [merged]

            for sub in sub_texts:
                if sub.strip():
                    chunks.append(self._make_chunk(sub, document, chunk_idx, self.STRATEGY))
                    chunk_idx += 1

            group_start = split_at

        logger.debug(
            f"SemanticChunker: {document.metadata.source_file!r} "
            f"({document.metadata.section_heading or 'no heading'}) "
            f"→ {len(chunks)} semantic chunk(s) "
            f"(from {len(candidates)} candidates, "
            f"{len(breakpoints)} breakpoint(s))"
        )
        return chunks

    # ── Private helpers ───────────────────────────────────────────────────────

    def _hard_split(self, text: str) -> list[str]:
        """
        Subdivide a group that exceeds ``_max_chunk_size`` using the same
        separator hierarchy used by the fixed chunker.
        """
        from langchain_text_splitters import RecursiveCharacterTextSplitter

        splitter = RecursiveCharacterTextSplitter(
            separators=_CANDIDATE_SEPARATORS,
            chunk_size=self._max_chunk_size,
            chunk_overlap=0,
            length_function=len,
        )
        return splitter.split_text(text)
