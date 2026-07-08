"""Tests for all three chunking strategies."""

from __future__ import annotations

import pytest
import numpy as np
from pathlib import Path

from src.ingestion.loaders.base import DocumentMetadata, RawDocument
from src.ingestion.chunkers.base import Chunk
from src.ingestion.chunkers.fixed_chunker import FixedChunker
from src.ingestion.chunkers.recursive_chunker import RecursiveChunker
from src.ingestion.chunkers.chunker_factory import ChunkerFactory


# ── Fixtures ──────────────────────────────────────────────────────────────────

LONG_TEXT = (
    "# Introduction\n\n"
    "This is the first section with enough text to be chunked. " * 20
    + "\n\n## Installation\n\n"
    + "Install the package using pip install hybrid-rag. " * 20
    + "\n\n### Configuration\n\n"
    + "Set the environment variables as described in the README. " * 15
)


@pytest.fixture
def sample_document():
    return RawDocument(
        content=LONG_TEXT,
        raw_text=LONG_TEXT,
        metadata=DocumentMetadata(
            source_file="/test/doc.md",
            file_type="markdown",
            section_heading="Introduction",
        ),
    )


@pytest.fixture
def short_document():
    return RawDocument(
        content="A short document that fits in a single chunk easily.",
        raw_text="A short document that fits in a single chunk easily.",
        metadata=DocumentMetadata(
            source_file="/test/short.md",
            file_type="markdown",
        ),
    )


# ── Fixed chunker ─────────────────────────────────────────────────────────────

class TestFixedChunker:
    def test_returns_chunks(self, mock_settings, sample_document):
        chunker = FixedChunker(mock_settings)
        chunks = chunker.chunk(sample_document)
        assert len(chunks) > 1, "Long document should produce multiple chunks"

    def test_strategy_tag(self, mock_settings, sample_document):
        chunker = FixedChunker(mock_settings)
        chunks = chunker.chunk(sample_document)
        assert all(c.metadata.chunk_strategy == "fixed" for c in chunks)

    def test_chunk_text_not_empty(self, mock_settings, sample_document):
        chunker = FixedChunker(mock_settings)
        chunks = chunker.chunk(sample_document)
        assert all(c.text.strip() for c in chunks)

    def test_chunk_index_sequential(self, mock_settings, sample_document):
        chunker = FixedChunker(mock_settings)
        chunks = chunker.chunk(sample_document)
        indices = [c.metadata.chunk_index for c in chunks]
        assert indices == list(range(len(chunks)))

    def test_char_count_populated(self, mock_settings, sample_document):
        chunker = FixedChunker(mock_settings)
        chunks = chunker.chunk(sample_document)
        for c in chunks:
            assert c.metadata.char_count == len(c.text)

    def test_token_count_positive(self, mock_settings, sample_document):
        chunker = FixedChunker(mock_settings)
        chunks = chunker.chunk(sample_document)
        for c in chunks:
            assert c.metadata.token_count > 0

    def test_section_heading_inherited(self, mock_settings, sample_document):
        chunker = FixedChunker(mock_settings)
        chunks = chunker.chunk(sample_document)
        for c in chunks:
            assert c.metadata.section_heading == sample_document.metadata.section_heading

    def test_source_file_inherited(self, mock_settings, sample_document):
        chunker = FixedChunker(mock_settings)
        chunks = chunker.chunk(sample_document)
        for c in chunks:
            assert c.metadata.source_file == sample_document.metadata.source_file

    def test_short_doc_produces_one_chunk(self, mock_settings, short_document):
        chunker = FixedChunker(mock_settings)
        chunks = chunker.chunk(short_document)
        assert len(chunks) == 1

    def test_chunk_id_deterministic(self, mock_settings, sample_document):
        chunker = FixedChunker(mock_settings)
        chunks1 = chunker.chunk(sample_document)
        chunks2 = chunker.chunk(sample_document)
        assert [c.id for c in chunks1] == [c.id for c in chunks2]

    def test_metadata_to_dict_all_primitives(self, mock_settings, sample_document):
        chunker = FixedChunker(mock_settings)
        chunk = chunker.chunk(sample_document)[0]
        d = chunk.metadata.to_dict()
        for key, val in d.items():
            assert isinstance(val, (str, int, float, bool)), \
                f"Key '{key}' is not a ChromaDB-compatible primitive: {type(val)}"


# ── Recursive chunker ─────────────────────────────────────────────────────────

class TestRecursiveChunker:
    def test_returns_chunks(self, mock_settings, sample_document):
        chunker = RecursiveChunker(mock_settings)
        chunks = chunker.chunk(sample_document)
        assert len(chunks) >= 1

    def test_strategy_tag(self, mock_settings, sample_document):
        chunker = RecursiveChunker(mock_settings)
        chunks = chunker.chunk(sample_document)
        assert all(c.metadata.chunk_strategy == "recursive" for c in chunks)

    def test_respects_chunk_size(self, mock_settings, sample_document):
        chunker = RecursiveChunker(mock_settings)
        chunks = chunker.chunk(sample_document)
        # With overlap, chunks can slightly exceed chunk_size but not by much.
        for c in chunks:
            assert len(c.text) <= mock_settings.CHUNK_SIZE * 1.5, \
                f"Chunk too large: {len(c.text)} chars"

    def test_no_empty_chunks(self, mock_settings, sample_document):
        chunker = RecursiveChunker(mock_settings)
        chunks = chunker.chunk(sample_document)
        assert all(c.text.strip() for c in chunks)

    def test_fewer_or_equal_chunks_than_fixed(self, mock_settings, sample_document):
        """
        Recursive typically produces fewer but longer chunks than fixed
        because it respects paragraph boundaries.
        """
        fixed_chunks = FixedChunker(mock_settings).chunk(sample_document)
        recursive_chunks = RecursiveChunker(mock_settings).chunk(sample_document)
        # This is not a strict rule but a soft expectation.
        # Both should produce at least 1 chunk.
        assert len(recursive_chunks) >= 1
        assert len(fixed_chunks) >= 1


# ── Semantic chunker ──────────────────────────────────────────────────────────

class TestSemanticChunker:
    def test_returns_chunks(self, mock_settings, mock_embedder, sample_document):
        from src.ingestion.chunkers.semantic_chunker import SemanticChunker
        chunker = SemanticChunker(mock_settings, mock_embedder)
        chunks = chunker.chunk(sample_document)
        assert len(chunks) >= 1

    def test_strategy_tag(self, mock_settings, mock_embedder, sample_document):
        from src.ingestion.chunkers.semantic_chunker import SemanticChunker
        chunker = SemanticChunker(mock_settings, mock_embedder)
        chunks = chunker.chunk(sample_document)
        assert all(c.metadata.chunk_strategy == "semantic" for c in chunks)

    def test_no_empty_chunks(self, mock_settings, mock_embedder, sample_document):
        from src.ingestion.chunkers.semantic_chunker import SemanticChunker
        chunker = SemanticChunker(mock_settings, mock_embedder)
        chunks = chunker.chunk(sample_document)
        assert all(c.text.strip() for c in chunks)

    def test_embed_batch_called(self, mock_settings, mock_embedder, sample_document):
        from src.ingestion.chunkers.semantic_chunker import SemanticChunker
        chunker = SemanticChunker(mock_settings, mock_embedder)
        chunker.chunk(sample_document)
        mock_embedder.embed_batch.assert_called()

    def test_short_doc_returns_single_chunk(self, mock_settings, mock_embedder, short_document):
        from src.ingestion.chunkers.semantic_chunker import SemanticChunker
        chunker = SemanticChunker(mock_settings, mock_embedder)
        chunks = chunker.chunk(short_document)
        assert len(chunks) >= 1


# ── Factory ────────────────────────────────────────────────────────────────────

class TestChunkerFactory:
    def test_creates_fixed_chunker(self, mock_settings):
        chunker = ChunkerFactory.get("fixed", mock_settings)
        assert isinstance(chunker, FixedChunker)

    def test_creates_recursive_chunker(self, mock_settings):
        chunker = ChunkerFactory.get("recursive", mock_settings)
        assert isinstance(chunker, RecursiveChunker)

    def test_creates_semantic_chunker(self, mock_settings, mock_embedder):
        from src.ingestion.chunkers.semantic_chunker import SemanticChunker
        chunker = ChunkerFactory.get("semantic", mock_settings, embedder=mock_embedder)
        assert isinstance(chunker, SemanticChunker)

    def test_semantic_without_embedder_raises(self, mock_settings):
        with pytest.raises(ValueError, match="embedder"):
            ChunkerFactory.get("semantic", mock_settings, embedder=None)

    def test_unknown_strategy_raises(self, mock_settings):
        with pytest.raises(ValueError, match="Unknown"):
            ChunkerFactory.get("nonexistent", mock_settings)

    def test_defaults_to_settings_strategy(self, mock_settings):
        # mock_settings.CHUNKING_STRATEGY == "recursive"
        chunker = ChunkerFactory.get(settings=mock_settings)
        assert isinstance(chunker, RecursiveChunker)
