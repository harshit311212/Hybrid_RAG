"""
Shared pytest fixtures and configuration.

The conftest establishes:
- Path helpers for fixture files.
- A ``mock_settings`` fixture with all API keys replaced by safe dummies
  so tests never accidentally make real network calls.
- A ``pdf_fixture`` fixture that generates a minimal test PDF using fpdf2.
- A ``mock_embedder`` fixture that returns deterministic random embeddings
  instead of calling the Gemini API.
- An ``ephemeral_chroma`` fixture backed by ChromaDB's in-process client.
"""

from __future__ import annotations

import numpy as np
import pytest
from pathlib import Path
from unittest.mock import MagicMock

# ── Paths ─────────────────────────────────────────────────────────────────────

FIXTURES_DIR = Path(__file__).parent / "fixtures"


@pytest.fixture(scope="session")
def fixtures_dir() -> Path:
    return FIXTURES_DIR


@pytest.fixture(scope="session")
def sample_md(fixtures_dir: Path) -> Path:
    return fixtures_dir / "sample.md"


@pytest.fixture(scope="session")
def sample_txt(fixtures_dir: Path) -> Path:
    return fixtures_dir / "sample.txt"


@pytest.fixture(scope="session")
def sample_html(fixtures_dir: Path) -> Path:
    return fixtures_dir / "sample.html"


@pytest.fixture(scope="session")
def sample_pdf(fixtures_dir: Path, tmp_path_factory) -> Path:
    """Generate a minimal PDF using fpdf2 for the test session."""
    pdf_path = fixtures_dir / "sample.pdf"

    if pdf_path.exists():
        return pdf_path

    try:
        from fpdf import FPDF

        pdf = FPDF()
        pdf.set_auto_page_break(auto=True, margin=15)

        # Page 1
        pdf.add_page()
        pdf.set_font("Helvetica", "B", size=16)
        pdf.cell(0, 10, "DEPLOYMENT GUIDE", ln=True)
        pdf.set_font("Helvetica", size=12)
        pdf.multi_cell(
            0, 8,
            "This guide describes how to deploy the platform services to production. "
            "Follow each step carefully to ensure a smooth deployment."
        )

        # Page 2
        pdf.add_page()
        pdf.set_font("Helvetica", "B", size=14)
        pdf.cell(0, 10, "PRE-DEPLOYMENT CHECKLIST", ln=True)
        pdf.set_font("Helvetica", size=12)
        pdf.multi_cell(
            0, 8,
            "Before starting the deployment, verify the following: all tests pass, "
            "database migrations are ready, environment variables are configured, "
            "and the on-call engineer has been notified."
        )

        pdf.output(str(pdf_path))
        return pdf_path

    except ImportError:
        pytest.skip("fpdf2 not installed — skipping PDF tests")


# ── Settings ──────────────────────────────────────────────────────────────────

@pytest.fixture
def mock_settings(tmp_path):
    """
    Settings object with safe dummy values and temp data directories.
    Does NOT call the Gemini or DeepSeek APIs.
    """
    from config.settings import Settings

    return Settings(
        DEEPSEEK_API_KEY="test-dummy-key",
        GEMINI_API_KEY="test-dummy-key",
        COHERE_API_KEY="",
        JINA_API_KEY="",
        EMBEDDING_PROVIDER="local",
        EMBEDDING_MODEL="BAAI/bge-m3",
        EMBEDDING_BATCH_SIZE=10,
        CHROMA_HOST="localhost",
        CHROMA_PORT=8000,
        CHROMA_COLLECTION="test_collection",
        CHROMA_USE_SERVER=False,        # Use ephemeral client in tests
        CHUNKING_STRATEGY="recursive",
        CHUNK_SIZE=256,
        CHUNK_OVERLAP=32,
        SEMANTIC_SIMILARITY_THRESHOLD=0.85,
        DEDUP_ENABLED=True,
        DEDUP_THRESHOLD=0.95,
        DEDUP_FAISS_THRESHOLD=10_000,
        DATA_RAW_DIR=tmp_path / "raw",
        DATA_PROCESSED_DIR=tmp_path / "processed",
        DATA_INDEXES_DIR=tmp_path / "indexes",
    )


# ── Embedder ──────────────────────────────────────────────────────────────────

@pytest.fixture
def mock_embedder():
    """
    A mock embedder (implementing BaseEmbedder interface) that returns
    deterministic random embeddings without making any API calls or loading
    any models.
    """
    from src.indexing.embedder import BaseEmbedder

    embedder = MagicMock(spec=BaseEmbedder)

    def _fake_embed_batch(texts, show_progress=False):
        rng = np.random.default_rng(seed=42)
        vecs = rng.standard_normal((len(texts), 768)).astype(np.float32)
        # Normalise to unit vectors (matches Gemini output).
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        return vecs / norms

    def _fake_embed_query(text):
        rng = np.random.default_rng(seed=0)
        v = rng.standard_normal(768).astype(np.float32)
        return v / np.linalg.norm(v)

    embedder.embed_batch.side_effect = _fake_embed_batch
    embedder.embed_query.side_effect = _fake_embed_query
    return embedder


# ── ChromaDB ──────────────────────────────────────────────────────────────────

@pytest.fixture
def ephemeral_chroma(mock_settings):
    """
    A ChromaIndexStore backed by an in-process ephemeral ChromaDB client.
    Isolated per test — no data persists between tests.
    """
    from src.indexing.chroma_store import ChromaIndexStore

    store = ChromaIndexStore(mock_settings)
    store.connect()
    return store
