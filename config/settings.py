"""
Centralised configuration for the Hybrid RAG Pipeline.

All settings are read from environment variables or a `.env` file.
Pydantic-Settings validates types and raises descriptive errors on startup
if required variables are missing.
"""

from __future__ import annotations

from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── API Keys (all optional depending on provider choice) ────────────────────
    API_KEY: str = Field(
        "", description="Optional authentication key for the FastAPI endpoints"
    )
    DEEPSEEK_API_KEY: str = Field(
        "", description="DeepSeek cloud API key (Phase 2+ generation)"
    )
    GEMINI_API_KEY: str = Field(
        "", description="Google Gemini API key (free via AI Studio — needed when EMBEDDING_PROVIDER=gemini)"
    )
    COHERE_API_KEY: str = Field(
        "", description="Cohere API key (free tier — needed when RERANKER_PROVIDER=cohere)"
    )
    JINA_API_KEY: str = Field(
        "", description="Jina AI API key (free tier — needed when RERANKER_PROVIDER=jina)"
    )

    # ── Embedding ─────────────────────────────────────────────────────────────
    EMBEDDING_PROVIDER: str = Field(
        "local",
        description="Embedding backend: 'local' (BGE-M3, no API key) | 'gemini' (free Google AI Studio)",
    )
    EMBEDDING_MODEL: str = Field(
        "BAAI/bge-m3",
        description="Model identifier. For local: 'BAAI/bge-m3'. For gemini: 'gemini-embedding-exp-03-07'.",
    )
    EMBEDDING_BATCH_SIZE: int = Field(
        50,
        ge=1,
        le=250,
        description="Number of texts per embedding API call",
    )

    # ── ChromaDB ──────────────────────────────────────────────────────────────
    CHROMA_HOST: str = Field("chromadb", description="ChromaDB server hostname")
    CHROMA_PORT: int = Field(8000, ge=1, le=65535)
    CHROMA_COLLECTION: str = Field(
        "hybrid_rag_docs", description="ChromaDB collection name"
    )
    CHROMA_USE_SERVER: bool = Field(
        True,
        description="True → HttpClient (Docker); False → EphemeralClient (local dev / tests)",
    )

    # ── Chunking ──────────────────────────────────────────────────────────────
    CHUNKING_STRATEGY: str = Field(
        "recursive",
        description="Chunking strategy: fixed | recursive | semantic",
    )
    CHUNK_SIZE: int = Field(512, ge=64, le=8192, description="Target chunk size in characters")
    CHUNK_OVERLAP: int = Field(64, ge=0, description="Overlap in characters between consecutive chunks")
    SEMANTIC_SIMILARITY_THRESHOLD: float = Field(
        0.85,
        ge=0.0,
        le=1.0,
        description="Cosine similarity threshold for semantic boundary detection",
    )

    # ── Deduplication ─────────────────────────────────────────────────────────
    DEDUP_ENABLED: bool = Field(True, description="Enable near-duplicate detection before insertion")
    DEDUP_THRESHOLD: float = Field(
        0.95,
        ge=0.0,
        le=1.0,
        description="Cosine similarity above which a chunk is considered a near-duplicate",
    )
    DEDUP_FAISS_THRESHOLD: int = Field(
        10_000,
        ge=1000,
        description="Switch from NumPy scan to FAISS ANN when collection exceeds this size",
    )

    # ── Storage ───────────────────────────────────────────────────────────────
    DATA_RAW_DIR: Path = Field(Path("data/raw"), description="Raw uploaded files")
    DATA_PROCESSED_DIR: Path = Field(
        Path("data/processed"), description="Normalised plaintext + metadata JSON"
    )
    DATA_INDEXES_DIR: Path = Field(
        Path("data/indexes"), description="BM25 pickle files and other on-disk indexes"
    )

    # ── Retrieval (Phase 2) ───────────────────────────────────────────────────
    RETRIEVAL_TOP_K_DENSE: int = Field(
        10, ge=1, description="Top-k chunks fetched from ChromaDB (dense)"
    )
    RETRIEVAL_TOP_K_SPARSE: int = Field(
        10, ge=1, description="Top-k chunks fetched from BM25 (sparse)"
    )

    # ── RRF Fusion (Phase 2) ──────────────────────────────────────────────────
    RRF_K_CONSTANT: int = Field(
        60,
        ge=1,
        description="RRF damping constant k. Standard value is 60; lower → sharper top-rank preference.",
    )
    FUSION_WEIGHT_DENSE: float = Field(
        0.7,
        ge=0.0,
        le=1.0,
        description="Weight applied to dense (vector) rankings in RRF fusion",
    )
    FUSION_WEIGHT_SPARSE: float = Field(
        0.3,
        ge=0.0,
        le=1.0,
        description="Weight applied to sparse (BM25) rankings in RRF fusion",
    )
    RRF_CANDIDATE_LIMIT: int = Field(
        20,
        ge=1,
        description="Maximum candidates passed from fusion to the reranker",
    )

    # ── Reranker (Phase 2) ────────────────────────────────────────────────────
    RERANKER_ENABLED: bool = Field(
        True,
        description="Run reranker after fusion",
    )
    RERANKER_PROVIDER: str = Field(
        "local",
        description="Reranker backend: 'local' (BGE, no API key) | 'cohere' (free tier) | 'jina' (free tier)",
    )
    RERANKER_MODEL: str = Field(
        "BAAI/bge-reranker-v2-m3",
        description="Model identifier. Ignored for API providers (they use the provider default).",
    )
    RERANKER_TOP_K_FINAL: int = Field(
        5, ge=1, description="Number of chunks to return after reranking"
    )

    # ── LLM Generation (Phase 3) ──────────────────────────────────────────────
    LLM_PROVIDER: str = Field(
        "deepseek",
        description="LLM backend for generation: 'deepseek' | 'gemini'",
    )
    LLM_MODEL: str = Field(
        "deepseek-chat",
        description="Generation model. deepseek: 'deepseek-chat'. gemini: 'gemini-2.0-flash'.",
    )
    LLM_TEMPERATURE: float = Field(
        0.1,
        ge=0.0,
        le=2.0,
        description="Sampling temperature (low values → more factual / deterministic)",
    )
    LLM_MAX_TOKENS: int = Field(
        1024,
        ge=64,
        description="Maximum tokens in the generated answer",
    )

    # ── Citation Judge (Phase 3) ───────────────────────────────────────────────
    # Uses a SEPARATE, faster model to verify each citation claim.
    # Defaults to Gemini Flash — free, fast, and excellent at binary verdicts.
    JUDGE_ENABLED: bool = Field(
        True,
        description="Run LLM-as-judge citation verification after generation",
    )
    JUDGE_PROVIDER: str = Field(
        "gemini",
        description="Judge LLM backend: 'deepseek' | 'gemini'",
    )
    JUDGE_MODEL: str = Field(
        "gemini-2.0-flash",
        description="Judge model identifier (should be fast/cheap; used for binary verdicts)",
    )

    # ── Confidence Scoring (Phase 3) ──────────────────────────────────────────
    CONFIDENCE_RETRIEVAL_THRESHOLD: float = Field(
        0.25,
        ge=0.0,
        le=1.0,
        description=(
            "Minimum retrieval confidence to attempt generation. "
            "Below this → return structured 'I don't know' response."
        ),
    )
    CONFIDENCE_RETRIEVAL_WEIGHT: float = Field(
        0.4, ge=0.0, le=1.0, description="Weight for retrieval sub-score"
    )
    CONFIDENCE_CITATION_WEIGHT: float = Field(
        0.4, ge=0.0, le=1.0, description="Weight for citation coverage sub-score"
    )
    CONFIDENCE_COMPLETENESS_WEIGHT: float = Field(
        0.2, ge=0.0, le=1.0, description="Weight for answer completeness sub-score"
    )

    @property
    def BM25_INDEX_PATH(self) -> Path:
        """Derived path — always consistent with DATA_INDEXES_DIR."""
        return self.DATA_INDEXES_DIR / "bm25.pkl"

    # ── Validators ────────────────────────────────────────────────────────────
    @field_validator("CHUNKING_STRATEGY")
    @classmethod
    def validate_strategy(cls, v: str) -> str:
        allowed = {"fixed", "recursive", "semantic"}
        if v not in allowed:
            raise ValueError(f"CHUNKING_STRATEGY must be one of {allowed}, got '{v}'")
        return v

    @field_validator("CHUNK_OVERLAP")
    @classmethod
    def overlap_less_than_size(cls, v: int, info) -> int:
        chunk_size = info.data.get("CHUNK_SIZE", 512)
        if v >= chunk_size:
            raise ValueError(
                f"CHUNK_OVERLAP ({v}) must be less than CHUNK_SIZE ({chunk_size})"
            )
        return v

    # ── Helpers ───────────────────────────────────────────────────────────────
    def ensure_dirs(self) -> None:
        """Create all data directories if they don't already exist."""
        for d in (self.DATA_RAW_DIR, self.DATA_PROCESSED_DIR, self.DATA_INDEXES_DIR):
            d.mkdir(parents=True, exist_ok=True)


# Module-level singleton — imported throughout the project
settings = Settings()
