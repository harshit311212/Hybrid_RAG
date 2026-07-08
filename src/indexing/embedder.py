"""
Embedding backends.

Supports two providers, switchable via ``Settings.EMBEDDING_PROVIDER``:

``local``  (default)
    ``BAAI/bge-m3`` via ``FlagEmbedding``.  No API key required; runs
    entirely on-device.  Best for air-gapped or cost-zero environments.
    Output dimension: 1024.

``gemini``
    ``gemini-embedding-exp-03-07`` via the Google Generative AI SDK.
    **Free** on Google AI Studio (generous rate limits).  Tops MTEB as of
    2025 and outperforms BGE-M3 on most retrieval benchmarks.
    Requires: ``GEMINI_API_KEY`` in the environment.
    Output dimension: 3072 (or task-adaptive — returned as-is from the API).
    Install: ``pip install google-genai``

To swap providers, set ``EMBEDDING_PROVIDER=gemini`` in ``.env`` (or the
corresponding env var) and add your ``GEMINI_API_KEY``.

Public interface (both backends)
---------------------------------
    embed_batch(texts, show_progress=False) -> np.ndarray  shape (N, D)
    embed_query(text)                       -> np.ndarray  shape (D,)
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod

import numpy as np
from loguru import logger
from tqdm import tqdm

from config.settings import Settings


# ── Abstract base ──────────────────────────────────────────────────────────────

class BaseEmbedder(ABC):
    """Common interface shared by all embedding backends."""

    @abstractmethod
    def embed_batch(self, texts: list[str], show_progress: bool = False) -> np.ndarray:
        """Return (N, D) float32 embeddings for ``texts``."""

    @abstractmethod
    def embed_query(self, text: str) -> np.ndarray:
        """Return (D,) float32 embedding for a single query string."""


# ── Local backend (BGE-M3) ────────────────────────────────────────────────────

class BGEEmbedder(BaseEmbedder):
    """
    Local BAAI/bge-m3 embedder via FlagEmbedding.

    Parameters
    ----------
    settings:
        Reads ``EMBEDDING_MODEL`` and ``EMBEDDING_BATCH_SIZE``.
    """

    def __init__(self, settings: Settings) -> None:
        self._model_name = settings.EMBEDDING_MODEL
        self._batch_size = settings.EMBEDDING_BATCH_SIZE
        self._model = None  # lazy

    def embed_batch(self, texts: list[str], show_progress: bool = False) -> np.ndarray:
        if not texts:
            return np.array([], dtype=np.float32)

        model = self._get_model()
        all_embeddings: list[np.ndarray] = []
        batches = [texts[i: i + self._batch_size] for i in range(0, len(texts), self._batch_size)]
        iterator = tqdm(batches, desc="Embedding (BGE)", unit="batch") if show_progress else batches

        for batch in iterator:
            out = model.encode(
                batch,
                batch_size=len(batch),
                return_dense=True,
                return_sparse=False,
                return_colbert_vecs=False,
            )
            all_embeddings.append(out["dense_vecs"])

        return np.vstack(all_embeddings).astype(np.float32) if all_embeddings else np.array([], dtype=np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        model = self._get_model()
        out = model.encode(
            [text],
            batch_size=1,
            return_dense=True,
            return_sparse=False,
            return_colbert_vecs=False,
        )
        return np.array(out["dense_vecs"][0], dtype=np.float32)

    def _get_model(self):
        if self._model is None:
            try:
                from FlagEmbedding import BGEM3FlagModel
                logger.info(f"Loading local embedding model: {self._model_name}…")
                self._model = BGEM3FlagModel(self._model_name, use_fp16=True)
                logger.info(f"BGEEmbedder ready (model={self._model_name})")
            except ImportError as exc:
                raise RuntimeError(
                    "FlagEmbedding is required for local embedding. "
                    "Install it with: pip install FlagEmbedding"
                ) from exc
        return self._model


# ── Gemini API backend ────────────────────────────────────────────────────────

_GEMINI_DEFAULT_TASK_DOCUMENT = "RETRIEVAL_DOCUMENT"
_GEMINI_DEFAULT_TASK_QUERY = "RETRIEVAL_QUERY"
_GEMINI_RETRY_DELAYS = (1, 2, 4)       # seconds — exponential back-off


class GeminiEmbedder(BaseEmbedder):
    """
    Google Gemini embedding API via ``google-genai``.

    **Free** via Google AI Studio (no billing required for the preview model).
    Outperforms BGE-M3 on MTEB English and multilingual tracks as of 2025.

    Parameters
    ----------
    settings:
        Reads ``EMBEDDING_MODEL``, ``EMBEDDING_BATCH_SIZE``, and
        ``GEMINI_API_KEY``.
    """

    def __init__(self, settings: Settings) -> None:
        self._model_name = settings.EMBEDDING_MODEL
        self._batch_size = settings.EMBEDDING_BATCH_SIZE
        self._api_key = settings.GEMINI_API_KEY
        self._client = None  # lazy

    def embed_batch(self, texts: list[str], show_progress: bool = False) -> np.ndarray:
        if not texts:
            return np.array([], dtype=np.float32)

        client = self._get_client()
        all_embeddings: list[np.ndarray] = []
        batches = [texts[i: i + self._batch_size] for i in range(0, len(texts), self._batch_size)]
        iterator = tqdm(batches, desc="Embedding (Gemini)", unit="batch") if show_progress else batches

        for batch in iterator:
            vecs = self._embed_with_retry(client, batch, _GEMINI_DEFAULT_TASK_DOCUMENT)
            all_embeddings.append(vecs)

        return np.vstack(all_embeddings).astype(np.float32) if all_embeddings else np.array([], dtype=np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        client = self._get_client()
        vecs = self._embed_with_retry(client, [text], _GEMINI_DEFAULT_TASK_QUERY)
        return vecs[0]

    def _embed_with_retry(
        self,
        client,
        texts: list[str],
        task_type: str,
    ) -> np.ndarray:
        for attempt, delay in enumerate([0] + list(_GEMINI_RETRY_DELAYS)):
            if delay:
                logger.warning(f"Gemini API retry {attempt} in {delay}s…")
                time.sleep(delay)
            try:
                response = client.models.embed_content(
                    model=self._model_name,
                    contents=texts,
                    config={"task_type": task_type},
                )
                vecs = np.array(
                    [e.values for e in response.embeddings],
                    dtype=np.float32,
                )
                return vecs
            except Exception as exc:
                if attempt == len(_GEMINI_RETRY_DELAYS):
                    raise RuntimeError(f"Gemini embedding failed after retries: {exc}") from exc
                logger.warning(f"Gemini embed error (attempt {attempt + 1}): {exc}")

    def _get_client(self):
        if self._client is None:
            try:
                from google import genai
                self._client = genai.Client(api_key=self._api_key)
                logger.info(f"GeminiEmbedder ready (model={self._model_name})")
            except ImportError as exc:
                raise RuntimeError(
                    "google-genai is required for Gemini embedding. "
                    "Install it with: pip install google-genai"
                ) from exc
        return self._client


# ── Factory ───────────────────────────────────────────────────────────────────

def get_embedder(settings: Settings) -> BaseEmbedder:
    """
    Return the appropriate embedder backend based on
    ``settings.EMBEDDING_PROVIDER``.

    Supported values
    ----------------
    ``"local"``  → ``BGEEmbedder`` (BAAI/bge-m3, no API key needed)
    ``"gemini"`` → ``GeminiEmbedder`` (free Google AI Studio API)
    """
    provider = settings.EMBEDDING_PROVIDER.lower()

    if provider == "local":
        return BGEEmbedder(settings)
    if provider == "gemini":
        return GeminiEmbedder(settings)

    raise ValueError(
        f"Unknown EMBEDDING_PROVIDER: '{provider}'. "
        "Valid options: 'local', 'gemini'."
    )
