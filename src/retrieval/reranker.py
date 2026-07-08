"""
Reranker backends.

Supports three providers, switchable via ``Settings.RERANKER_PROVIDER``:

``local``  (default)
    ``BAAI/bge-reranker-v2-m3`` via ``FlagEmbedding``.  No API key required;
    runs entirely on-device.  Strong performance, especially multilingual.

``cohere``
    Cohere ``rerank-v3.5`` via the Cohere API.
    **Free** tier (1,000 API calls/month, no credit card required).
    Consistently outperforms local cross-encoders on BEIR benchmarks.
    Requires: ``COHERE_API_KEY`` in the environment.
    Install: ``pip install cohere``

``jina``
    Jina AI ``jina-reranker-v2-base-multilingual`` via the Jina API.
    **Free** tier (1 M tokens/day, no credit card required).
    Competitive with Cohere on multilingual tasks.
    Requires: ``JINA_API_KEY`` in the environment.
    Install: ``pip install requests`` (already a transitive dep)

To swap, set ``RERANKER_PROVIDER=cohere`` (or ``jina``) in ``.env`` and
add your API key.

Public interface (all backends)
--------------------------------
    rerank(query, candidates, top_k) -> list[FusedResult]
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

from loguru import logger

if TYPE_CHECKING:
    from src.retrieval.fusion import FusedResult

from config.settings import Settings


# ── Abstract base ─────────────────────────────────────────────────────────────

class BaseReranker(ABC):
    """Common interface shared by all reranking backends."""

    @abstractmethod
    def rerank(
        self,
        query: str,
        candidates: list["FusedResult"],
        top_k: int = 5,
    ) -> list["FusedResult"]:
        """Score and re-sort ``candidates`` by relevance to ``query``."""


# ── Local backend (BGE-Reranker-v2-M3) ───────────────────────────────────────

class CrossEncoderReranker(BaseReranker):
    """
    Local cross-encoder reranker via FlagEmbedding ``FlagReranker``.

    Parameters
    ----------
    model_name:
        HuggingFace model identifier (default ``BAAI/bge-reranker-v2-m3``).
    use_fp16:
        Use FP16 inference (faster on GPU / Apple Silicon).
    """

    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-v2-m3",
        use_fp16: bool = True,
    ) -> None:
        self._model_name = model_name
        self._use_fp16 = use_fp16
        self._model = None  # lazy

    def rerank(
        self,
        query: str,
        candidates: list["FusedResult"],
        top_k: int = 5,
    ) -> list["FusedResult"]:
        if not candidates:
            return []

        model = self._get_model()
        pairs = [[query, c.text] for c in candidates]

        logger.debug(f"Reranker (local): scoring {len(pairs)} pair(s)…")
        try:
            scores = model.compute_score(pairs, normalize=True)
        except Exception as exc:
            logger.error(f"Reranker scoring failed — {exc}. Returning fusion order.")
            return candidates[:top_k]

        if not isinstance(scores, list):
            scores = list(scores)

        for candidate, score in zip(candidates, scores):
            candidate.rerank_score = float(score)

        reranked = sorted(candidates, key=lambda c: c.rerank_score or 0.0, reverse=True)
        logger.info(
            f"Reranker (local): {len(candidates)} → top {min(top_k, len(reranked))} "
            f"(best={reranked[0].rerank_score:.4f})"
        )
        return reranked[:top_k]

    def _get_model(self):
        if self._model is None:
            try:
                from FlagEmbedding import FlagReranker
                logger.info(f"Loading local reranker: {self._model_name}…")
                self._model = FlagReranker(self._model_name, use_fp16=self._use_fp16)
                logger.info(f"CrossEncoderReranker ready (model={self._model_name})")
            except ImportError as exc:
                raise RuntimeError(
                    "FlagEmbedding is required for the local reranker. "
                    "Install it with: pip install FlagEmbedding"
                ) from exc
        return self._model


# ── Cohere backend ────────────────────────────────────────────────────────────

class CohereReranker(BaseReranker):
    """
    Cohere Rerank API backend (``rerank-v3.5``).

    Free tier: 1,000 API calls/month — no credit card required.
    Sign up at https://dashboard.cohere.com and set ``COHERE_API_KEY``.

    Parameters
    ----------
    api_key:
        Cohere API key.
    model_name:
        Cohere rerank model identifier (default ``rerank-v3.5``).
    """

    def __init__(self, api_key: str, model_name: str = "rerank-v3.5") -> None:
        self._api_key = api_key
        self._model_name = model_name
        self._client = None  # lazy

    def rerank(
        self,
        query: str,
        candidates: list["FusedResult"],
        top_k: int = 5,
    ) -> list["FusedResult"]:
        if not candidates:
            return []

        client = self._get_client()
        docs = [c.text for c in candidates]

        logger.debug(f"Reranker (Cohere): scoring {len(docs)} doc(s)…")
        try:
            response = client.rerank(
                model=self._model_name,
                query=query,
                documents=docs,
                top_n=min(top_k, len(docs)),
            )
        except Exception as exc:
            logger.error(f"Cohere rerank failed — {exc}. Returning fusion order.")
            return candidates[:top_k]

        # Build a score map: original index → relevance_score
        score_map = {r.index: r.relevance_score for r in response.results}

        for i, candidate in enumerate(candidates):
            candidate.rerank_score = float(score_map.get(i, 0.0))

        reranked = sorted(candidates, key=lambda c: c.rerank_score or 0.0, reverse=True)
        logger.info(
            f"Reranker (Cohere): {len(candidates)} → top {min(top_k, len(reranked))} "
            f"(best={reranked[0].rerank_score:.4f})"
        )
        return reranked[:top_k]

    def _get_client(self):
        if self._client is None:
            try:
                import cohere
                self._client = cohere.ClientV2(api_key=self._api_key)
                logger.info(f"CohereReranker ready (model={self._model_name})")
            except ImportError as exc:
                raise RuntimeError(
                    "The 'cohere' package is required for Cohere reranking. "
                    "Install it with: pip install cohere"
                ) from exc
        return self._client


# ── Jina AI backend ───────────────────────────────────────────────────────────

class JinaReranker(BaseReranker):
    """
    Jina AI Rerank API backend (``jina-reranker-v2-base-multilingual``).

    Free tier: 1 M tokens/day — no credit card required.
    Get a key at https://jina.ai and set ``JINA_API_KEY``.

    Parameters
    ----------
    api_key:
        Jina API key.
    model_name:
        Jina reranker model name.
    """

    _API_URL = "https://api.jina.ai/v1/rerank"

    def __init__(
        self,
        api_key: str,
        model_name: str = "jina-reranker-v2-base-multilingual",
    ) -> None:
        self._api_key = api_key
        self._model_name = model_name

    def rerank(
        self,
        query: str,
        candidates: list["FusedResult"],
        top_k: int = 5,
    ) -> list["FusedResult"]:
        if not candidates:
            return []

        import requests

        docs = [{"text": c.text} for c in candidates]
        payload = {
            "model": self._model_name,
            "query": query,
            "documents": docs,
            "top_n": min(top_k, len(docs)),
        }
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }

        logger.debug(f"Reranker (Jina): scoring {len(docs)} doc(s)…")
        try:
            resp = requests.post(self._API_URL, json=payload, headers=headers, timeout=30)
            resp.raise_for_status()
            data = resp.json()
        except Exception as exc:
            logger.error(f"Jina rerank failed — {exc}. Returning fusion order.")
            return candidates[:top_k]

        score_map = {r["index"]: r["relevance_score"] for r in data.get("results", [])}

        for i, candidate in enumerate(candidates):
            candidate.rerank_score = float(score_map.get(i, 0.0))

        reranked = sorted(candidates, key=lambda c: c.rerank_score or 0.0, reverse=True)
        logger.info(
            f"Reranker (Jina): {len(candidates)} → top {min(top_k, len(reranked))} "
            f"(best={reranked[0].rerank_score:.4f})"
        )
        return reranked[:top_k]


# ── Factory ───────────────────────────────────────────────────────────────────

def get_reranker(settings: Settings) -> BaseReranker | None:
    """
    Return the appropriate reranker backend based on
    ``settings.RERANKER_PROVIDER``, or ``None`` if reranking is disabled.

    Supported values
    ----------------
    ``"local"``  → ``CrossEncoderReranker`` (BAAI/bge-reranker-v2-m3)
    ``"cohere"`` → ``CohereReranker`` (free API, requires COHERE_API_KEY)
    ``"jina"``   → ``JinaReranker`` (free API, requires JINA_API_KEY)
    """
    if not settings.RERANKER_ENABLED:
        return None

    provider = settings.RERANKER_PROVIDER.lower()

    if provider == "local":
        return CrossEncoderReranker(model_name=settings.RERANKER_MODEL)

    if provider == "cohere":
        if not settings.COHERE_API_KEY:
            raise ValueError(
                "COHERE_API_KEY must be set when RERANKER_PROVIDER=cohere"
            )
        return CohereReranker(
            api_key=settings.COHERE_API_KEY,
            model_name=settings.RERANKER_MODEL,
        )

    if provider == "jina":
        if not settings.JINA_API_KEY:
            raise ValueError(
                "JINA_API_KEY must be set when RERANKER_PROVIDER=jina"
            )
        return JinaReranker(
            api_key=settings.JINA_API_KEY,
            model_name=settings.RERANKER_MODEL,
        )

    raise ValueError(
        f"Unknown RERANKER_PROVIDER: '{provider}'. "
        "Valid options: 'local', 'cohere', 'jina'."
    )
