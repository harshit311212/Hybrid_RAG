"""
LLM client backends for answer generation.

Supports two providers, switchable via ``Settings.LLM_PROVIDER``.
The same dispatch pattern is reused for the citation judge via
``Settings.JUDGE_PROVIDER`` / ``Settings.JUDGE_MODEL``.

``deepseek``
    DeepSeek cloud API via the ``openai`` Python SDK (OpenAI-compatible
    endpoint).  Model: ``deepseek-chat`` (strong reasoning, low cost).
    Requires: ``DEEPSEEK_API_KEY``.

``gemini``
    Google Gemini via ``google-genai`` SDK.
    Model: ``gemini-2.0-flash`` (fast, free on AI Studio, excellent for
    binary judgment tasks like citation verification).
    Requires: ``GEMINI_API_KEY``.

Public interface (both backends)
---------------------------------
    complete(system: str, user: str) -> str
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod

from loguru import logger

from config.settings import Settings


# ── Abstract base ──────────────────────────────────────────────────────────────

class BaseLLMClient(ABC):
    """Minimal LLM interface: a single chat completion call."""

    @abstractmethod
    def complete(self, system: str, user: str) -> str:
        """
        Send a (system, user) message pair and return the assistant's reply.

        Parameters
        ----------
        system:
            System-level instructions (persona, constraints, output format).
        user:
            The user turn — typically the question + context.

        Returns
        -------
        The model's reply as a plain string.
        """


# ── DeepSeek backend ──────────────────────────────────────────────────────────

_DEEPSEEK_BASE_URL = "https://api.deepseek.com"
_DEEPSEEK_RETRY_DELAYS = (1, 2, 4)


class DeepSeekClient(BaseLLMClient):
    """
    DeepSeek via the OpenAI-compatible SDK.

    Parameters
    ----------
    api_key:
        DeepSeek API key.
    model:
        Model name (default ``deepseek-chat``).
    temperature:
        Sampling temperature.
    max_tokens:
        Maximum output tokens.
    """

    def __init__(
        self,
        api_key: str,
        model: str = "deepseek-chat",
        temperature: float = 0.1,
        max_tokens: int = 1024,
    ) -> None:
        self._api_key = api_key
        self._model = model
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._client = None  # lazy

    def complete(self, system: str, user: str) -> str:
        client = self._get_client()
        for attempt, delay in enumerate([0] + list(_DEEPSEEK_RETRY_DELAYS)):
            if delay:
                logger.warning(f"DeepSeek retry {attempt} in {delay}s…")
                time.sleep(delay)
            try:
                resp = client.chat.completions.create(
                    model=self._model,
                    messages=[
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                    temperature=self._temperature,
                    max_tokens=self._max_tokens,
                )
                return resp.choices[0].message.content or ""
            except Exception as exc:
                if attempt == len(_DEEPSEEK_RETRY_DELAYS):
                    raise RuntimeError(f"DeepSeek API failed after retries: {exc}") from exc
                logger.warning(f"DeepSeek error (attempt {attempt + 1}): {exc}")
        return ""

    def _get_client(self):
        if self._client is None:
            try:
                from openai import OpenAI
                self._client = OpenAI(
                    api_key=self._api_key,
                    base_url=_DEEPSEEK_BASE_URL,
                )
                logger.info(f"DeepSeekClient ready (model={self._model})")
            except ImportError as exc:
                raise RuntimeError(
                    "The 'openai' package is required for DeepSeek. "
                    "Install with: pip install openai"
                ) from exc
        return self._client


# ── Gemini backend ────────────────────────────────────────────────────────────

_GEMINI_RETRY_DELAYS = (1, 2, 4)


class GeminiLLMClient(BaseLLMClient):
    """
    Google Gemini via ``google-genai`` SDK.

    For the judge role, ``gemini-2.0-flash`` is recommended — it is free
    on AI Studio and handles binary verdict tasks in ~200 ms.

    Parameters
    ----------
    api_key:
        Gemini API key.
    model:
        Model name (default ``gemini-2.0-flash``).
    temperature:
        Sampling temperature.
    max_tokens:
        Maximum output tokens.
    """

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-2.0-flash",
        temperature: float = 0.1,
        max_tokens: int = 1024,
    ) -> None:
        self._api_key = api_key
        self._model = model
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._client = None  # lazy

    def complete(self, system: str, user: str) -> str:
        client = self._get_client()
        full_prompt = f"{system}\n\n{user}"
        for attempt, delay in enumerate([0] + list(_GEMINI_RETRY_DELAYS)):
            if delay:
                logger.warning(f"Gemini LLM retry {attempt} in {delay}s…")
                time.sleep(delay)
            try:
                resp = client.models.generate_content(
                    model=self._model,
                    contents=full_prompt,
                    config={
                        "temperature": self._temperature,
                        "max_output_tokens": self._max_tokens,
                    },
                )
                return resp.text or ""
            except Exception as exc:
                if attempt == len(_GEMINI_RETRY_DELAYS):
                    raise RuntimeError(f"Gemini LLM failed after retries: {exc}") from exc
                logger.warning(f"Gemini LLM error (attempt {attempt + 1}): {exc}")
        return ""

    def _get_client(self):
        if self._client is None:
            try:
                from google import genai
                self._client = genai.Client(api_key=self._api_key)
                logger.info(f"GeminiLLMClient ready (model={self._model})")
            except ImportError as exc:
                raise RuntimeError(
                    "google-genai is required for Gemini. "
                    "Install with: pip install google-genai"
                ) from exc
        return self._client


# ── Factory ───────────────────────────────────────────────────────────────────

def _make_client(
    provider: str,
    model: str,
    api_key_deepseek: str,
    api_key_gemini: str,
    temperature: float,
    max_tokens: int,
) -> BaseLLMClient:
    provider = provider.lower()
    if provider == "deepseek":
        if not api_key_deepseek:
            raise ValueError("DEEPSEEK_API_KEY must be set when LLM_PROVIDER=deepseek")
        return DeepSeekClient(
            api_key=api_key_deepseek,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
        )
    if provider == "gemini":
        if not api_key_gemini:
            raise ValueError("GEMINI_API_KEY must be set when LLM_PROVIDER=gemini (or JUDGE_PROVIDER=gemini)")
        return GeminiLLMClient(
            api_key=api_key_gemini,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
        )
    raise ValueError(f"Unknown LLM provider: '{provider}'. Valid: 'deepseek', 'gemini'.")


def get_llm_client(settings: Settings) -> BaseLLMClient:
    """Return the configured generation LLM client."""
    return _make_client(
        provider=settings.LLM_PROVIDER,
        model=settings.LLM_MODEL,
        api_key_deepseek=settings.DEEPSEEK_API_KEY,
        api_key_gemini=settings.GEMINI_API_KEY,
        temperature=settings.LLM_TEMPERATURE,
        max_tokens=settings.LLM_MAX_TOKENS,
    )


def get_judge_client(settings: Settings) -> BaseLLMClient:
    """
    Return the configured citation-judge LLM client.

    The judge uses a separate (typically faster/cheaper) model so it does
    not block on the same rate limits as generation.
    """
    return _make_client(
        provider=settings.JUDGE_PROVIDER,
        model=settings.JUDGE_MODEL,
        api_key_deepseek=settings.DEEPSEEK_API_KEY,
        api_key_gemini=settings.GEMINI_API_KEY,
        temperature=0.0,   # judge should be maximally deterministic
        max_tokens=256,    # verdicts are short
    )
