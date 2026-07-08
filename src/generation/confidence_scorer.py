"""
Answer confidence scorer.

Computes a weighted composite confidence score from three independent
sub-scores, each reflecting a different quality dimension of the RAG
system's output.

Sub-scores
----------
retrieval_confidence  (weight: configurable, default 0.4)
    Mean rerank score of the chunks used for generation, normalised to [0, 1].
    Measures how relevant the retrieved context is to the question.
    A low score here suggests the corpus may not contain the answer.

citation_coverage     (weight: configurable, default 0.4)
    Ratio of verified (supported) citations to total parsed citations.
    A perfect score means every bracketed claim is backed by its source.
    Penalises hallucinated or misattributed citations.

answer_completeness   (weight: configurable, default 0.2)
    LLM-as-judge binary score (0 or 1): "Does the answer address all parts
    of the question given the context?"
    An LLM judge is used rather than a heuristic because completeness is
    semantically complex — a short answer can be complete, a long one
    incomplete.

Composite
---------
    composite = (w_ret * retrieval) + (w_cit * citation) + (w_comp * completeness)

All weights are read from ``Settings`` so they can be tuned per use-case
without code changes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

from loguru import logger

if TYPE_CHECKING:
    from src.generation.citation_parser import VerifiedCitation
    from src.generation.llm_client import BaseLLMClient
    from src.retrieval.fusion import FusedResult

from config.settings import Settings


# ── Data class ────────────────────────────────────────────────────────────────

@dataclass
class ConfidenceReport:
    """All confidence sub-scores and the weighted composite."""
    retrieval_confidence: float     # 0.0–1.0
    citation_coverage: float        # 0.0–1.0  (1.0 if no citations)
    answer_completeness: float      # 0.0 or 1.0
    composite_score: float          # weighted combination
    weights: dict                   # weights used for this report

    def is_low_confidence(self, threshold: float) -> bool:
        return self.composite_score < threshold

    def summary(self) -> str:
        return (
            f"Confidence: {self.composite_score:.2f} "
            f"(retrieval={self.retrieval_confidence:.2f}, "
            f"citation={self.citation_coverage:.2f}, "
            f"completeness={self.answer_completeness:.2f})"
        )


# ── Completeness judge prompt ─────────────────────────────────────────────────

_COMPLETENESS_SYSTEM = """\
You are an answer quality evaluator.

Your job: decide whether the ANSWER fully addresses all parts of the QUESTION,
given that the answer is based only on the provided context.

Rules:
- Answer COMPLETE if the answer addresses all distinct parts of the question.
- Answer INCOMPLETE if any meaningful part of the question is left unanswered.
- Ignore stylistic issues; focus only on content coverage.

Respond in exactly this format (one line):
VERDICT: COMPLETE\
"""

_COMPLETENESS_USER_TEMPLATE = """\
QUESTION: {query}

ANSWER:
{answer}\
"""

import re as _re
_COMPLETENESS_VERDICT_RE = _re.compile(r"VERDICT:\s*(COMPLETE|INCOMPLETE)", _re.IGNORECASE)


# ── Scorer ────────────────────────────────────────────────────────────────────

class ConfidenceScorer:
    """
    Computes the three-dimensional confidence score for a generated answer.

    Parameters
    ----------
    settings:
        Used for weight configuration.
    judge_client:
        LLM client for the completeness sub-score (same judge model as
        citation verification — fast, deterministic).
    """

    def __init__(self, settings: Settings, judge_client: "BaseLLMClient") -> None:
        self._settings = settings
        self._judge = judge_client

    def score(
        self,
        query: str,
        answer: str,
        chunks: list["FusedResult"],
        verified_citations: list["VerifiedCitation"],
    ) -> ConfidenceReport:
        """
        Compute all three sub-scores and return a ``ConfidenceReport``.

        Parameters
        ----------
        query:
            Original user question.
        answer:
            LLM-generated answer text.
        chunks:
            Reranked retrieval results used for generation.
        verified_citations:
            Output of ``CitationVerifier.verify()``.
        """
        retrieval = self._retrieval_confidence(chunks)
        citation = self._citation_coverage(verified_citations)
        completeness = self._answer_completeness(query, answer)

        w_ret = self._settings.CONFIDENCE_RETRIEVAL_WEIGHT
        w_cit = self._settings.CONFIDENCE_CITATION_WEIGHT
        w_comp = self._settings.CONFIDENCE_COMPLETENESS_WEIGHT

        composite = (w_ret * retrieval) + (w_cit * citation) + (w_comp * completeness)
        composite = min(1.0, max(0.0, composite))

        report = ConfidenceReport(
            retrieval_confidence=retrieval,
            citation_coverage=citation,
            answer_completeness=completeness,
            composite_score=composite,
            weights={
                "retrieval": w_ret,
                "citation": w_cit,
                "completeness": w_comp,
            },
        )
        logger.info(report.summary())
        return report

    # ── Sub-score helpers ─────────────────────────────────────────────────────

    def _retrieval_confidence(self, chunks: list["FusedResult"]) -> float:
        """
        Mean rerank score of the chunks used for generation.

        Falls back to normalised RRF score if rerank_score is not set.
        Rerank scores from cross-encoders are typically in [0, 1] (sigmoid-
        normalised); RRF scores are small positive floats so we cap at 1.
        """
        if not chunks:
            return 0.0

        scores: list[float] = []
        for c in chunks:
            if c.rerank_score is not None:
                scores.append(min(1.0, max(0.0, c.rerank_score)))
            elif c.rrf_score is not None:
                # RRF scores are small; normalise against a reasonable max.
                scores.append(min(1.0, c.rrf_score * 20))
            else:
                scores.append(0.0)

        return sum(scores) / len(scores)

    def _citation_coverage(self, verified: list["VerifiedCitation"]) -> float:
        """
        Fraction of verified citations that are SUPPORTED.

        Returns 1.0 if there are no citations at all — the LLM chose not
        to cite (which may be appropriate if the answer is a direct quote
        or the context is very clear).
        """
        if not verified:
            return 1.0
        supported = sum(1 for c in verified if c.supported)
        return supported / len(verified)

    def _answer_completeness(self, query: str, answer: str) -> float:
        """
        LLM-as-judge completeness check.

        Returns 1.0 (COMPLETE) or 0.0 (INCOMPLETE).
        Defaults to 0.5 if the judge call fails.
        """
        user_msg = _COMPLETENESS_USER_TEMPLATE.format(query=query, answer=answer)
        try:
            raw = self._judge.complete(
                system=_COMPLETENESS_SYSTEM,
                user=user_msg,
            )
            match = _COMPLETENESS_VERDICT_RE.search(raw)
            if match:
                return 1.0 if match.group(1).upper() == "COMPLETE" else 0.0
            logger.warning(f"Completeness judge returned unparseable output: {raw!r}")
            return 0.5
        except Exception as exc:
            logger.error(f"Completeness judge call failed: {exc}")
            return 0.5
