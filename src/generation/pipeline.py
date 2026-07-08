"""
GenerationPipeline — the top-level Phase 3 orchestrator.

Full pipeline per query (happy path)
--------------------------------------
1.  Compute retrieval confidence from Phase 2 results.
2.  If confidence < CONFIDENCE_RETRIEVAL_THRESHOLD → return IDK response immediately.
3.  Build grounded prompt from top-k chunks.
4.  Call generation LLM → raw answer.
5.  Parse [N] citation markers from the answer.
6.  If JUDGE_ENABLED → verify each citation with the judge LLM.
7.  Score confidence (retrieval + citation + completeness).
8.  Return GenerationResult with full provenance.

"I don't know" path
--------------------
When retrieval confidence is below the configured threshold, the system
returns a GenerationResult with ``is_idk=True`` and an ``IDontKnowDetail``
that tells the user:

- What was found (partial chunks, if any).
- What could not be found.
- Which documents to check manually (source files present in the corpus).

This is more useful than a fabricated answer and signals production maturity.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Optional

from loguru import logger

from config.settings import Settings
from src.generation.citation_parser import (
    CitationVerifier,
    ParsedCitation,
    VerifiedCitation,
    parse_citations,
)
from src.generation.confidence_scorer import ConfidenceReport, ConfidenceScorer
from src.generation.llm_client import BaseLLMClient, get_judge_client, get_llm_client
from src.generation.prompt_builder import PromptPayload, build_prompt, render_idk_prompt
from src.retrieval.fusion import FusedResult
from src.retrieval.retriever import RetrievalResult


# ── Result data classes ────────────────────────────────────────────────────────

@dataclass
class IDontKnowDetail:
    """Structured 'I don't know' response with actionable guidance."""
    what_was_found: str           # Summary of what partial context exists
    what_was_not_found: str       # Description of the information gap
    suggested_sources: list[str]  # Source file paths worth checking manually
    partial_answer: Optional[str] = None  # LLM attempt on partial context (may be None)


@dataclass
class GenerationResult:
    """Complete output of the GenerationPipeline."""
    query: str
    answer: str
    chunks_used: list[FusedResult]
    parsed_citations: list[ParsedCitation]
    verified_citations: list[VerifiedCitation]
    confidence: ConfidenceReport
    is_idk: bool = False
    idk_detail: Optional[IDontKnowDetail] = None
    elapsed_ms: float = 0.0

    # ── Presentation ──────────────────────────────────────────────────────────

    def pretty_print(self) -> str:
        lines = ["=" * 70]
        lines.append(f"  QUESTION : {self.query}")
        lines.append(f"  {self.confidence.summary()}")
        if self.is_idk:
            lines.append("  ⚠  LOW CONFIDENCE — I don't know response")
        lines.append("=" * 70)

        lines.append("\n" + self.answer)

        if self.verified_citations:
            lines.append("\n── Citation Audit ──────────────────────────────────────────────")
            for vc in self.verified_citations:
                status = "✓" if vc.supported else "✗ UNSUPPORTED"
                lines.append(f"  [{vc.index}] {status}")
                lines.append(f"       Claim    : {vc.claim}")
                lines.append(f"       Source   : {vc.source_file}")
                lines.append(f"       Rationale: {vc.rationale}")

        if self.is_idk and self.idk_detail:
            d = self.idk_detail
            lines.append("\n── What the system found ───────────────────────────────────────")
            lines.append(f"  {d.what_was_found}")
            lines.append("\n── What could not be found ─────────────────────────────────────")
            lines.append(f"  {d.what_was_not_found}")
            if d.suggested_sources:
                lines.append("\n── Suggested documents to check ────────────────────────────────")
                for src in d.suggested_sources:
                    lines.append(f"  • {src}")

        lines.append(f"\n  Elapsed: {self.elapsed_ms:.0f}ms")
        lines.append("=" * 70)
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {
            "query": self.query,
            "answer": self.answer,
            "is_idk": self.is_idk,
            "confidence": {
                "composite": self.confidence.composite_score,
                "retrieval": self.confidence.retrieval_confidence,
                "citation_coverage": self.confidence.citation_coverage,
                "answer_completeness": self.confidence.answer_completeness,
            },
            "citations": [
                {
                    "index": vc.index,
                    "supported": vc.supported,
                    "claim": vc.claim,
                    "source": vc.source_file,
                    "rationale": vc.rationale,
                }
                for vc in self.verified_citations
            ],
            "chunks_used": [
                {
                    "id": c.id,
                    "source": c.metadata.get("source_file", ""),
                    "rerank_score": c.rerank_score,
                    "rrf_score": c.rrf_score,
                }
                for c in self.chunks_used
            ],
            "elapsed_ms": self.elapsed_ms,
        }


# ── GenerationPipeline ────────────────────────────────────────────────────────

class GenerationPipeline:
    """
    Orchestrates grounded answer generation with citation verification
    and confidence scoring.

    Parameters
    ----------
    llm_client:
        LLM backend for answer generation.
    judge_client:
        LLM backend for citation verification and completeness scoring.
        Typically a faster/cheaper model than the generation LLM.
    settings:
        Pipeline settings (confidence thresholds, weights, etc.).
    """

    def __init__(
        self,
        llm_client: BaseLLMClient,
        judge_client: BaseLLMClient,
        settings: Settings,
    ) -> None:
        self._llm = llm_client
        self._judge = judge_client
        self._settings = settings
        self._verifier = CitationVerifier(judge_client)
        self._scorer = ConfidenceScorer(settings, judge_client)

    # ── Public API ────────────────────────────────────────────────────────────

    def generate(self, query: str, retrieval_result: RetrievalResult) -> GenerationResult:
        """
        Generate a grounded, cited answer for ``query`` using the retrieved
        chunks in ``retrieval_result``.

        Parameters
        ----------
        query:
            The user's question.
        retrieval_result:
            Output of ``HybridRetriever.retrieve()``.

        Returns
        -------
        ``GenerationResult`` with answer, verified citations, and confidence.
        """
        t0 = time.perf_counter()
        chunks = retrieval_result.results
        cfg = self._settings

        # ── Step 1: Early retrieval confidence check ──────────────────────────
        # Compute retrieval confidence before any LLM calls.
        retrieval_conf = self._scorer._retrieval_confidence(chunks)
        logger.debug(f"Retrieval confidence: {retrieval_conf:.3f} (threshold={cfg.CONFIDENCE_RETRIEVAL_THRESHOLD})")

        if retrieval_conf < cfg.CONFIDENCE_RETRIEVAL_THRESHOLD:
            result = self._build_idk_result(query, chunks, retrieval_conf, t0)
            return result

        # ── Step 2: Build grounded prompt ────────────────────────────────────
        prompt = build_prompt(query, chunks)
        logger.debug(f"Prompt built: {len(chunks)} context block(s)")

        # ── Step 3: Generate answer ───────────────────────────────────────────
        logger.info(f"Generating answer for: '{query[:60]}…'")
        answer = self._llm.complete(system=prompt.system, user=prompt.user)
        logger.debug(f"Answer length: {len(answer)} chars")

        # ── Step 4: Parse citations ───────────────────────────────────────────
        parsed = parse_citations(answer)
        logger.debug(f"Parsed {len(parsed)} citation reference(s)")

        # ── Step 5: Verify citations (if enabled) ─────────────────────────────
        verified: list[VerifiedCitation] = []
        if cfg.JUDGE_ENABLED and parsed:
            logger.info(f"Verifying {len(parsed)} citation(s) with judge…")
            verified = self._verifier.verify(answer, parsed, chunks)
            unsupported = sum(1 for v in verified if not v.supported)
            if unsupported:
                logger.warning(f"⚠ {unsupported}/{len(verified)} citation(s) UNSUPPORTED")

        # ── Step 6: Score confidence ──────────────────────────────────────────
        confidence = self._scorer.score(query, answer, chunks, verified)

        elapsed_ms = (time.perf_counter() - t0) * 1000
        logger.info(f"Generation complete in {elapsed_ms:.0f}ms")

        return GenerationResult(
            query=query,
            answer=answer,
            chunks_used=chunks,
            parsed_citations=parsed,
            verified_citations=verified,
            confidence=confidence,
            is_idk=False,
            elapsed_ms=elapsed_ms,
        )

    # ── IDK path ──────────────────────────────────────────────────────────────

    def _build_idk_result(
        self,
        query: str,
        chunks: list[FusedResult],
        retrieval_conf: float,
        t0: float,
    ) -> GenerationResult:
        """
        Build a structured 'I don't know' response without hallucinating.

        If there ARE some partial chunks (retrieval_conf > 0), we attempt a
        cautious partial answer to tell the user what we found.  Otherwise
        we return an entirely empty answer.
        """
        logger.warning(
            f"Retrieval confidence {retrieval_conf:.3f} below threshold "
            f"{self._settings.CONFIDENCE_RETRIEVAL_THRESHOLD}. "
            "Returning IDK response."
        )

        partial_answer: Optional[str] = None
        if chunks:
            # Attempt a cautious partial answer from the few chunks we have.
            try:
                idk_prompt = render_idk_prompt(query, chunks)
                partial_answer = self._llm.complete(
                    system=idk_prompt.system,
                    user=idk_prompt.user,
                )
            except Exception as exc:
                logger.error(f"Partial answer generation failed: {exc}")

        # Unique source files from whatever chunks were retrieved.
        suggested_sources = sorted({
            c.metadata.get("source_file", "")
            for c in chunks
            if c.metadata.get("source_file")
        })

        what_was_found = (
            f"Found {len(chunks)} loosely related chunk(s) "
            f"(best score: {max((c.rerank_score or c.rrf_score or 0) for c in chunks):.3f})"
            if chunks else "No relevant content found in the corpus."
        )

        idk_detail = IDontKnowDetail(
            what_was_found=what_was_found,
            what_was_not_found=(
                "The corpus does not appear to contain a direct answer to this question. "
                "Retrieval confidence was too low to generate a reliable grounded answer."
            ),
            suggested_sources=suggested_sources,
            partial_answer=partial_answer,
        )

        answer_text = (
            partial_answer
            or "I don't have enough information in the provided context to answer this question."
        )

        # Minimal confidence report for the IDK path.
        confidence = ConfidenceReport(
            retrieval_confidence=retrieval_conf,
            citation_coverage=1.0,
            answer_completeness=0.0,
            composite_score=retrieval_conf * self._settings.CONFIDENCE_RETRIEVAL_WEIGHT,
            weights={
                "retrieval": self._settings.CONFIDENCE_RETRIEVAL_WEIGHT,
                "citation": self._settings.CONFIDENCE_CITATION_WEIGHT,
                "completeness": self._settings.CONFIDENCE_COMPLETENESS_WEIGHT,
            },
        )

        elapsed_ms = (time.perf_counter() - t0) * 1000
        return GenerationResult(
            query=query,
            answer=answer_text,
            chunks_used=chunks,
            parsed_citations=[],
            verified_citations=[],
            confidence=confidence,
            is_idk=True,
            idk_detail=idk_detail,
            elapsed_ms=elapsed_ms,
        )

    # ── Factory classmethod ───────────────────────────────────────────────────

    @classmethod
    def from_settings(cls, settings: Settings) -> "GenerationPipeline":
        """
        Convenience constructor: builds the pipeline from ``Settings``.
        In tests, inject mocks directly via the constructor.
        """
        llm_client = get_llm_client(settings)
        judge_client = get_judge_client(settings)
        return cls(
            llm_client=llm_client,
            judge_client=judge_client,
            settings=settings,
        )
