"""
LLM-as-judge evaluation metrics.

Metrics:
- Answer Correctness: Compares generated answer to the golden answer (Score 1-5).
- Faithfulness: Checks if the generated answer is fully grounded in the retrieved chunks (Binary/Ratio).
- Retrieval Relevance: Checks if the golden answer can be found in the retrieved chunks (Binary).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

from loguru import logger

if TYPE_CHECKING:
    from src.generation.llm_client import BaseLLMClient
    from src.generation.pipeline import GenerationResult
    from src.evaluation.dataset import EvalTestCase


@dataclass
class MetricScores:
    correctness_score: int          # 1 to 5
    faithfulness_score: float       # 0.0 to 1.0 (1.0 = fully faithful)
    retrieval_relevance: int        # 0 or 1 (1 = golden answer is in chunks)
    citation_accuracy: float        # 0.0 to 1.0 (from generation result)


# ── Prompts ───────────────────────────────────────────────────────────────────

_CORRECTNESS_SYSTEM = """\
You are an expert evaluator grading an AI assistant's answer.
Compare the GENERATED ANSWER against the GOLDEN ANSWER.

Grade the GENERATED ANSWER from 1 to 5 based on semantic equivalence to the GOLDEN ANSWER.
- 5: Fully equivalent and correct (even if worded differently).
- 4: Mostly correct, but missing minor details.
- 3: Partially correct, mixed with irrelevant or slightly wrong info.
- 2: Mostly incorrect, misses the core point.
- 1: Completely incorrect, contradictory, or hallucinates.

Ignore citations (e.g., [1]) in the generated answer.

Respond in exactly this format:
SCORE: <number>
REASON: <one sentence explanation>
"""

_CORRECTNESS_USER = """\
QUESTION: {query}
GOLDEN ANSWER: {golden_answer}
GENERATED ANSWER: {generated_answer}
"""

_FAITHFULNESS_SYSTEM = """\
You are a strict fact-checker.
Determine if the GENERATED ANSWER is fully grounded in the provided CONTEXT.

Rules:
- Output 1 if ALL claims in the answer are supported by the context.
- Output 0 if ANY claim in the answer is NOT supported by the context (hallucination).
- If the generated answer says "I don't know", output 1 (it is faithful to a lack of context).

Respond in exactly this format:
SCORE: <0 or 1>
REASON: <one sentence explanation>
"""

_FAITHFULNESS_USER = """\
CONTEXT:
{context}

GENERATED ANSWER:
{generated_answer}
"""

_RETRIEVAL_SYSTEM = """\
You are an expert evaluator assessing a retrieval system.
Determine if the GOLDEN ANSWER can be deduced from the provided CONTEXT.

Rules:
- Output 1 if the CONTEXT contains enough information to construct the GOLDEN ANSWER.
- Output 0 if the CONTEXT is missing critical information needed for the GOLDEN ANSWER.

Respond in exactly this format:
SCORE: <0 or 1>
REASON: <one sentence explanation>
"""

_RETRIEVAL_USER = """\
GOLDEN ANSWER: {golden_answer}

CONTEXT:
{context}
"""

_SCORE_RE = re.compile(r"SCORE:\s*(\d+)", re.IGNORECASE)


class Evaluator:
    """
    Runs LLM-as-judge metrics.
    """
    
    def __init__(self, judge_client: "BaseLLMClient") -> None:
        self._judge = judge_client

    def evaluate(self, test_case: "EvalTestCase", result: "GenerationResult") -> MetricScores:
        """Evaluate a single test case result."""
        
        # Format context from chunks
        context_text = "\n\n".join([f"[{i+1}] {c.text}" for i, c in enumerate(result.chunks_used)])
        if not context_text:
            context_text = "(No context retrieved)"

        # 1. Answer Correctness
        if result.is_idk and test_case.question_type == "unanswerable":
            # Correctly identified as unanswerable
            correctness = 5
        elif result.is_idk and test_case.question_type != "unanswerable":
            # Failed to answer an answerable question
            correctness = 1
        elif not result.is_idk and test_case.question_type == "unanswerable":
            # Hallucinated an answer
            correctness = 1
        else:
            correctness = self._run_llm_judge(
                _CORRECTNESS_SYSTEM,
                _CORRECTNESS_USER.format(
                    query=test_case.query,
                    golden_answer=test_case.golden_answer,
                    generated_answer=result.answer
                ),
                default_score=1
            )
            
        # 2. Faithfulness
        faithfulness = self._run_llm_judge(
            _FAITHFULNESS_SYSTEM,
            _FAITHFULNESS_USER.format(
                context=context_text,
                generated_answer=result.answer
            ),
            default_score=0
        )
        
        # 3. Retrieval Relevance
        if test_case.question_type == "unanswerable":
            # Unanswerable questions shouldn't have relevant retrieval
            retrieval_rel = 1 if not result.chunks_used else 0
        else:
            retrieval_rel = self._run_llm_judge(
                _RETRIEVAL_SYSTEM,
                _RETRIEVAL_USER.format(
                    golden_answer=test_case.golden_answer,
                    context=context_text
                ),
                default_score=0
            )
            
        # 4. Citation Accuracy
        # If there are no verified citations, but it's an IDK, citation accuracy is 1.0
        # If generated answer has citations, what % are supported?
        if result.is_idk or len(result.verified_citations) == 0:
            cit_acc = 1.0
        else:
            supported = sum(1 for c in result.verified_citations if c.supported)
            cit_acc = supported / len(result.verified_citations)
            
        return MetricScores(
            correctness_score=correctness,
            faithfulness_score=float(faithfulness),
            retrieval_relevance=retrieval_rel,
            citation_accuracy=cit_acc,
        )

    def _run_llm_judge(self, system: str, user: str, default_score: int) -> int:
        try:
            raw = self._judge.complete(system=system, user=user)
            match = _SCORE_RE.search(raw)
            if match:
                return int(match.group(1))
            logger.warning(f"Judge output unparseable (defaulting to {default_score}): {raw!r}")
            return default_score
        except Exception as exc:
            logger.error(f"Judge LLM failed: {exc}")
            return default_score
