"""
Evaluation orchestration.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

from loguru import logger
from tqdm import tqdm

from config.settings import Settings
from src.evaluation.dataset import EvalTestCase, load_eval_dataset
from src.evaluation.metrics import Evaluator, MetricScores
from src.generation.llm_client import get_judge_client
from src.generation.pipeline import GenerationPipeline
from src.retrieval.retriever import HybridRetriever


@dataclass
class EvalResult:
    test_case: EvalTestCase
    query: str
    generated_answer: str
    is_idk: bool
    scores: MetricScores
    elapsed_ms: float


@dataclass
class EvalSummary:
    total_cases: int
    avg_correctness: float
    avg_faithfulness: float
    avg_retrieval_relevance: float
    avg_citation_accuracy: float
    avg_latency_ms: float
    idk_rate: float
    results: list[EvalResult]
    
    def to_markdown(self, strategy_name: str = "current") -> str:
        lines = [
            f"## Evaluation Report ({strategy_name})",
            f"- **Total Cases**: {self.total_cases}",
            f"- **Avg Correctness**: {self.avg_correctness:.2f} / 5.0",
            f"- **Avg Faithfulness**: {self.avg_faithfulness:.2%}",
            f"- **Avg Retrieval Relevance**: {self.avg_retrieval_relevance:.2%}",
            f"- **Avg Citation Accuracy**: {self.avg_citation_accuracy:.2%}",
            f"- **IDK Rate**: {self.idk_rate:.2%}",
            f"- **Avg Latency**: {self.avg_latency_ms:.0f} ms",
            ""
        ]
        return "\n".join(lines)


class EvaluationRunner:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.retriever = HybridRetriever.from_settings(settings)
        self.pipeline = GenerationPipeline.from_settings(settings)
        # We use the judge client for evaluation
        judge_client = get_judge_client(settings)
        self.evaluator = Evaluator(judge_client)

    def run(self, dataset_path: str | Path) -> EvalSummary:
        dataset = load_eval_dataset(dataset_path)
        logger.info(f"Running evaluation on {len(dataset)} test cases...")

        results: list[EvalResult] = []
        
        for case in tqdm(dataset, desc="Evaluating"):
            try:
                # 1. Retrieve & Generate
                retrieval_result = self.retriever.retrieve(case.query)
                gen_result = self.pipeline.generate(case.query, retrieval_result)
                
                # 2. Evaluate Metrics
                scores = self.evaluator.evaluate(case, gen_result)
                
                results.append(EvalResult(
                    test_case=case,
                    query=case.query,
                    generated_answer=gen_result.answer,
                    is_idk=gen_result.is_idk,
                    scores=scores,
                    elapsed_ms=gen_result.elapsed_ms,
                ))
                
                # Respect rate limits on free API tiers
                time.sleep(1)
                
            except Exception as e:
                logger.error(f"Failed on test case {case.id}: {e}")
                # Append a dummy zero-score result to penalize failures
                results.append(EvalResult(
                    test_case=case,
                    query=case.query,
                    generated_answer="ERROR",
                    is_idk=False,
                    scores=MetricScores(1, 0.0, 0, 0.0),
                    elapsed_ms=0.0
                ))

        return self._summarize(results)

    def _summarize(self, results: list[EvalResult]) -> EvalSummary:
        if not results:
            return EvalSummary(0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, [])
            
        n = len(results)
        
        avg_corr = sum(r.scores.correctness_score for r in results) / n
        avg_faith = sum(r.scores.faithfulness_score for r in results) / n
        avg_ret = sum(r.scores.retrieval_relevance for r in results) / n
        avg_cit = sum(r.scores.citation_accuracy for r in results) / n
        avg_lat = sum(r.elapsed_ms for r in results) / n
        idk_rate = sum(1 for r in results if r.is_idk) / n
        
        return EvalSummary(
            total_cases=n,
            avg_correctness=avg_corr,
            avg_faithfulness=avg_faith,
            avg_retrieval_relevance=avg_ret,
            avg_citation_accuracy=avg_cit,
            avg_latency_ms=avg_lat,
            idk_rate=idk_rate,
            results=results
        )
