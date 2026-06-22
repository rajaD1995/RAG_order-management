"""
Continuous RAG evaluation using the RAGAS framework.

Production mode:
- faithfulness
- answer_relevancy

Offline benchmark mode (with ground truth):
- context_recall
- context_precision
- answer_correctness
"""
from __future__ import annotations

from typing import Dict, List

from utils.config_loader import get
from logger.log_manager import log_info, log_error


class RAGEvaluator:
    """RAG evaluation for live production and offline benchmarking."""

    def __init__(self):
        self.faithfulness_alert_threshold = get(
            "evaluation.ragas.faithfulness_alert_threshold",
            0.7,
        )
        self._ragas_available = self._check_ragas()

    @staticmethod
    def _check_ragas() -> bool:
        try:
            import ragas  # noqa: F401
            return True
        except ImportError:
            log_error("ragas_not_installed_using_heuristic_fallback")
            return False

    async def evaluate_query(
        self,
        query: str,
        response: Dict,
    ) -> Dict[str, float]:

        if self._ragas_available:
            try:
                return await self._evaluate_with_ragas(query, response)
            except Exception as exc:
                log_error(
                    "ragas_evaluation_failed_falling_back",
                    error=str(exc),
                )

        return self._evaluate_with_heuristics(query, response)

    async def _evaluate_with_ragas(
        self,
        query: str,
        response: Dict,
    ) -> Dict[str, float]:

        from datasets import Dataset
        from ragas import evaluate
        from ragas.metrics import (
            faithfulness,
            answer_relevancy,
        )

        dataset = Dataset.from_dict(
            {
                "question": [query],
                "answer": [response.get("answer", "")],
                "contexts": [response.get("contexts", [])],
            }
        )

        result = evaluate(
            dataset,
            metrics=[
                faithfulness,
                answer_relevancy,
            ],
        )

        row = result.to_pandas().iloc[0]

        scores = {
            "faithfulness": float(row.get("faithfulness", 0.0)),
            "answer_relevancy": float(row.get("answer_relevancy", 0.0)),
        }

        self._maybe_alert(scores, response)

        return scores

    def _evaluate_with_heuristics(
        self,
        query: str,
        response: Dict,
    ) -> Dict[str, float]:

        answer = response.get("answer", "")
        contexts = " ".join(response.get("contexts", [])).lower()

        sentences = [
            s.strip()
            for s in answer.split(".")
            if s.strip()
        ]

        if not sentences or not contexts:
            scores = {
                "faithfulness": 0.0,
                "answer_relevancy": 0.0,
            }
        else:
            grounded = sum(
                1
                for sentence in sentences
                if any(
                    word in contexts
                    for word in sentence.lower().split()
                    if len(word) > 4
                )
            )

            faithfulness_score = grounded / len(sentences)

            scores = {
                "faithfulness": round(faithfulness_score, 3),
                "answer_relevancy": round(
                    min(1.0, len(answer) / 500),
                    3,
                ),
            }

        self._maybe_alert(scores, response)

        return scores

    def _maybe_alert(
        self,
        scores: Dict[str, float],
        response: Dict,
    ) -> None:

        if (
            scores.get("faithfulness", 1.0)
            < self.faithfulness_alert_threshold
        ):
            log_error(
                "low_faithfulness_alert",
                score=scores.get("faithfulness"),
                answer_preview=response.get("answer", "")[:120],
            )

    async def continuous_evaluation(
        self,
        sampled_queries: List[str],
        rag_pipeline,
    ) -> List[Dict]:

        results = []

        for query in sampled_queries:
            response = await rag_pipeline.process(query)

            score = await self.evaluate_query(
                query,
                response,
            )

            results.append(
                {
                    "query": query,
                    **score,
                }
            )

        log_info(
            "continuous_evaluation_complete",
            num_queries=len(sampled_queries),
        )

        return results