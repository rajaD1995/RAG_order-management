"""
Continuous RAG evaluation using the RAGAS framework. Used both inline
(output guardrail alerts on low faithfulness) and offline (scheduled job
sampling recent queries to track quality trends over time).
"""
from __future__ import annotations

# ============================================================================
# 🎓 BEGINNER GUIDE — how do you know if a RAG system is actually good?
# ============================================================================
# You can't just "eyeball" whether an AI's answer is correct at scale —
# you need automated scoring. RAGAS is a library that scores a RAG
# answer along 4 dimensions, each 0.0-1.0:
#   - faithfulness:       Is the answer actually supported by the
#                          retrieved context, or did the model make
#                          something up that isn't in the source text?
#                          (This is the #1 hallucination check.)
#   - answer_relevancy:   Does the answer actually address the question
#                          asked, or did it wander off-topic?
#   - context_recall:     Did retrieval find ALL the information needed
#                          to answer, or did it miss something important?
#   - context_precision:  Of what retrieval DID return, how much of it
#                          was actually relevant/useful vs. noise?
#
# RAGAS itself typically uses ANOTHER LLM call to judge these scores
# (an "LLM-as-judge" pattern) — that's a real cost/latency tradeoff worth
# knowing for an interview: evaluation isn't free, which is why it
# usually runs offline/sampled rather than on every single live request.
#
# 🚀 PRODUCTION UPGRADE PATH — replacing the heuristic fallback with real RAGAS
#   This scaffold's environment didn't have network access to `pip install
#   ragas datasets`, so `_evaluate_with_heuristics()` is a crude stand-in
#   (it just checks if answer words literally appear in the context text —
#   NOT a real faithfulness measure, just enough to keep tests passing).
#   To switch to the real thing:
#     1. `pip install ragas datasets` (already listed in requirements.txt).
#     2. That's actually it — `_check_ragas()` auto-detects whether the
#        `ragas` package is importable and routes to `_evaluate_with_ragas`
#        instead of the heuristic automatically. No code changes needed.
#     3. RAGAS needs an LLM configured to act as the judge — by default it
#        uses OpenAI, so make sure `OPENAI_API_KEY` is set in your `.env`
#        even if your main chat LLM is Ollama/Anthropic.
#     4. Once real RAGAS is running, watch `faithfulness_alert_threshold`
#        in settings.yaml (default 0.7) — `_maybe_alert()` logs an error
#        whenever a live answer scores below it, which is what feeds the
#        "Low faithfulness" warning surfaced in guardrails/output_guardrail.py.
#     5. For ongoing quality tracking (not just per-request alerting), call
#        `continuous_evaluation()` on a schedule (e.g. a nightly cron job
#        or Airflow DAG) against a fixed set of representative test
#        questions, and store the results over time so you can see if a
#        prompt change or new document caused quality to regress.
# ============================================================================


from typing import Dict, List

from utils.config_loader import get
from logger.log_manager import log_info, log_error

class RAGEvaluator:
    """Comprehensive RAG evaluation using RAGAS and custom metrics."""

    def __init__(self):
        self.faithfulness_alert_threshold = get("evaluation.ragas.faithfulness_alert_threshold", 0.7)
        self._ragas_available = self._check_ragas()

    @staticmethod
    def _check_ragas() -> bool:
        try:
            import ragas  # noqa: F401

            return True
        except ImportError:
            log_error("ragas_not_installed_using_heuristic_fallback")
            return False

    async def evaluate_query(self, query: str, response: Dict) -> Dict[str, float]:
        """Evaluate a single query response. response = {'answer': str, 'contexts': List[str]}."""
        if self._ragas_available:
            return await self._evaluate_with_ragas(query, response)
        return self._evaluate_with_heuristics(query, response)

    async def _evaluate_with_ragas(self, query: str, response: Dict) -> Dict[str, float]:
        from datasets import Dataset
        from ragas import evaluate
        from ragas.metrics import answer_relevancy, context_precision, context_recall, faithfulness

        dataset = Dataset.from_dict(
            {
                "question": [query],
                "answer": [response["answer"]],
                "contexts": [response["contexts"]],
            }
        )
        result = evaluate(dataset, metrics=[faithfulness, answer_relevancy, context_recall, context_precision])
        scores = {k: float(v) for k, v in result.to_pandas().iloc[0].items() if k in
                  {"faithfulness", "answer_relevancy", "context_recall", "context_precision"}}
        self._maybe_alert(scores, response)
        return scores

    def _evaluate_with_heuristics(self, query: str, response: Dict) -> Dict[str, float]:
        """
        Cheap fallback when RAGAS isn't installed: approximate faithfulness
        as the fraction of answer sentences whose key terms appear in the
        retrieved contexts. Good enough for smoke tests, NOT a replacement
        for RAGAS in a real evaluation run.
        """
        answer = response.get("answer", "")
        contexts = " ".join(response.get("contexts", [])).lower()

        sentences = [s.strip() for s in answer.split(".") if s.strip()]
        if not sentences or not contexts:
            scores = {"faithfulness": 0.0, "answer_relevancy": 0.0, "context_recall": 0.0, "context_precision": 0.0}
        else:
            grounded = sum(1 for s in sentences if any(word in contexts for word in s.lower().split() if len(word) > 4))
            faithfulness_score = grounded / len(sentences)
            scores = {
                "faithfulness": round(faithfulness_score, 3),
                "answer_relevancy": round(min(1.0, len(answer) / 500), 3),
                "context_recall": round(faithfulness_score, 3),
                "context_precision": round(faithfulness_score, 3),
            }
        self._maybe_alert(scores, response)
        return scores

    def _maybe_alert(self, scores: Dict[str, float], response: Dict) -> None:
        if scores.get("faithfulness", 1.0) < self.faithfulness_alert_threshold:
            log_error("low_faithfulness_alert", score=scores.get("faithfulness"), answer_preview=response.get("answer", "")[:120])

    async def continuous_evaluation(self, sampled_queries: List[str], rag_pipeline) -> List[Dict]:
        """Run regular evaluation on a sampled test set; intended to be
        triggered by a scheduled job (e.g. Airflow/cron) hitting an admin
        endpoint, not on the request hot path."""
        results = []
        for query in sampled_queries:
            response = await rag_pipeline.process(query)
            score = await self.evaluate_query(query, response)
            results.append({"query": query, **score})
        log_info("continuous_evaluation_complete", num_queries=len(sampled_queries))
        return results
