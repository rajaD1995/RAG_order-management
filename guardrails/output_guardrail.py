"""
Output guardrail pipeline: hallucination/faithfulness checking, toxicity
filtering, data-leakage prevention (PII/secrets regex), and a source
citation requirement, run on the generated answer before it's returned.
"""
from __future__ import annotations

# ============================================================================
# 🎓 BEGINNER GUIDE — checking the AI's OWN answer before showing it
# ============================================================================
# input_guardrail.py checks what the USER sent in; this file checks what
# the LLM sent BACK, before it reaches the user. Four checks here:
#   1. Data leakage: regex-scans the generated answer itself for things
#      like credit card numbers — the LLM could echo something sensitive
#      back from the retrieved context even if the user never typed it.
#   2. Toxicity: a (very basic, swap for a real model in production)
#      check that the answer isn't rude/inappropriate.
#   3. Citation requirement: order-management answers should always cite
#      a source document — if the answer doesn't contain "Source:", that's
#      a signal the model might be answering from its own "knowledge"
#      instead of the retrieved context, which is exactly what we DON'T
#      want in a RAG system (the system prompt instructs citing sources;
#      this is the automated check that it actually did).
#   4. Faithfulness (via RAGAS, see core/evaluation/rag_evaluator.py): the
#      closest thing to an automated hallucination detector — does the
#      answer's content actually match what's in the retrieved chunks?
#
# Note this returns WARNINGS rather than hard-blocking the response by
# default (`blocked` stays False even on a low faithfulness score) — a
# deliberate design choice to surface uncertainty to the user/UI rather
# than silently refusing to answer. Whether to hard-block on guardrail
# failures vs. just warn is a genuine product decision, not a purely
# technical one — discuss this tradeoff explicitly if asked in an
# interview ("would you rather show a possibly-wrong answer with a
# warning, or refuse to answer at all?").
# ============================================================================


import re
from typing import Dict, List, Optional

from guardrails.pii_detector import PIIDetector
from logger.log_manager import log_info, log_warning
from utils.config_loader import get

_LEAKAGE_PATTERNS = {
    "CREDIT_CARD": re.compile(r"\b(?:\d[ -]*?){13,16}\b"),
    "SSN": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    "API_KEY": re.compile(r"\b(sk-|api[_-]?key[:=])\S+", re.I),
}

# A minimal local toxicity wordlist as a fast pre-filter; swap in the
# Perspective API call (see _check_toxicity) for production-grade scoring.
_TOXIC_TERMS = {"idiot", "stupid", "shut up"}


class OutputGuardrail:
    def __init__(self, pii_detector: Optional[PIIDetector] = None, rag_evaluator=None):
        self.pii_detector = pii_detector or PIIDetector()
        self.rag_evaluator = rag_evaluator  # injected: core.evaluation.rag_evaluator.RAGEvaluator
        self.faithfulness_threshold = get("evaluation.ragas.faithfulness_alert_threshold", 0.7)

    async def validate(self, query: str, answer: str, context_chunks: List[Dict]) -> Dict:
        """
        Returns a dict: {"answer": sanitized_answer, "warnings": [...],
        "blocked": bool}. The caller decides whether to surface warnings
        or substitute a safe fallback message when blocked=True.
        """
        warnings: List[str] = []

        leaked = self._detect_leakage(answer)
        if leaked:
            answer = self._redact_leakage(answer)
            warnings.append(f"Redacted potential data leakage: {', '.join(leaked)}")

        if self._check_toxicity(answer):
            warnings.append("Toxicity flagged in generated answer")
            log_warning("output_toxicity_flagged", query=query)

        if not self._has_citation(answer, context_chunks):
            warnings.append("Answer is missing a source citation")

        blocked = False
        if self.rag_evaluator is not None and context_chunks:
            scores = await self.rag_evaluator.evaluate_query(
                query, {"answer": answer, "contexts": [c.get("text", "") for c in context_chunks]}
            )
            if scores.get("faithfulness", 1.0) < self.faithfulness_threshold:
                warnings.append("Low faithfulness score — answer may not be fully grounded in sources")
                blocked = False  # surface as a warning rather than a hard block by default

        log_info("output_validated", query=query, num_warnings=len(warnings), blocked=blocked)
        return {"answer": answer, "warnings": warnings, "blocked": blocked}

    @staticmethod
    def _detect_leakage(text: str) -> List[str]:
        found = []
        for label, pattern in _LEAKAGE_PATTERNS.items():
            if pattern.search(text):
                found.append(label)
        return found

    @staticmethod
    def _redact_leakage(text: str) -> str:
        for label, pattern in _LEAKAGE_PATTERNS.items():
            text = pattern.sub(f"[{label}_REDACTED]", text)
        return text

    @staticmethod
    def _check_toxicity(text: str) -> bool:
        lowered = text.lower()
        return any(term in lowered for term in _TOXIC_TERMS)

    @staticmethod
    def _has_citation(answer: str, context_chunks: List[Dict]) -> bool:
        if not context_chunks:
            return True  # nothing to cite, e.g. an "I don't know" answer
        return "Source:" in answer or "source:" in answer.lower()
