"""
Cross-encoder reranking: BM25/vector retrieval (stage 1) gets us the
top-50 candidates cheaply; this model re-scores (query, passage) pairs
jointly for much higher precision before we take the top-5.
"""
from __future__ import annotations

# ============================================================================
# 🎓 BEGINNER GUIDE
# ============================================================================
# A cross-encoder is a different KIND of model from the embedding model in
# embedding.py. An embedding model looks at the query and a document
# SEPARATELY and turns each into a vector independently — fast, but it
# can miss subtle relevance signals because the two texts never "see" each
# other. A cross-encoder feeds the query AND a candidate chunk into the
# model TOGETHER (as one combined input) and outputs a single relevance
# score for that exact pair. Much more accurate, but much slower — you
# can't precompute it ahead of time the way you can precompute document
# embeddings, because the score depends on BOTH texts together.
#
# That's why this is stage 2, not stage 1: cheap retrieval (BM25 + vector)
# narrows thousands of chunks down to ~50 candidates first; THEN this
# slower, more accurate model re-scores only those 50. Running a
# cross-encoder over an entire corpus would be far too slow for a
# real-time chat response.
#
# 💼 INTERVIEW ANGLE — "Why not just always use the more accurate model?"
#   Because cross-encoders don't scale: scoring N documents against 1
#   query takes N forward passes through the model, with no way to
#   precompute anything in advance. Embeddings, by contrast, can be
#   computed once at indexing time and reused for every future query —
#   that's the speed/accuracy tradeoff this two-stage design is built
#   around, and it's a very common system-design interview question
#   ("design a search engine" / "design a RAG system").
# ============================================================================


import asyncio
from typing import Dict, List

from utils.config_loader import get
from logger.log_manager import log_info


class CrossEncoderReranker:
    def __init__(self):
        self.model_name = get("retrieval.reranker.model_name", "BAAI/bge-reranker-large")
        self.enabled = get("retrieval.reranker.enabled", True)
        self._model = None

    def _load(self):
        if self._model is None:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self.model_name)
        return self._model

    async def rerank(self, query: str, candidates: List[Dict], top_k: int = 5) -> List[Dict]:
        if not self.enabled or not candidates:
            return candidates[:top_k]

        model = self._load()
        pairs = [[query, c["text"]] for c in candidates]

        loop = asyncio.get_event_loop()
        scores = await loop.run_in_executor(None, lambda: model.predict(pairs))

        for candidate, score in zip(candidates, scores):
            candidate["rerank_score"] = float(score)

        reranked = sorted(candidates, key=lambda c: c["rerank_score"], reverse=True)
        log_info("reranked_candidates", input_count=len(candidates), output_count=min(top_k, len(reranked)))
        return reranked[:top_k]
