"""
Multi-stage retrieval pipeline:
  1. Query expansion (optional, via QueryTranslator)
  2. Parallel BM25 + vector search (top-50 each)
  3. Reciprocal Rank Fusion to merge the two ranked lists
  4. Cross-encoder reranking of the fused top-50 -> top-k
  5. Parent-child context enrichment on the final results
"""
from __future__ import annotations

# ============================================================================
# 🎓 BEGINNER GUIDE — this is the heart of "search quality"
# ============================================================================
# Two very different search techniques are combined here:
#   - BM25 (core/retrieval/bm25_index.py): keyword/lexical search. Great
#     at finding EXACT codes/IDs (a coil ID like "dff" or an order number)
#     because it doesn't care about "meaning," just word overlap.
#   - Vector/semantic search (core/retrieval/vector_store.py): finds text
#     with similar MEANING even if the exact words differ (e.g. "coil
#     identifier" would still find a chunk that says "coil ID").
# Neither alone is enough — BM25 misses paraphrases, vector search
# sometimes misses exact codes. So we run BOTH and merge ("fuse") the two
# ranked lists with RRF (Reciprocal Rank Fusion, see `_reciprocal_rank_fusion`
# below) before handing the merged list to a cross-encoder reranker for a
# final, more expensive but more accurate re-score.
#
# New concept: `asyncio.gather`. `await asyncio.gather(coro1, coro2)` runs
# both coroutines CONCURRENTLY and waits for both to finish — this is why
# BM25 search and vector search happen at the same time instead of one
# after the other, cutting retrieval latency roughly in half.
#
# 💼 INTERVIEW ANGLE — "How do you improve retrieval/search quality?"
#   Layered answer, in order of what this file already does:
#     1. Hybrid search (lexical + semantic) instead of just one.
#     2. RRF fusion to merge differently-scaled rankings fairly (BM25
#        scores and cosine similarity scores are NOT on the same scale,
#        so you can't just average them — RRF uses RANK POSITION instead
#        of raw score, which sidesteps that problem entirely).
#     3. Cross-encoder reranking: a cheap retriever (BM25/vector) narrows
#        ~thousands of chunks down to ~50 candidates FAST, then a slower,
#        much more accurate cross-encoder model re-scores just those 50.
#        This "retrieve cheap, rerank precise" two-stage pattern is the
#        standard answer to "how do you balance speed and accuracy".
#     4. Query expansion (core/retrieval/query_translator.py): generating
#        a few alternate phrasings of the question improves recall for
#        questions worded differently than the source document.
#     5. Metadata filtering (the `filters` param, e.g. customer_name,
#        department) — let the user narrow the search space BEFORE
#        running expensive similarity search, which improves both
#        accuracy (less noise) and latency (smaller search space).
#
# 💼 INTERVIEW ANGLE — "How do you reduce latency?"
#   - `asyncio.gather` for BM25+vector search (parallel, not sequential).
#   - Cap `top_k_to_rerank` (default 50) — reranking is the slow step;
#     reranking 50 candidates is fast, reranking 5,000 would not be.
#   - Cache hits skip this entire file (see cache/cache_manager.py) —
#     the fastest retrieval is the one you don't have to run at all.
#   - Embeddings can run on GPU (`embedding.device: cuda` in settings.yaml).
#
# 🚀 PRODUCTION UPGRADE PATH
#   - Add GraphRAG here for multi-hop relationship questions ("which
#     customers share the same coil supplier as Nextech?") that plain
#     chunk retrieval can't answer well — build an entity/relationship
#     graph (e.g. with Neo4j) during ingestion, and add a third retrieval
#     branch alongside BM25/vector that queries the graph for structured
#     relationship questions, then fuse all three result lists in
#     `_reciprocal_rank_fusion`. This is intentionally NOT built yet
#     (it's the spec's Phase 5 / "Advanced Extensions" item) — this class
#     is the clean seam to add it: just add a `self.graph_retriever` and
#     one more branch in `retrieve()`.
# ============================================================================


import asyncio
from typing import Dict, List, Optional

from core.retrieval.bm25_index import BM25Index
from core.retrieval.context_enricher import ContextEnricher
from core.retrieval.embedding import EmbeddingManager
from core.retrieval.query_translator import QueryTranslator
from core.retrieval.reranker import CrossEncoderReranker
from core.retrieval.vector_store import ChromaVectorStore
from utils.config_loader import get
from utils.exception_handler import RetrievalError
from logger.log_manager import log_info


class HybridRetriever:
    """Combine BM25, Vector, and RRF for optimal retrieval."""

    def __init__(
        self,
        vector_store: ChromaVectorStore,
        bm25_index: BM25Index,
        embedding_manager: EmbeddingManager,
        reranker: Optional[CrossEncoderReranker] = None,
        query_translator: Optional[QueryTranslator] = None,
    ):
        self.vector_store = vector_store
        self.bm25_index = bm25_index
        self.embedding_manager = embedding_manager
        self.reranker = reranker or CrossEncoderReranker()
        self.query_translator = query_translator or QueryTranslator()
        self.context_enricher = ContextEnricher(vector_store)
        self.bm25_weight = get("retrieval.hybrid_search.bm25_weight", 0.4)
        self.vector_weight = get("retrieval.hybrid_search.vector_weight", 0.6)
        self.top_k_to_rerank = get("retrieval.top_k_to_rerank", 50)

    async def retrieve(self, query: str, top_k: int = 5, filters: Optional[Dict] = None) -> List[Dict]:
        try:
            queries = await self.query_translator.expand(query)

            bm25_results, vector_results = await asyncio.gather(
                self._bm25_search(queries, k=self.top_k_to_rerank),
                self._vector_search(queries, k=self.top_k_to_rerank, filters=filters),
            )

            fused = self._reciprocal_rank_fusion([bm25_results, vector_results])
            reranked = await self.reranker.rerank(query, fused[: self.top_k_to_rerank], top_k=top_k)
            enriched = self.context_enricher.enrich(reranked)

            log_info("retrieval_complete", query=query, num_results=len(enriched))
            return enriched
        except Exception as exc:  # noqa: BLE001
            raise RetrievalError(f"Retrieval failed for query '{query}': {exc}") from exc

    async def _bm25_search(self, queries: List[str], k: int) -> List[Dict]:
        merged: Dict[str, Dict] = {}
        for q in queries:
            for hit in self.bm25_index.search(q, top_k=k):
                existing = merged.get(hit["chunk_id"])
                if not existing or hit["score"] > existing["score"]:
                    merged[hit["chunk_id"]] = hit
        return sorted(merged.values(), key=lambda h: h["score"], reverse=True)[:k]

    async def _vector_search(self, queries: List[str], k: int, filters: Optional[Dict]) -> List[Dict]:
        merged: Dict[str, Dict] = {}
        for q in queries:
            embedding = await self.embedding_manager.embed_query(q)
            for hit in self.vector_store.query(embedding, top_k=k, where=filters):
                existing = merged.get(hit["chunk_id"])
                if not existing or hit["score"] > existing["score"]:
                    merged[hit["chunk_id"]] = hit
        return sorted(merged.values(), key=lambda h: h["score"], reverse=True)[:k]

    def _reciprocal_rank_fusion(self, result_lists: List[List[Dict]], k_constant: int = 60) -> List[Dict]:
        """
        RRF score for a doc = sum over lists of 1 / (k_constant + rank).
        Robust to the different score scales of BM25 vs. cosine similarity.

        🎓 Why this formula? `1 / (k_constant + rank)` turns a document's
        POSITION in a ranked list (1st, 2nd, 3rd...) into a score, ignoring
        the raw BM25/cosine score entirely. A document ranked #1 in BOTH
        lists gets a much bigger combined score than one ranked #1 in only
        one list — that's the "fusion" part. `k_constant` (60 is a common
        default from the original RRF paper) softens how much rank #1 is
        favored over rank #2, #3, etc. — without it, the gap between #1 and
        #2 would dominate the whole score.
        """
        rrf_scores: Dict[str, float] = {}
        doc_lookup: Dict[str, Dict] = {}

        weights = [self.bm25_weight, self.vector_weight]
        for list_idx, results in enumerate(result_lists):
            weight = weights[list_idx] if list_idx < len(weights) else 1.0
            for rank, doc in enumerate(results):
                cid = doc["chunk_id"]
                doc_lookup[cid] = doc
                rrf_scores[cid] = rrf_scores.get(cid, 0.0) + weight * (1.0 / (k_constant + rank + 1))

        ranked_ids = sorted(rrf_scores.keys(), key=lambda cid: rrf_scores[cid], reverse=True)
        fused = []
        for cid in ranked_ids:
            doc = dict(doc_lookup[cid])
            doc["rrf_score"] = rrf_scores[cid]
            fused.append(doc)
        return fused
