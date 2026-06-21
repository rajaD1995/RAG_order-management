"""Unit tests for core/retrieval/hybrid_retriever.py — focused on the
deterministic RRF fusion logic, which doesn't require any model loading."""
from __future__ import annotations

from unittest.mock import MagicMock

from core.retrieval.hybrid_retriever import HybridRetriever


def _make_retriever() -> HybridRetriever:
    return HybridRetriever(
        vector_store=MagicMock(),
        bm25_index=MagicMock(),
        embedding_manager=MagicMock(),
        reranker=MagicMock(),
        query_translator=MagicMock(),
    )


def test_rrf_prefers_docs_ranked_highly_in_both_lists():
    retriever = _make_retriever()
    bm25_results = [
        {"chunk_id": "a", "text": "a", "score": 5.0},
        {"chunk_id": "b", "text": "b", "score": 4.0},
        {"chunk_id": "c", "text": "c", "score": 3.0},
    ]
    vector_results = [
        {"chunk_id": "b", "text": "b", "score": 0.9},
        {"chunk_id": "a", "text": "a", "score": 0.8},
        {"chunk_id": "d", "text": "d", "score": 0.7},
    ]

    fused = retriever._reciprocal_rank_fusion([bm25_results, vector_results])
    fused_ids = [doc["chunk_id"] for doc in fused]

    # "a" and "b" both appear near the top of both lists, so they should
    # outrank "c" and "d", which only appear in one list each.
    assert fused_ids.index("a") < fused_ids.index("c")
    assert fused_ids.index("b") < fused_ids.index("d")


def test_rrf_handles_empty_lists():
    retriever = _make_retriever()
    assert retriever._reciprocal_rank_fusion([[], []]) == []
