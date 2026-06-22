"""
BM25 lexical index, the 'exact match' half of hybrid search — strong for
queries containing exact codes/IDs like coil IDs or pack codes that
embeddings can under-weight.
"""
from __future__ import annotations

# ============================================================================
# 🎓 BEGINNER GUIDE
# ============================================================================
# BM25 is a classic (pre-AI, 1990s-era) keyword-ranking algorithm — the
# same family of algorithm traditional search engines used before
# embeddings existed. It scores a document based on: how many times a
# query word appears in it (term frequency), but with diminishing returns
# (the 10th occurrence of a word matters much less than the 1st), and how
# RARE that word is across the whole document set (a rare word matching
# is a much stronger signal than a common word like "the" matching).
#
# Why still use something this old in an "AI" system? Because it's
# extremely good at EXACT matches — a coil ID like "dff" or an order
# number isn't really about "meaning," it's about matching that exact
# token. An embedding model might rate a chunk containing a DIFFERENT
# coil ID as "similar" because the surrounding sentence structure looks
# alike — BM25 won't make that mistake, since it cares about the literal
# word/token.
#
# 💼 INTERVIEW ANGLE — "Why hybrid search instead of just vectors?"
#   This file IS the answer: vector search alone tends to under-perform on
#   queries containing exact identifiers, codes, IDs, or rare technical
#   terms, because embeddings are optimized for semantic similarity, not
#   exact-token recall. Combining BM25 + vector (see hybrid_retriever.py)
#   covers both failure modes.
# ============================================================================


from typing import Dict, List

from rank_bm25 import BM25Okapi

from models.data_models import Chunk
from logger.log_manager import log_info


def _tokenize(text: str) -> List[str]:
    return text.lower().split()


class BM25Index:
    def __init__(self):
        self._chunks: Dict[str, Chunk] = {}
        self._corpus_ids: List[str] = []
        self._bm25: BM25Okapi | None = None

    def add_documents(self, chunks: List[Chunk]) -> None:
        for chunk in chunks:
            self._chunks[chunk.chunk_id] = chunk
        self._rebuild()
        log_info("bm25_index_updated", total_docs=len(self._chunks))

    def _rebuild(self) -> None:
        self._corpus_ids = list(self._chunks.keys())
        tokenized = [_tokenize(self._chunks[cid].text) for cid in self._corpus_ids]
        self._bm25 = BM25Okapi(tokenized) if tokenized else None

    def search(self, query: str, top_k: int = 50) -> List[Dict]:
        if self._bm25 is None:
            return []
        scores = self._bm25.get_scores(_tokenize(query))
        ranked = sorted(zip(self._corpus_ids, scores), key=lambda x: x[1], reverse=True)[:top_k]
        return [
            {"chunk_id": cid, "text": self._chunks[cid].text, "score": float(score), "metadata": self._chunks[cid].metadata}
            for cid, score in ranked
            if score > 0
        ]

    def remove_by_source(self, source_path: str) -> None:
        to_remove = [cid for cid, c in self._chunks.items() if c.source_path == source_path]
        for cid in to_remove:
            del self._chunks[cid]
        self._rebuild()

    def delete_document(self, document_name: str) -> None:
        to_remove = [
            cid
            for cid, chunk in self._chunks.items()
            if chunk.source_document == document_name
        ]

        for cid in to_remove:
            del self._chunks[cid]

        self._rebuild()

        log_info(
            "bm25_document_deleted",
            document=document_name,
            removed_chunks=len(to_remove)
        )
