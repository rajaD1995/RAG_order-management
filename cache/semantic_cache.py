"""
L1 cache: semantic similarity matching. Stores (embedding, response) pairs
in Redis and, on a new query, checks cosine similarity against recently
cached embeddings before falling through to exact-match cache or the full
RAG pipeline.

Note: for >a few thousand cached entries, replace the linear scan in
`lookup` with Redis's vector search (RediSearch/RedisVL) or a small
in-memory ANN index refreshed periodically from Redis.
"""
from __future__ import annotations

# ============================================================================
# 🎓 BEGINNER GUIDE
# ============================================================================
# This stores {question_embedding, answer} pairs in Redis. On a new query,
# we embed it and compare its vector against every cached embedding using
# COSINE SIMILARITY (a number from -1 to 1 measuring how aligned two
# vectors are; 1.0 = identical direction = "same meaning"). If the best
# match is above `similarity_threshold` (0.85 default), we treat it as
# "close enough" to be the same question and reuse the cached answer
# instead of re-running the whole RAG pipeline.
#
# 🚀 PRODUCTION UPGRADE PATH (flagged honestly in the code, not hidden)
#   The `lookup()` method does a LINEAR SCAN — it loops over every cached
#   entry and computes similarity one at a time. That's fine for a few
#   hundred cached queries, but won't scale to tens of thousands. At that
#   point, replace the manual loop with a real vector index: RediSearch /
#   RedisVL can do this similarity search INSIDE Redis itself (much
#   faster), or maintain a small in-memory ANN index (e.g. using the same
#   ChromaDB instance already used for documents, just a separate
#   collection) that gets refreshed periodically from Redis.
# ============================================================================


import json
from typing import Any, Dict, List, Optional

import numpy as np

from utils.config_loader import get
from logger.log_manager import log_info

_INDEX_KEY = "semantic_cache:index"  # set of cache entry keys
_ENTRY_PREFIX = "semantic_cache:entry:"


class SemanticCache:
    def __init__(self, redis_client, embedding_manager):
        self.redis = redis_client
        self.embedding_manager = embedding_manager
        self.threshold = get("cache.semantic_cache.similarity_threshold", 0.98)
        self.ttl = get("cache.semantic_cache.ttl_seconds", 3600)
        self.enabled = get("cache.semantic_cache.enabled", True)

    async def lookup(self, query: str) -> Optional[Dict[str, Any]]:
        if not self.enabled:
            return None

        query_embedding = np.array(await self.embedding_manager.embed_query(query))
        entry_keys = await self.redis.smembers(_INDEX_KEY)

        best_score = 0.0
        best_entry: Optional[Dict[str, Any]] = None
        for key in entry_keys:
            raw = await self.redis.get(key)
            if raw is None:
                await self.redis.srem(_INDEX_KEY, key)
                continue
            entry = json.loads(raw)
            cached_embedding = np.array(entry["embedding"])
            score = self._cosine_similarity(query_embedding, cached_embedding)
            if score > best_score:
                best_score = score
                best_entry = entry

        if best_entry and best_score >= self.threshold and len(query.split()) > 3:
            log_info("semantic_cache_hit", similarity=best_score)
            return {"response": best_entry["response"], "similarity": best_score}
        return None

    async def store(self, query: str, response: Dict[str, Any]) -> None:
        if not self.enabled:
            return
        embedding = await self.embedding_manager.embed_query(query)
        key = f"{_ENTRY_PREFIX}{hash(query)}"
        payload = json.dumps({"query": query, "embedding": embedding, "response": response})
        await self.redis.set(key, payload, ex=self.ttl)
        await self.redis.sadd(_INDEX_KEY, key)

    @staticmethod
    def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
        denom = (np.linalg.norm(a) * np.linalg.norm(b)) + 1e-9
        return float(np.dot(a, b) / denom)
