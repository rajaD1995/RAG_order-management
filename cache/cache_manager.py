"""
Multi-layer caching: Semantic + Exact Match. Checked in that order before
falling through to the full retrieval/generation pipeline. Also exposes
event-driven invalidation hooks for document updates and Oracle data
changes.
"""
from __future__ import annotations

# ============================================================================
# 🎓 BEGINNER GUIDE — why TWO cache layers?
# ============================================================================
# Caching means: "if we already know the answer to this, don't redo all
# the expensive work (retrieval + reranking + LLM generation) again —
# just return the saved answer." Two different caches here catch two
# different situations:
#
#   1. EXACT-MATCH cache (Redis key = hash of the exact query text): catches
#      the SAME question asked again, word-for-word ("What is Nextech's
#      coil ID?" twice). Cheap to check, but misses anything even slightly
#      reworded.
#   2. SEMANTIC cache (cache/semantic_cache.py): catches DIFFERENTLY-WORDED
#      questions that mean the same thing ("What's Nextech's coil ID?" vs
#      "Tell me Nextech's coil ID") by comparing EMBEDDING similarity
#      instead of exact text. More expensive to check (needs an embedding
#      call) but catches far more repeat questions in practice.
#
# We check semantic FIRST, then exact-match, because semantic is the
# higher-value/more-likely hit, and we don't actually save a redundant
# embedding call by checking exact-match first (the embedding is needed
# for the semantic check regardless — see chat.py's pipeline order).
#
# 💼 INTERVIEW ANGLE — "How do you design caching for an LLM system?"
#   - Different TTLs for different data volatility: `ttl_seconds_static`
#     (24h, e.g. customer spec answers — rarely change) vs.
#     `ttl_seconds_dynamic` (5 min, e.g. live order status — changes
#     constantly). Caching a live order status for 24 hours would show
#     stale data; caching nothing at all would hammer Oracle EBS on every
#     identical request.
#   - EVENT-DRIVEN invalidation, not just TTL expiry: `invalidate_by_source()`
#     gets called when a document changes (see file_watcher.py), so a
#     cached answer based on OLD document content doesn't keep being
#     served just because its TTL hasn't expired yet. TTL alone is a
#     safety net; event-driven invalidation is what keeps the cache
#     actually correct most of the time.
#   - Cache hit-rate is a real production metric — see
#     core/evaluation/metric_collector.py — because it directly measures
#     how much LLM cost/latency you're saving.
#
# 🚀 PRODUCTION UPGRADE PATH
#   `invalidate_by_source()` currently flushes the ENTIRE exact-match cache
#   namespace on any document change, because individual entries don't
#   track which source document they came from. For finer-grained
#   invalidation (only clear cache entries actually affected by the
#   changed file), store `source_paths: [...]` alongside each cached
#   response and only delete entries whose sources include the changed
#   path.
# ============================================================================


import json
from typing import Any, Dict, Optional

from cache.semantic_cache import SemanticCache
from utils.config_loader import get
from utils.helpers import stable_hash
from logger.log_manager import log_info

_EXACT_PREFIX = "exact_cache:"


class CacheManager:
    """Multi-layer caching: Semantic + Exact Match + Embedding."""

    def __init__(self, redis_client, embedding_manager):
        self.redis = redis_client
        self.semantic_cache = SemanticCache(redis_client, embedding_manager)
        self.exact_match_enabled = get("cache.exact_match_cache.enabled", True)
        self.ttl_static = get("cache.exact_match_cache.ttl_seconds_static", 86400)
        self.ttl_dynamic = get("cache.exact_match_cache.ttl_seconds_dynamic", 300)

    async def get_response(self, query: str, user_id: str, is_dynamic: bool = False) -> Optional[Dict[str, Any]]:
        """Check semantic cache first, then exact match."""
        # semantic_hit = await self.semantic_cache.lookup(query)
        # if semantic_hit:
        #     return semantic_hit["response"]

        # exact_hit = await self._exact_lookup(query)

        exact_hit = await self._exact_lookup(query)
        if exact_hit:
            return exact_hit
        semantic_hit = await self.semantic_cache.lookup(query)
        if semantic_hit:
            return semantic_hit["response"]

        if exact_hit:
            log_info("exact_cache_hit", user_id=user_id)
            return exact_hit

        return None

    async def store_response(self, query: str, response: Dict[str, Any], is_dynamic: bool = False) -> None:
        await self.semantic_cache.store(query, response)
        await self._exact_store(query, response, is_dynamic)

    async def _exact_lookup(self, query: str) -> Optional[Dict[str, Any]]:
        if not self.exact_match_enabled:
            return None
        key = self._exact_key(query)
        raw = await self.redis.get(key)
        return json.loads(raw) if raw else None

    async def _exact_store(self, query: str, response: Dict[str, Any], is_dynamic: bool) -> None:
        if not self.exact_match_enabled:
            return
        ttl = self.ttl_dynamic if is_dynamic else self.ttl_static
        key = self._exact_key(query)
        await self.redis.set(key, json.dumps(response), ex=ttl)

    async def invalidate_by_source(self, source_path: str) -> None:
        """Event-driven invalidation when a document is updated/deleted.
        Since exact/semantic caches don't track source lineage per entry
        in this minimal implementation, we flush the exact-match namespace
        on document changes; semantic cache entries expire via TTL.
        For finer-grained invalidation, store source_path alongside each
        cache entry and selectively delete matching keys."""
        cursor = 0
        pattern = f"{_EXACT_PREFIX}*"
        while True:
            cursor, keys = await self.redis.scan(cursor, match=pattern, count=100)
            if keys:
                await self.redis.delete(*keys)
            if cursor == 0:
                break
        log_info("cache_invalidated", source=source_path)

    @staticmethod
    def _exact_key(query: str) -> str:
        return f"{_EXACT_PREFIX}{stable_hash(query.lower().strip())}"
