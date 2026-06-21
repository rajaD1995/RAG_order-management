"""
Topic denial: keep the assistant scoped to order management, customer
specifications, and Oracle EBS data. Uses a fast keyword/embedding
similarity check rather than an extra LLM call, to keep latency low.
"""
from __future__ import annotations

from typing import List

from utils.config_loader import get
from logger.log_manager import log_info

ALLOWED_TOPIC_SEEDS = [
    "order status",
    "customer specification",
    "coil id",
    "pack code",
    "order entry",
    "oracle ebs",
    "shipment",
    "purchase order",
    "invoice",
    "customer attribute",
    "department",
]

BLOCKED_KEYWORDS = [
    "weather",
    "joke",
    "recipe",
    "sports score",
    "politic",
    "stock price",
    "movie recommendation",
]


class ContentFilter:
    def __init__(self, embedding_manager=None, similarity_threshold: float = 0.55):
        # embedding_manager is optional; if provided, enables semantic topic
        # matching instead of pure keyword matching.
        self.embedding_manager = embedding_manager
        self.similarity_threshold = similarity_threshold

    async def is_allowed_topic(self, query: str) -> bool:
        lowered = query.lower()

        if any(kw in lowered for kw in BLOCKED_KEYWORDS):
            log_info("topic_denied_blocklist", query=query)
            return False

        if any(seed in lowered for seed in ALLOWED_TOPIC_SEEDS):
            return True

        if self.embedding_manager is not None:
            return await self._semantic_check(query)

        # Default: permissive for anything not explicitly blocked, since
        # keyword coverage alone will have false negatives on legitimate
        # order-management phrasing we haven't enumerated.
        return True

    async def _semantic_check(self, query: str) -> bool:
        import numpy as np

        query_emb = np.array(await self.embedding_manager.embed_query(query))
        seed_embs = await self.embedding_manager.embed_batch(ALLOWED_TOPIC_SEEDS)

        def cosine(a, b):
            b = np.array(b)
            return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))

        max_sim = max(cosine(query_emb, e) for e in seed_embs) if seed_embs else 0.0
        allowed = max_sim >= self.similarity_threshold
        if not allowed:
            log_info("topic_denied_semantic", query=query, max_similarity=max_sim)
        return allowed
