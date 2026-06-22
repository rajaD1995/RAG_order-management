"""
Wraps the embedding model(s). Primary: BAAI/bge-large-en-v1.5 (local,
retrieval-optimized). Backup: OpenAI text-embedding-3-small, used if the
local model fails to load (e.g. constrained environments) or as an
explicit failover.
"""
from __future__ import annotations

# ============================================================================
# 🎓 BEGINNER GUIDE — what's an "embedding" and why two models?
# ============================================================================
# An embedding model turns text into a list of numbers (a "vector"), e.g.
# [0.02, -0.31, 0.88, ...]. Texts with similar MEANING end up with similar
# vectors. That's what lets us do "semantic search": embed the user's
# question, embed every document chunk, then find chunks whose vector is
# mathematically close to the question's vector (cosine similarity).
#
# Why a primary AND a backup model? `BAAI/bge-large-en-v1.5` runs locally
# (free, private, but needs the `sentence-transformers` library and some
# CPU/GPU). If that fails to load (e.g. you're on a constrained machine
# without the model downloaded), we fail over to OpenAI's hosted embedding
# API instead of crashing — see the try/except in `embed_batch`.
#
# New concept: `loop.run_in_executor(None, lambda: ...)`. The embedding
# model's `.encode()` call is SYNCHRONOUS (blocking) CPU-bound code, but
# this whole codebase is built around `async def` functions. If you just
# called `model.encode(...)` directly inside an async function, it would
# freeze the entire event loop (no other requests could be handled) until
# it finished. `run_in_executor` runs that blocking call on a separate
# thread pool instead, so the async event loop stays free to handle other
# users' requests while this one waits.
#
# New concept: asymmetric retrieval / instruction prefixes. `embed_query()`
# prepends "Represent this query for retrieving relevant documents: " to
# the user's question before embedding it, but documents are embedded
# plain (no prefix) in `embed_batch`. BGE-family models are TRAINED this
# way — queries and documents play different roles, so they're embedded
# with different "framing." Skipping this prefix on the query side is a
# common bug that quietly makes retrieval worse without throwing an error.
#
# 💼 INTERVIEW ANGLE — "How do you improve search latency here?"
#   - `device: cuda` in settings.yaml moves embedding onto a GPU (much
#     faster for batches than CPU).
#   - `batch_size` controls how many texts get embedded in a single model
#     call — bigger batches are more GPU-efficient up to a point.
#   - Cache embeddings for FREQUENT queries (the semantic cache in
#     cache/semantic_cache.py reuses cached embeddings exactly for this).
# ============================================================================


import asyncio
from typing import List, Optional

import numpy as np

from utils.config_loader import get
from logger.log_manager import log_error, log_info


class EmbeddingManager:
    def __init__(self):
        self.model_name = get("embedding.model_name", "BAAI/bge-small-en-v1.5")
        self.backup_model_name = get("embedding.backup_model_name", "text-embedding-3-small")
        self.batch_size = get("embedding.batch_size", 32)
        self.device = get("embedding.device", "cpu")
        self._model = None
        self._openai_client = None

    def _load_primary(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            log_info("loading_embedding_model", model=self.model_name)
            self._model = SentenceTransformer(self.model_name, device=self.device)
        return self._model

    def _load_backup_client(self):
        if self._openai_client is None:
            from openai import OpenAI

            self._openai_client = OpenAI()
        return self._openai_client

    async def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """Embed a batch of texts, using the local model and falling back
        to OpenAI on failure."""
        if not texts:
            return []
        try:
            model = self._load_primary()
            loop = asyncio.get_event_loop()
            embeddings: np.ndarray = await loop.run_in_executor(
                None, lambda: model.encode(texts, batch_size=self.batch_size, normalize_embeddings=True)
            )
            return embeddings.tolist()
        except Exception as exc:  # noqa: BLE001
            log_error("primary_embedding_failed_falling_back", error=str(exc))
            return await self._embed_backup(texts)

    async def _embed_backup(self, texts: List[str]) -> List[List[float]]:
        client = self._load_backup_client()
        loop = asyncio.get_event_loop()

        def _call():
            resp = client.embeddings.create(model=self.backup_model_name, input=texts)
            return [d.embedding for d in resp.data]

        return await loop.run_in_executor(None, _call)

    async def embed_query(self, query: str) -> List[float]:
        """
        BGE models recommend an instruction prefix for queries (asymmetric
        retrieval): documents are embedded plain, queries get a prefix.
        """
        prefixed = f"Represent this query for retrieving relevant documents: {query}"
        result = await self.embed_batch([prefixed])
        return result[0] if result else []
