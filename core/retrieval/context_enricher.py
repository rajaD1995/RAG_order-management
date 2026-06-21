"""
Parent-child context expansion: small, precise chunks win at retrieval
(high signal-to-noise), but the LLM often needs surrounding context to
answer well. This module expands a winning child chunk back out to its
parent (e.g. a customer-profile rollup chunk) before generation.
"""
from __future__ import annotations

# ============================================================================
# 🎓 BEGINNER GUIDE — "parent-child" chunking, explained
# ============================================================================
# There's a tension in chunking: SMALL chunks are better for SEARCH
# (a tightly focused chunk about just "Nextech's coil ID" scores higher
# for a query about that exact thing than a giant chunk mixing 10
# customers together), but LARGE chunks are better for the LLM's final
# ANSWER (more surrounding context = a more complete, accurate response).
#
# The "parent-child" pattern resolves this by keeping BOTH versions: a
# small, precise "child" chunk gets used for SEARCH and ranking, but once
# it wins, we swap in (or append) its larger "parent" chunk's text before
# handing it to the LLM for the actual answer generation. This file is
# that swap step — it runs AFTER retrieval/reranking has already decided
# which chunks are relevant, and BEFORE the prompt is built.
#
# In this codebase specifically: a single attribute cell like "Nextech |
# coil ID: 24" (from excel_loader.py) is the "child" — great for precise
# search — and the "customer_profile" rollup chunk (all of Nextech's
# attributes together) is the "parent" — giving the LLM the full picture
# instead of one isolated fact.
# ============================================================================


from typing import Dict, List, Optional

from logger.log_manager import log_info


class ContextEnricher:
    def __init__(self, vector_store):
        self.vector_store = vector_store

    def enrich(self, results: List[Dict]) -> List[Dict]:
        """
        For each result, if it has a parent_chunk_id in its metadata, fetch
        and attach the parent's text as additional context. For matrix
        Excel chunks, also pull the sibling 'customer_profile' chunk when
        a customer_name is present, since that gives the LLM the full
        picture instead of a single attribute.
        """
        enriched = []
        for result in results:
            metadata = result.get("metadata", {})
            entry = dict(result)
            entry["enriched_context"] = result["text"]

            customer_name = metadata.get("customer_name")
            chunk_type = metadata.get("chunk_type")
            if customer_name and chunk_type != "customer_profile":
                profile = self._fetch_customer_profile(customer_name)
                if profile:
                    entry["enriched_context"] = f"{result['text']}\n\n[Related profile]\n{profile}"

            enriched.append(entry)

        log_info("context_enriched", count=len(enriched))
        return enriched

    def _fetch_customer_profile(self, customer_name: str) -> Optional[str]:
        try:
            hits = self.vector_store.collection.get(
                where={"$and": [{"customer_name": customer_name}, {"chunk_type": "customer_profile"}]},
                limit=1,
            )
            docs = hits.get("documents") or []
            return docs[0] if docs else None
        except Exception:  # noqa: BLE001
            return None
