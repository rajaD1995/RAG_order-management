"""
Query expansion: generate alternative phrasings of the user's question to
improve recall in both BM25 and vector search. Falls back to the original
query alone if the LLM call fails (never block retrieval on this step).
"""
from __future__ import annotations

from typing import List

from utils.config_loader import get, get_prompts
from logger.log_manager import log_error, log_info


class QueryTranslator:
    def __init__(self, llm_generator=None):
        # Injected lazily to avoid a hard circular import with generation layer.
        self.llm_generator = llm_generator
        self.enabled = get("retrieval.query_expansion.enabled", True)
        self.num_variants = get("retrieval.query_expansion.num_variants", 3)

    async def expand(self, query: str) -> List[str]:
        """Return [original_query, variant_1, variant_2, ...]."""
        variants = [query]
        if not self.enabled or self.llm_generator is None:
            return variants

        try:
            prompt_template = get_prompts().get("query_expansion_prompt", "")
            prompt = prompt_template.format(num_variants=self.num_variants, query=query)
            raw = await self.llm_generator.generate_raw(prompt, temperature=0.5, max_tokens=200)
            extra = [line.strip("- ").strip() for line in raw.splitlines() if line.strip()]
            variants.extend(extra[: self.num_variants])
            log_info("query_expanded", original=query, num_variants=len(variants) - 1)
        except Exception as exc:  # noqa: BLE001
            log_error("query_expansion_failed", error=str(exc))

        return variants

    @staticmethod
    def rewrite_for_clarity(query: str) -> str:
        """Lightweight, deterministic cleanup (no LLM call) — strips
        filler words that hurt BM25 precision."""
        filler = {"please", "can", "you", "tell", "me", "could"}
        tokens = [t for t in query.split() if t.lower() not in filler]
        return " ".join(tokens) if tokens else query
