"""
Query Planning Agent: breaks a complex, multi-part question into
sub-questions that can each be answered via document retrieval or an
Oracle lookup, then hands the plan to the supervisor agent for execution.
"""
from __future__ import annotations

import json
from typing import Dict, List

from core.generation.llm_generator import LLMGenerator
from logger.log_manager import log_info

_PLANNING_PROMPT = """You are a query planner for an order-management assistant.
Break the user's question into 1-4 atomic sub-questions, each answerable by
either document retrieval ("retrieval") or a live Oracle EBS lookup
("oracle"). Respond ONLY with JSON in this exact shape, no prose:

{{"sub_questions": [{{"question": "...", "tool": "retrieval|oracle"}}]}}

User question: {query}
"""


class QueryPlanner:
    def __init__(self, llm_generator: LLMGenerator | None = None):
        self.llm_generator = llm_generator or LLMGenerator()

    async def plan(self, query: str) -> List[Dict[str, str]]:
        """Return a list of {"question": ..., "tool": ...} steps. Falls back
        to a single retrieval step if planning fails or the query is simple."""
        if not self._needs_decomposition(query):
            return [{"question": query, "tool": "retrieval"}]

        try:
            raw = await self.llm_generator.generate_raw(
                _PLANNING_PROMPT.format(query=query), temperature=0.0, max_tokens=400
            )
            parsed = json.loads(raw.strip().strip("`").removeprefix("json").strip())
            sub_questions = parsed.get("sub_questions", [])
            if sub_questions:
                log_info("query_planned", query=query, num_steps=len(sub_questions))
                return sub_questions
        except Exception:  # noqa: BLE001
            pass

        return [{"question": query, "tool": "retrieval"}]

    @staticmethod
    def _needs_decomposition(query: str) -> bool:
        """Cheap heuristic to avoid an extra LLM round-trip for simple
        single-fact questions."""
        markers = [" and ", " then ", "also", "as well as", "?,", ";"]
        return sum(query.lower().count(m) for m in markers) >= 1 and len(query.split()) > 12
