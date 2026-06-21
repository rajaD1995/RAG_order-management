"""Tool-agent wrapping the hybrid retriever, used by the supervisor agent
for sub-questions that need document knowledge rather than live data."""
from __future__ import annotations

from typing import Any, Dict

from logger.log_manager import log_info

TOOL_NAME = "document_search"
TOOL_DESCRIPTION = (
    "Search indexed customer specifications, order entry rules, and "
    "process documents for an answer to a specific sub-question."
)


async def run(hybrid_retriever, question: str, top_k: int = 5) -> Dict[str, Any]:
    chunks = await hybrid_retriever.retrieve(question, top_k=top_k)
    log_info("document_search_tool_invoked", question=question, num_chunks=len(chunks))
    return {"chunks": chunks}
