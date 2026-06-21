"""
Supervisor agent: orchestrates query planning, dispatches each sub-question
to the right tool (document retrieval, Oracle lookup, calculator), then
synthesizes a final answer. This is the entry point for "agentic RAG"
queries; simple queries can bypass this and call the RAG pipeline directly
for lower latency (the supervisor adds an LLM planning round-trip).
"""
from __future__ import annotations

from typing import Dict, List

from agent.oracle_agent import run as run_oracle_tool
from agent.query_planner import QueryPlanner
from core.generation.llm_generator import LLMGenerator
from core.generation.prompt_builder import PromptBuilder
from tools.calculator_tool import run as run_calculator_tool
from tools.document_search_tool import run as run_document_search_tool
from logger.log_manager import log_info


class SupervisorAgent:
    def __init__(self, hybrid_retriever, llm_generator: LLMGenerator | None = None):
        self.hybrid_retriever = hybrid_retriever
        self.llm_generator = llm_generator or LLMGenerator()
        self.query_planner = QueryPlanner(self.llm_generator)
        self.prompt_builder = PromptBuilder()

    async def run(self, query: str) -> Dict:
        plan = await self.query_planner.plan(query)
        step_results: List[Dict] = []

        for step in plan:
            result = await self._execute_step(step)
            step_results.append({**step, "result": result})

        final_answer = await self._synthesize(query, step_results)
        log_info("supervisor_run_complete", query=query, num_steps=len(plan))
        return {"answer": final_answer, "steps": step_results}

    async def _execute_step(self, step: Dict[str, str]) -> Dict:
        tool = step.get("tool", "retrieval")
        question = step["question"]

        if tool == "oracle":
            return await run_oracle_tool("search_orders", query=question)
        if tool == "calculator":
            return await run_calculator_tool(question)
        # default: document retrieval
        return await run_document_search_tool(self.hybrid_retriever, question)

    async def _synthesize(self, original_query: str, step_results: List[Dict]) -> str:
        context_chunks = []
        for step in step_results:
            result = step["result"]
            if isinstance(result, dict) and "chunks" in result:
                context_chunks.extend(result["chunks"])

        prompt = self.prompt_builder.build_qa_prompt(original_query, context_chunks)
        return await self.llm_generator.generate_answer(prompt)
