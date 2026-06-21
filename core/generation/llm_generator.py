"""
LLM orchestration layer. Config-driven provider selection (settings.yaml ->
llm.active_provider) with automatic failover to llm.fallback_provider if
the primary call fails or times out.
"""
from __future__ import annotations

# ============================================================================
# 🎓 BEGINNER GUIDE
# ============================================================================
# This class is the ONLY place in the codebase that actually talks to an
# LLM (Ollama running locally, or OpenAI/Anthropic's hosted APIs). Every
# other file that needs an LLM answer (prompt_builder, query_translator,
# query_planner, ...) goes THROUGH this class instead of calling each
# provider's API directly. That's a deliberate design choice: if you want
# to add a 4th provider, or change retry/timeout behavior, or add logging,
# you change it in exactly one place.
#
# "config-driven provider selection": which LLM to use isn't hardcoded —
# it's read from `llm.active_provider` in settings.yaml at call time. This
# means you can switch from Ollama to OpenAI by editing a YAML file, no
# code changes, no redeploy.
#
# "automatic failover": `generate_raw()` tries the active provider first;
# if that raises ANY exception (network down, model not loaded, rate
# limited, ...) it automatically retries with `llm.fallback_provider`
# instead of just failing the user's request. Only if BOTH fail does it
# raise `GenerationError`.
#
# 💼 INTERVIEW ANGLE — "How do you reduce hallucinations / improve answer quality?"
#   This file controls `temperature` (0.1 for factual Q&A = the model
#   picks the most likely next word almost every time = more
#   deterministic, less "creative"/random). That's set per-provider in
#   settings.yaml. The OTHER big levers for answer quality live in
#   prompt_builder.py (strong system prompt + few-shot examples + citation
#   requirement) and guardrails/output_guardrail.py (faithfulness scoring
#   via RAGAS, which checks whether the answer is actually supported by
#   the retrieved context, not just plausible-sounding).
#
# 💼 INTERVIEW ANGLE — "How do you handle context length limits?"
#   `prompt_builder.py`'s `_format_context` caps total context characters
#   (`max_context_chars`) and stops adding chunks once the budget is hit,
#   rather than blowing past the model's context window. `max_tokens` here
#   caps the OUTPUT length the same way.
# ============================================================================


import asyncio
from typing import Optional

import httpx

from utils.config_loader import get
from utils.exception_handler import GenerationError
from logger.log_manager import log_error, log_info


class LLMGenerator:
    def __init__(self):
        self.active_provider = get("llm.active_provider", "ollama")
        self.fallback_provider = get("llm.fallback_provider", "openai")

    async def generate_raw(self, prompt: str, temperature: Optional[float] = None, max_tokens: Optional[int] = None) -> str:
        """Low-level call used directly by query expansion / summarization."""
        try:
            return await self._call_provider(self.active_provider, prompt, temperature, max_tokens)
        except Exception as primary_exc:  # noqa: BLE001
            log_error("primary_llm_failed", provider=self.active_provider, error=str(primary_exc))
            try:
                return await self._call_provider(self.fallback_provider, prompt, temperature, max_tokens)
            except Exception as fallback_exc:  # noqa: BLE001
                raise GenerationError(
                    f"Both primary ({self.active_provider}) and fallback "
                    f"({self.fallback_provider}) LLM calls failed: {fallback_exc}"
                ) from fallback_exc

    async def generate_answer(self, prompt: str) -> str:
        """High-level entry point used by the RAG pipeline for the final answer."""
        cfg = get(f"llm.providers.{self.active_provider}", {})
        temperature = cfg.get("temperature", 0.1)
        max_tokens = cfg.get("max_tokens", 2048)
        answer = await self.generate_raw(prompt, temperature=temperature, max_tokens=max_tokens)
        log_info("answer_generated", provider=self.active_provider, length=len(answer))
        return answer

    async def _call_provider(self, provider: str, prompt: str, temperature: Optional[float], max_tokens: Optional[int]) -> str:
        if provider == "ollama":
            return await self._call_ollama(prompt, temperature, max_tokens)
        if provider == "openai":
            return await self._call_openai(prompt, temperature, max_tokens)
        if provider == "anthropic":
            return await self._call_anthropic(prompt, temperature, max_tokens)
        raise GenerationError(f"Unknown LLM provider: {provider}")

    async def _call_ollama(self, prompt: str, temperature: Optional[float], max_tokens: Optional[int]) -> str:
        cfg = get("llm.providers.ollama", {})
        base_url = cfg.get("base_url", "http://localhost:11434")
        model = cfg.get("model_name", "llama3.1:70b")

        async with httpx.AsyncClient(timeout=60) as client:
            resp = await client.post(
                f"{base_url}/api/generate",
                json={
                    "model": model,
                    "prompt": prompt,
                    "stream": False,
                    "options": {
                        "temperature": temperature if temperature is not None else cfg.get("temperature", 0.1),
                        "num_predict": max_tokens or cfg.get("max_tokens", 2048),
                    },
                },
            )
            resp.raise_for_status()
            return resp.json().get("response", "")

    async def _call_openai(self, prompt: str, temperature: Optional[float], max_tokens: Optional[int]) -> str:
        from openai import AsyncOpenAI

        cfg = get("llm.providers.openai", {})
        client = AsyncOpenAI()
        resp = await client.chat.completions.create(
            model=cfg.get("model_name", "gpt-4-turbo-preview"),
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature if temperature is not None else cfg.get("temperature", 0.1),
            max_tokens=max_tokens or cfg.get("max_tokens", 2048),
        )
        return resp.choices[0].message.content or ""

    async def _call_anthropic(self, prompt: str, temperature: Optional[float], max_tokens: Optional[int]) -> str:
        import anthropic

        cfg = get("llm.providers.anthropic", {})
        client = anthropic.AsyncAnthropic()
        resp = await client.messages.create(
            model=cfg.get("model_name", "claude-sonnet-4-6"),
            max_tokens=max_tokens or cfg.get("max_tokens", 2048),
            temperature=temperature if temperature is not None else cfg.get("temperature", 0.1),
            messages=[{"role": "user", "content": prompt}],
        )
        return "".join(block.text for block in resp.content if hasattr(block, "text"))
