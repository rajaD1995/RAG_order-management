"""Builds the final prompt sent to the LLM from the system prompt, few-shot
examples, retrieved context, and the user's question."""
from __future__ import annotations

from typing import Dict, List

from utils.config_loader import get_prompts


class PromptBuilder:
    def __init__(self):
        self.prompts = get_prompts()

    def build_qa_prompt(self, query: str, context_chunks: List[Dict], max_context_chars: int = 8000) -> str:
        system_prompt = self.prompts.get("qa_system_prompt", "")
        few_shot = self.prompts.get("few_shot_examples", [])

        few_shot_text = "\n\n".join(
            f"Q: {ex['question']}\nContext: {ex['context']}\nA: {ex['answer']}" for ex in few_shot
        )

        context_text = self._format_context(context_chunks, max_context_chars)

        return (
            f"{system_prompt}\n\n"
            f"--- Examples ---\n{few_shot_text}\n\n"
            f"--- Context ---\n{context_text}\n\n"
            f"--- Question ---\n{query}\n\n"
            f"Answer:"
        )

    @staticmethod
    def _format_context(chunks: List[Dict], max_chars: int) -> str:
        if not chunks:
            return "(no relevant context retrieved)"

        parts = []
        running_len = 0
        for i, chunk in enumerate(chunks, start=1):
            text = chunk.get("enriched_context") or chunk.get("text", "")
            metadata = chunk.get("metadata", {})
            source = metadata.get("source_document", "unknown source")
            row_ref = metadata.get("row_reference", "")
            entry = f"[{i}] Source: {source}{f' ({row_ref})' if row_ref else ''}\n{text}"
            if running_len + len(entry) > max_chars:
                break
            parts.append(entry)
            running_len += len(entry)
        return "\n\n".join(parts)
