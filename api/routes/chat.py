"""Main Q&A endpoints: POST /api/v1/chat/query and /chat/stream."""
from __future__ import annotations

import time
from typing import AsyncGenerator, Dict

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import StreamingResponse

from api.dependencies import enforce_rate_limit, get_app_state
from api.schemas import QueryRequest, QueryResponse
from logger.audit_logger import record_query
from logger.log_manager import log_error
from utils.exception_handler import (
    GenerationError,
    RetrievalError,
    SecurityError,
    TopicDenialError,
    to_http_status,
)
from utils.validators import validate_query_text

router = APIRouter(prefix="/api/v1/chat", tags=["chat"])


async def _run_pipeline(request: Request, query: str, user_id: str, filters: Dict | None) -> Dict:
    """Shared pipeline logic used by both the sync and streaming endpoints."""
    state = get_app_state(request)

    sanitized_query = await state.input_guardrail.validate(query, user_id)

    # cached = await state.cache_manager.get_response(sanitized_query, user_id)
    cached = None  # Test
    if cached:
        state.metric_collector.record_cache_event(hit=True)
        return {**cached, "cached": True}
    state.metric_collector.record_cache_event(hit=False)

    # context_chunks = await state.hybrid_retriever.retrieve(sanitized_query, top_k=5, filters=filters)
    # print(context_chunks)

    context_chunks = await state.hybrid_retriever.retrieve(
        sanitized_query,
        top_k=5,
        filters=filters
    )

    print("\n" + "=" * 100)
    print("QUERY:", sanitized_query)
    print("RETRIEVED CHUNKS:", len(context_chunks))

    for idx, chunk in enumerate(context_chunks):

        print("\n" + "-" * 80)
        print(f"CHUNK {idx + 1}")

        if isinstance(chunk, dict):

            # print("SOURCE:",
            #     chunk.get("metadata", {}).get("source_document"))

            print("FULL METADATA:")
            print(chunk.get("metadata"))

            print("PATH:",
                chunk.get("metadata", {}).get("source_path"))

            print("SCORE:",
                chunk.get("score"))

            print("TEXT:")
            print(chunk.get("text", "")[:1000])

        else:
            print(chunk)

    print("=" * 100 + "\n")

    prompt = state.prompt_builder.build_qa_prompt(sanitized_query, context_chunks)
    
    # TEST
    print("\n" + "=" * 100)
    print("FINAL PROMPT")
    print("=" * 100)
    print(prompt[:10000])   # first 10k chars
    print("=" * 100 + "\n")
    
    raw_answer = await state.llm_generator.generate_answer(prompt)


    validated = await state.output_guardrail.validate(sanitized_query, raw_answer, context_chunks)


    sources = [
        {
            "document": c.get("metadata", {}).get("source_document", "unknown"),
            "path": c.get("metadata", {}).get("source_path", ""),
        }
        for c in context_chunks
    ]
    response = {"answer": validated["answer"], "sources": sources, "warnings": validated["warnings"]}
    await state.cache_manager.store_response(sanitized_query, response)
    return {**response, "cached": False}


@router.post("/query", response_model=QueryResponse)
async def query(payload: QueryRequest, request: Request, user: Dict = Depends(enforce_rate_limit)) -> QueryResponse:
    error = validate_query_text(payload.query)
    if error:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=error)

    start = time.perf_counter()
    try:
        result = await _run_pipeline(request, payload.query, user["user_id"], payload.filters)
    except (SecurityError, TopicDenialError, RetrievalError, GenerationError) as exc:
        log_error("chat_query_failed", error=str(exc), user_id=user["user_id"])
        raise HTTPException(status_code=to_http_status(exc), detail=str(exc))

    latency_ms = (time.perf_counter() - start) * 1000
    state = get_app_state(request)
    state.metric_collector.record_latency(latency_ms)

    record_query(user["user_id"], payload.query, result["answer"], result["sources"], role=user["role"])

    return QueryResponse(
        answer=result["answer"],
        sources=result["sources"],
        cached=result["cached"],
        latency_ms=round(latency_ms, 1),
        warnings=result.get("warnings", []),
        conversation_id=payload.conversation_id,
    )


@router.post("/stream")
async def stream(payload: QueryRequest, request: Request, user: Dict = Depends(enforce_rate_limit)) -> StreamingResponse:
    error = validate_query_text(payload.query)
    if error:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=error)

    async def _token_stream() -> AsyncGenerator[bytes, None]:
        try:
            result = await _run_pipeline(request, payload.query, user["user_id"], payload.filters)
            answer = result["answer"]
            # Token-ish chunking for a streaming feel; swap for true
            # provider-level streaming (e.g. Ollama's stream=True) for
            # real time-to-first-token gains.
            for i in range(0, len(answer), 20):
                yield answer[i : i + 20].encode("utf-8")
        except (SecurityError, TopicDenialError, RetrievalError, GenerationError) as exc:
            yield f"\n[error: {exc}]".encode("utf-8")

    return StreamingResponse(_token_stream(), media_type="text/plain")
