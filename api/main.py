"""
FastAPI entry point. Builds all singleton components once at startup
(embedding model, vector store, BM25 index, retriever, cache manager,
guardrails) and attaches them to `app.state` so routes can access them via
`get_app_state(request)` without re-instantiating expensive objects per
request.

Run locally:
    uvicorn api.main:app --reload --port 8000
"""
from __future__ import annotations

from contextlib import asynccontextmanager

import redis.asyncio as redis
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.routes import admin, auth, cds, chat, esor, metrics
from cache.cache_manager import CacheManager
from core.data_ingestion.indexing_pipeline import IndexingPipeline
from core.evaluation.metric_collector import metric_collector
from core.evaluation.rag_evaluator import RAGEvaluator
from core.generation.llm_generator import LLMGenerator
from core.generation.prompt_builder import PromptBuilder
from core.retrieval.bm25_index import BM25Index
from core.retrieval.embedding import EmbeddingManager
from core.retrieval.hybrid_retriever import HybridRetriever
from core.retrieval.reranker import CrossEncoderReranker
from core.retrieval.vector_store import ChromaVectorStore
from guardrails.input_guardrail import InputGuardrail
from guardrails.output_guardrail import OutputGuardrail
from logger.log_manager import log_warning
from logger.logging_config import configure_logging
from tools.cds_lookup_tool import CDSLookupTool
from tools.esor_order_tool import ESOROrderTool
from utils.config_loader import get
from api.routes import documents
# from watchdog.observers import Observer
# from services.file_watcher import UploadFolderHandler

@asynccontextmanager
async def lifespan(app: FastAPI):
    configure_logging()

    # --- Build singletons ---
    embedding_manager = EmbeddingManager()
    vector_store = ChromaVectorStore()
    bm25_index = BM25Index()
    reranker = CrossEncoderReranker()
    hybrid_retriever = HybridRetriever(vector_store, bm25_index, embedding_manager, reranker)
    indexing_pipeline = IndexingPipeline(vector_store, bm25_index, embedding_manager)

    existing_docs = vector_store.count()

    print(f"Existing vectors in Chroma: {existing_docs}")

    if existing_docs == 0:
        print("No index found. Running initial indexing...")
        await indexing_pipeline.index_directory()
    else:
        print("Existing index found. Skipping initial indexing.")

    # observer = Observer()
    # observer.schedule(
    # UploadFolderHandler(indexing_pipeline),
    # "./data/uploads",
    # recursive=True,)
    # observer.start()
    # app.state.file_observer = observer

   

    redis_url = get("redis_url") or "redis://localhost:6379"
    redis_client = redis.from_url(redis_url, decode_responses=True)
    cache_manager = CacheManager(redis_client, embedding_manager)

    rag_evaluator = RAGEvaluator()
    llm_generator = LLMGenerator()
    prompt_builder = PromptBuilder()
    input_guardrail = InputGuardrail()
    output_guardrail = OutputGuardrail(rag_evaluator=rag_evaluator)

    app.state.embedding_manager = embedding_manager
    app.state.vector_store = vector_store
    app.state.bm25_index = bm25_index
    app.state.hybrid_retriever = hybrid_retriever
    app.state.indexing_pipeline = indexing_pipeline
    app.state.cache_manager = cache_manager
    app.state.rag_evaluator = rag_evaluator
    app.state.llm_generator = llm_generator
    app.state.prompt_builder = prompt_builder
    app.state.input_guardrail = input_guardrail
    app.state.output_guardrail = output_guardrail
    app.state.metric_collector = metric_collector
    app.state.redis_client = redis_client

    cds_path = get("document_ingestion.cds_file_path")
    try:
        app.state.cds_lookup_tool = CDSLookupTool(cds_path) if cds_path else None
    except Exception as exc:  # noqa: BLE001
        log_warning("cds_lookup_tool_unavailable", path=cds_path, error=str(exc))
        app.state.cds_lookup_tool = None

    esor_path = get("document_ingestion.esor_file_path")
    try:
        app.state.esor_order_tool = ESOROrderTool(esor_path) if esor_path else None
    except Exception as exc:  # noqa: BLE001
        log_warning("esor_order_tool_unavailable", path=esor_path, error=str(exc))
        app.state.esor_order_tool = None

    yield
    # observer.stop()
    # observer.join()
    await redis_client.close()


app = FastAPI(
    title="Order Management Co-Pilot",
    description="RAG system for Oracle EBS order management knowledge.",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=get("app.cors_origins", ["http://localhost:8501"]),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(auth.router)
app.include_router(chat.router)
app.include_router(admin.router)
app.include_router(documents.router)
app.include_router(admin.documents_router)
app.include_router(metrics.router)
app.include_router(cds.router)
app.include_router(esor.router)


@app.get("/health")
async def health() -> dict:
    return {"status": "ok"}

