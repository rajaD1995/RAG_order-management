# Order Management Co-Pilot

An enterprise-grade Retrieval-Augmented Generation (RAG) system for the Order
Management Team (OMT) at Genpact. Combines unstructured document
intelligence (PDF/DOCX/XLSX customer specs) with real-time Oracle EBS order
data behind a guarded, multi-stage retrieval pipeline.

## Why this exists

- Order entry specialists currently lose significant time searching across
  thousands of documents for customer-specific specs.
- Critical rules (coil IDs, pack codes, conditional logic like
  `24 if MDW then 24 else 16.5`) are trapped in Excel matrices.
- New hires take months to ramp because knowledge is fragmented.

This system answers "What is Nextech's coil ID?" in under a second, with a
citation back to the source document, instead of requiring a manual search.

## Architecture

```
User query
   │
   ▼
Input Guardrail  (prompt-injection / PII / topic-denial)
   │
   ▼
Cache Manager    (semantic cache → exact-match cache)
   │  (miss)
   ▼
Hybrid Retriever (BM25 + Vector search → RRF fusion → cross-encoder rerank
   │              → parent-child context enrichment)
   ▼
Prompt Builder   (system prompt + few-shot + retrieved context)
   │
   ▼
LLM Generator    (Ollama primary, OpenAI/Anthropic fallback)
   │
   ▼
Output Guardrail (leakage redaction / toxicity / citation check / RAGAS)
   │
   ▼
Response + sources, cached for next time
```

Agentic extensions (`agent/`, `tools/`) add a supervisor agent that can
decompose multi-part questions and route sub-questions to document search,
a calculator, or a live Oracle EBS lookup.

See the full folder structure below — it mirrors the project specification
this scaffold was built from.

## Project layout

```
order-management-co-pilot/
├── agent/              # Supervisor + query-planning agents
├── api/                # FastAPI app, routes, schemas, auth/RBAC
├── cache/              # Semantic + exact-match Redis caching
├── config/             # settings.yaml, system_prompts.yaml
├── core/
│   ├── data_ingestion/ # Document/Excel loaders, Oracle connector, indexer
│   ├── retrieval/      # Embeddings, BM25, vector store, hybrid retriever, reranker
│   ├── generation/     # Prompt builder, multi-provider LLM generator
│   └── evaluation/     # RAGAS evaluation, metric collection
├── frontend/           # Streamlit chat UI + admin dashboard
├── guardrails/         # Input/output guardrails, PII detection
├── logger/             # Structured JSON logging + audit trail
├── models/             # Shared Pydantic business objects
├── tools/              # Calculator, document search, Oracle status tools
├── utils/              # Config loader, exceptions, helpers, validators
└── tests/              # pytest suite
```

## Getting started (local development)

### 1. Prerequisites
- Python 3.10+
- Docker (for Redis, and optionally Ollama)
- An OpenAI or Anthropic API key if you don't want to run a local Ollama model

### 2. Setup

```bash
cp .env.example .env
# edit .env with your keys / Oracle credentials

python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Start supporting services

```bash
docker compose up -d redis ollama
docker exec -it $(docker compose ps -q ollama) ollama pull llama3.1:70b
```

(Skip Ollama and set `llm.active_provider: openai` in `config/settings.yaml`
if you'd rather not run a 70B model locally.)

### 4. Index your documents

Drop PDF/DOCX/XLSX files into `data/uploads/`, then either:

```bash
# via the API once it's running
curl -X POST http://localhost:8000/api/v1/admin/reindex -H "Authorization: Bearer <admin_token>"
```

or call `IndexingPipeline.index_directory()` directly from a Python shell /
the `notebooks/rag_experiments.ipynb` notebook.

### 5. Run the API and frontend

```bash
uvicorn api.main:app --reload --port 8000
# in a second terminal
streamlit run frontend/app.py
```

Demo logins (defined in `api/routes/auth.py` — **replace before any real
deployment**):

| Username           | Password              | Role        |
|---------------------|------------------------|-------------|
| `omt_user`          | `change-me-omt`        | OMT         |
| `stakeholder_user`  | `change-me-stakeholder`| Stakeholder |
| `admin`             | `change-me-admin`      | Admin       |

### 6. Or run everything via Docker Compose

```bash
docker compose up --build
```

API: http://localhost:8000 · Frontend: http://localhost:8501

## Running tests

```bash
pytest tests/ --cov=core --cov=api
```

## What's a scaffold vs. production-ready here

This repo is a working skeleton that mirrors the full project spec and runs
end-to-end locally. Before a real production rollout, you'll still want to:

- Replace the demo user table in `api/routes/auth.py` with a real identity
  provider (DB, LDAP/AD, or SSO).
- Confirm the actual Oracle EBS REST paths/schema with IT and update
  `core/data_ingestion/oracle_connector.py`.
- Move the in-memory rate limiter in `api/dependencies.py` to a Redis-backed
  sliding window for multi-instance deployments.
- Swap the heuristic faithfulness fallback in `core/evaluation/rag_evaluator.py`
  for full RAGAS once `ragas`/`datasets` are installed in your environment.
- Add GraphRAG (entity/relationship extraction) if you need complex
  multi-hop relationship queries — the spec describes this as a Phase 5
  extension; this scaffold leaves a clean seam for it in `core/retrieval/`.

## License

MIT — see `LICENSE`.
