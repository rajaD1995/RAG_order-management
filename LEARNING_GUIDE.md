# Learning Guide: Order Management Co-Pilot

This document is written for you specifically as someone learning this
project for the first time — not as a generic README. It explains the
architecture in plain English, defines every unfamiliar library/concept,
and maps each interview topic you mentioned to the exact file(s) that
demonstrate it. Read this top to bottom once, then keep it open as a
reference while you read the actual code.

---

## 1. The big picture, in one paragraph

This project answers questions about customer orders in **two completely
different ways**, depending on how specific the question is:

- If someone types a free-text question ("What is Nextech's coil ID?"),
  the system searches documents and uses an AI model (an "LLM") to
  compose an answer. This is called **RAG** (Retrieval-Augmented
  Generation) — "retrieval" because it searches for relevant text first,
  "generation" because an LLM writes the final answer using only that
  retrieved text.
- If someone **selects** a sheet, customer, and field from dropdown
  menus, or pastes a list of order numbers, there's no ambiguity to
  resolve — we already know exactly what's being asked for. That's
  handled by plain, deterministic code (pandas filtering) with **no AI
  involved at all** — faster, free, and 100% accurate by construction.

Both paths live in the same project because both are genuinely useful:
AI for open-ended questions, plain code for fully-specified lookups.

---

## 2. Where it starts, where it ends (the request flow)

Every request starts in your browser and ends back in your browser. Here
is the full path, in order:

```
 1. YOU (browser)
        |
        |  types a question, OR selects from a dropdown
        v
 2. STREAMLIT FRONTEND  (frontend/app.py + frontend/components/*.py)
        |  one of 3 tabs: Chat | CDS Lookup | ESOR Tools
        |  makes an HTTP request to the backend
        v
 3. FASTAPI BACKEND     (api/main.py — the single entry point)
        |  checks your login token, applies rate limiting
        |  (api/dependencies.py, api/routes/auth.py)
        |
        +-----------------------------+------------------------------+
        |                             |                              |
        v                             v                              v
 4a. CHAT route               4b. CDS route                  4c. ESOR route
   (api/routes/chat.py)         (api/routes/cds.py)            (api/routes/esor.py)
        |                             |                              |
        v                             v                              v
 5a. RAG PIPELINE             5b. CDSLookupTool               5c. ESOROrderTool
   guardrail -> cache ->        (tools/cds_lookup_tool.py)      (tools/esor_order_tool.py)
   retrieve -> LLM ->                 |                              |
   guardrail                          v                              v
        |                      reads the parsed                reads the parsed
        v                      CDS Excel structure              ESOR Excel table
 6a. Vector DB (Chroma)        directly — no AI                 directly — no AI
   + BM25 index + Redis        involved at all                 involved at all
        |                             |                              |
        +-----------------------------+------------------------------+
                                      |
                                      v
                         7. Response flows back up
                       through the same path to your
                          browser, rendered by Streamlit
```

**Two separate "data worlds" feed this**, built ahead of time, not at
request time:

- The **vector DB + BM25 index** (used only by the chat/RAG path) is
  built by `core/data_ingestion/indexing_pipeline.py`, which reads files
  from `data/uploads/`, chunks them (`core/data_ingestion/*_loader.py`),
  embeds them (`core/retrieval/embedding.py`), and stores them.
- The **CDS/ESOR tools** read their Excel files **directly, every time
  they're called** — there's no separate "indexing" step for them,
  because exact lookups don't need a search index; they need the raw,
  current data. (This is a design choice worth understanding: indexing
  is for *search*, not for *storage*.)

---

## 3. File-by-file map (what connects to what)

Read this like a tour, in the order things actually get touched:

| Folder | What it does | Talks to |
|---|---|---|
| `frontend/` | Streamlit UI: chat window, CDS dropdowns, ESOR tables, admin dashboard | Calls the FastAPI backend over HTTP (nothing else) |
| `api/main.py` | The ONE place that wires everything together at startup and defines the FastAPI app | Imports from `core/`, `cache/`, `guardrails/`, `tools/` |
| `api/routes/*.py` | One file per group of endpoints (`auth`, `chat`, `cds`, `esor`, `admin`, `metrics`) | Each route function calls into `core/`/`tools/` — routes contain almost no logic themselves, they just call the right tool and shape the response |
| `api/dependencies.py` | Shared logic every route can reuse: "who is this user", "are they allowed to do this", "have they hit their rate limit" | Used via FastAPI's `Depends(...)` in every route |
| `core/data_ingestion/` | Turns raw files (PDF/DOCX/XLSX) into searchable `Chunk` objects | `document_loader.py`, `excel_loader.py` produce chunks; `indexing_pipeline.py` orchestrates; `file_watcher.py` watches for changes; `oracle_connector.py` is for FUTURE live Oracle EBS data (not used yet) |
| `core/retrieval/` | Everything involved in finding the right chunks for a question | `embedding.py` (text -> vectors), `vector_store.py` (Chroma wrapper), `bm25_index.py` (keyword search), `hybrid_retriever.py` (combines both + reranks), `reranker.py`, `context_enricher.py`, `query_translator.py` |
| `core/generation/` | Turns retrieved chunks + a question into a final answer | `prompt_builder.py` builds the text sent to the LLM; `llm_generator.py` actually calls Ollama/OpenAI/Anthropic |
| `core/evaluation/` | Scores how good an answer actually was | `rag_evaluator.py` (RAGAS faithfulness etc.), `metric_collector.py` (latency, cache hit rate) |
| `cache/` | Avoids redoing expensive work for repeat questions | `semantic_cache.py` (similar wording), `cache_manager.py` (orchestrates semantic + exact-match caching, both backed by Redis) |
| `guardrails/` | Safety/quality checks on the way in and on the way out | `input_guardrail.py` (prompt injection, PII, topic denial), `output_guardrail.py` (leakage, toxicity, citations, faithfulness), `pii_detector.py`, `content_filter.py` |
| `tools/` | The deterministic, non-AI tools | `cds_lookup_tool.py`, `esor_order_tool.py` (the two you asked about specifically), plus `calculator_tool.py`, `document_search_tool.py`, `oracle_status_tool.py` used by the agent layer |
| `agent/` | An optional "smarter" layer that breaks a complex multi-part question into smaller sub-questions and routes each to the right tool | Only used for the advanced "agentic RAG" path — the simple chat path in `api/routes/chat.py` doesn't need this for straightforward questions |
| `models/data_models.py` | Shared data shapes (`Chunk`, `ChatRequest`, ...) used across the whole project | Almost every other file imports from here |
| `utils/` | Small reusable helpers: config loading, custom exceptions, ID generation | Used everywhere |
| `logger/` | Structured logging + the audit trail of who-accessed-what-when | Used everywhere `log_info(...)` etc. is called |
| `config/settings.yaml` | ALL tunable settings in one file — chunk sizes, cache TTLs, which LLM to use, rate limits | Read via `utils/config_loader.py`, never hardcoded in business logic |

---

## 4. New libraries, explained simply

| Library | What it's for, in one sentence |
|---|---|
| **FastAPI** | The web framework that turns Python functions into HTTP API endpoints (`@router.post("/query")` etc.) — handles requests/responses, data validation, and documentation automatically. |
| **Pydantic** | Defines data shapes (`class ChatRequest(BaseModel): query: str`) and automatically validates incoming data matches that shape — if someone sends a request missing a required field, Pydantic rejects it before your code even runs. |
| **Streamlit** | Builds the web UI using plain Python — no HTML/JavaScript needed. `st.button(...)`, `st.dataframe(...)` etc. just work. |
| **ChromaDB** | A "vector database" — stores text embeddings and can quickly find the most similar ones to a new embedding (semantic search). |
| **sentence-transformers** | Loads embedding models (turns text into vectors) and cross-encoder reranking models. |
| **rank_bm25** | Implements the BM25 keyword-ranking algorithm (classic lexical search, no AI). |
| **Redis** | An in-memory key-value store, used here purely for caching (fast to read/write, data can expire automatically via TTL). |
| **pandas** | The standard Python library for tabular data (`DataFrame`) — used throughout for reading Excel files and filtering/sorting rows. |
| **openpyxl** | Reads/writes the actual `.xlsx` file format (pandas uses this under the hood for Excel; we also use it directly for things pandas can't do, like reading embedded images or applying cell colors). |
| **PyJWT** | Creates and verifies JWTs (see section 6 below) for authentication. |
| **passlib** | Hashes passwords securely (so we never store actual passwords, just irreversible hashes of them). |
| **httpx** | Like the `requests` library, but supports `async`/`await` (needed because this whole project is built on async code — see section 5). |
| **watchdog** | Watches a folder on disk and tells you immediately when a file is created/changed/deleted, instead of you having to repeatedly check yourself. |
| **asteval** | Safely evaluates a math expression from a string (e.g. `"24 if MDW then 24 else 16.5"`-style rules) without using Python's dangerous built-in `eval()`. |
| **RAGAS** | A library specifically built to score RAG answers for faithfulness/relevancy/recall/precision (see section 7). |
| **Presidio** (Microsoft) | Detects and masks PII (personal data) in text using NLP, more accurately than hand-written regex. |

---

## 5. New Python / OOP concepts, explained simply

You mentioned several OOP concepts are new — here they are, mapped to
where you'll actually see them in this codebase.

**Classes and objects** — a class is a blueprint (`class CDSLookupTool:`),
an object is one specific thing built from that blueprint
(`tool = CDSLookupTool("file.xlsx")`). Almost everything in `core/`,
`tools/`, `cache/`, `guardrails/` is a class, because each one needs to
remember some state (a loaded file, a database connection, a config
value) across multiple method calls.

**`__init__`** — the special method that runs automatically when you
create an object (`CDSLookupTool(...)` calls `__init__` behind the
scenes). It's where you set up whatever the object needs to remember.

**`@property`** — lets you write `loader.customer_names` (looks like
reading a plain variable) instead of `loader.customer_names()` (looks
like calling a function), even though it's actually running code to
compute the answer. See `MatrixExcelLoader` in `excel_loader.py`.

**`@staticmethod` / `@classmethod`** — a method that doesn't need access
to `self` (the specific object) at all, just bundled into the class
because it's logically related. E.g. `OutputGuardrail._detect_leakage` in
`output_guardrail.py`.

**Inheritance** — `class UserRole(str, Enum):` means `UserRole` IS a kind
of `Enum` (a fixed set of named options) and also behaves like a string.
Look at `models/data_models.py`.

**Type hints** — `def lookup(self, sheet: str, customer: str) -> Dict[str, str]:`
tells you (and your editor, and tools like `mypy`) what type each
argument and return value should be. Python doesn't enforce this at
runtime by itself, but Pydantic models DO enforce it for data crossing
an API boundary.

**`async def` / `await`** — this is probably the single biggest new
concept. Normal Python code runs one line at a time, and if a line is
slow (waiting for a network response, a database query, a file read),
EVERYTHING stops and waits. `async def` functions can instead say "I'm
waiting on something slow, go do other work and come back to me when
it's ready" — this lets one Python process handle many users' requests
at once instead of queuing them one-by-one. `await` is where you
explicitly hand control back ("wait here for this specific slow thing").
You'll see this on almost every method in `core/`, `cache/`, `api/`.

**`asyncio.gather(coro1, coro2)`** — runs multiple `async` functions
CONCURRENTLY (at the same time) instead of one after another, and waits
for all of them to finish. See `hybrid_retriever.py`'s BM25+vector search.

**Context managers (`@asynccontextmanager`, `with`/`async with`)** — code
that needs a clean "setup, then ALWAYS clean up even if something goes
wrong" pattern. `api/main.py`'s `lifespan` function sets up all the
expensive objects (database connections, models) ONCE when the server
starts, and the `yield` keyword marks "the server is now running"; code
after `yield` runs on shutdown to clean up.

**Decorators (`@app.get(...)`, `@pytest.fixture`, `@property`)** — a
function that wraps another function to add behavior without changing
its code. `@router.post("/query")` is what tells FastAPI "call this
function when a POST request hits `/query`."

**Dependency Injection (FastAPI's `Depends(...)`)** — instead of writing
"check the user's login token" inside every single route function, you
write that check ONCE as its own function and every route that needs it
just declares it as a parameter; FastAPI calls it automatically before
your route runs. See `api/dependencies.py`.

**Enums** — a fixed, named set of options (`UserRole.ADMIN`,
`UserRole.OMT`) instead of comparing raw strings everywhere, which avoids
typos like `"admim"` silently failing.

---

## 6. Interview-readiness map

For each topic you listed, here's the short answer AND exactly which
file demonstrates it — the code comments in each file go into much more
depth than this table, with the marker (BEGINNER / INTERVIEW ANGLE /
PRODUCTION UPGRADE) so you can find them quickly
(`grep -rn "INTERVIEW ANGLE" .` from the project root finds every
interview-relevant comment block at once).

| Topic | Short answer | Where to look |
|---|---|---|
| **Handling 2,000+ files / huge files** | Chunk documents so the LLM never sees a whole huge file at once; for SCALE, don't index files sequentially one at a time — fan out with bounded concurrency (`asyncio.gather` + a semaphore) or a real task queue (Celery/RQ) so many files embed in parallel | `core/data_ingestion/document_loader.py` (chunking), `core/data_ingestion/indexing_pipeline.py` (the upgrade path comment shows the exact code change) |
| **Hierarchical chunking** | Split by document structure first (headings/sections), THEN sub-split; keep small "child" chunks for precise search and larger "parent" chunks for full context when answering | `README.md` section 6.1 has example code; `core/retrieval/context_enricher.py` implements the parent-child *expansion* step that uses this idea |
| **Handling file changes (new/modified/deleted)** | Event-driven incremental reindexing: on a "modified" event, delete just that file's old chunks and re-embed only that file; on "deleted", remove its chunks from both indexes; always invalidate any cache entries that might be stale now | `core/data_ingestion/file_watcher.py`, `core/data_ingestion/indexing_pipeline.py`'s `index_file`, `cache/cache_manager.py`'s `invalidate_by_source` |
| **Improving latency** | Run independent slow steps concurrently (`asyncio.gather`), cache aggressively (semantic + exact-match), keep the expensive reranking step limited to ~50 candidates not the whole corpus, use a GPU for embeddings | `core/retrieval/hybrid_retriever.py`, `cache/cache_manager.py`, `core/retrieval/embedding.py` |
| **Improving search/retrieval quality** | Hybrid search (keyword + semantic) fused with RRF, then a cross-encoder reranker for precision, plus query expansion and metadata filtering | `core/retrieval/hybrid_retriever.py`, `core/retrieval/reranker.py`, `core/retrieval/query_translator.py` |
| **Improving the final answer** | Strong system prompt + few-shot examples + mandatory citations (`config/system_prompts.yaml`), automated faithfulness scoring via RAGAS, output guardrails that catch missing citations | `core/generation/prompt_builder.py`, `core/evaluation/rag_evaluator.py`, `guardrails/output_guardrail.py` |
| **Caching** | Two layers — exact-match (catches identical repeat questions) and semantic (catches differently-worded repeat questions via embedding similarity) — with different TTLs for volatile vs. stable data, plus event-driven invalidation on document changes | `cache/cache_manager.py`, `cache/semantic_cache.py` |
| **Authentication** | JWT access + refresh tokens, password hashing with bcrypt, Role-Based Access Control (RBAC) enforced via FastAPI dependency injection | `api/dependencies.py`, `api/routes/auth.py` |
| **Guardrails** | Layered defense: input checks (prompt injection regex, PII masking, topic denial) before the LLM ever sees the query, output checks (data leakage redaction, toxicity, citation requirement, faithfulness threshold) before the answer reaches the user | `guardrails/input_guardrail.py`, `guardrails/output_guardrail.py` |
| **Data protection** | PII detection/masking before logging or caching, a full audit trail of every query and data access, RBAC limiting who can see what — encryption-at-rest/in-transit and automated data retention are flagged as infrastructure-level concerns, not application code | `guardrails/pii_detector.py`, `logger/audit_logger.py` |

---

## 7. What RAGAS actually measures (since it came up a lot)

When evaluating a RAG answer, RAGAS scores four things, each 0.0–1.0:

- **Faithfulness** — is the answer actually supported by the retrieved
  text, or did the model add something not actually in there? (The main
  hallucination check.)
- **Answer relevancy** — does the answer actually address the question?
- **Context recall** — did retrieval find everything needed to answer?
- **Context precision** — of what retrieval DID return, how much was
  actually useful vs. noise?

This project's evaluator (`core/evaluation/rag_evaluator.py`) auto-detects
whether the real `ragas` package is installed and uses it; if not, it
falls back to a much cruder heuristic just so the rest of the system
still runs. The file's comments explain exactly how to switch to the
real thing.

---

## 8. The "fields may vary" lesson (a real bug worth remembering)

While building the ESOR source-order matching tool, a "fuzzy string
matching" shortcut (matching user-typed field names like `"weld type"`
to the closest-looking real column name) silently matched it to an
**unrelated** column called `"Line type"` — just because both strings
contain the word "type". It didn't crash or error; it just confidently
produced a wrong answer.

The fix wasn't "make the fuzzy matching cleverer" — it was to:
1. Raise the similarity threshold high enough to reject that kind of
   coincidental match while still catching real typos.
2. Make every match return a **confidence level** (exact / alias / fuzzy
   / unresolved) so the calling code can treat uncertain matches as
   "needs review" instead of silently trusting them.

The general lesson, good for an interview answer about messy real-world
data: when a wrong automated match could be expensive or hard to catch
later, design the system to **fail loudly** rather than guess silently.
See `core/data_ingestion/excel_loader.py`'s `resolve_column_detailed` and
`tools/esor_order_tool.py`'s module docstring for the full story.

Also note: `find_source_orders_batch()` in `tools/esor_order_tool.py`
accepts a table where each ROW can have a totally different set of
populated fields — that's the "fields may vary based on user input"
requirement implemented directly. There's no fixed schema; we just use
whatever's actually present in each row, and blank cells are simply
skipped as filters for that row, not treated as errors.

---

## 9. The 5 production upgrades, explained in depth

Each of these also has a matching comment block directly in the file
itself — this section just gives you the fuller picture in one place.

### 9.1 Replace the demo login with a real identity provider
**File:** `api/routes/auth.py`
Right now, `_DEMO_USERS` is a hardcoded dictionary of 3 fake accounts —
fine for testing, never acceptable in production. Real options, in order
of complexity:
- **Database table**: a `users` table storing `username`,
  `password_hash`, `role`; query it instead of the dict.
- **LDAP/Active Directory**: if your company already has a corporate
  directory, authenticate by attempting an LDAP "bind" with the
  submitted credentials instead of comparing local password hashes.
- **SSO/OIDC** (Okta, Azure AD/Entra ID): you don't implement login at
  all — you redirect to the SSO provider and this endpoint validates the
  token it hands back instead.
Whichever you pick, nothing else changes — `create_access_token(user_id, role)`
in `api/dependencies.py` is called the same way regardless of how you
verified the identity.

### 9.2 Confirm real Oracle EBS endpoints
**File:** `core/data_ingestion/oracle_connector.py`
The endpoint paths and basic-auth scheme in this file are placeholders —
they were never validated against a real Oracle EBS instance. Before
real use: get the actual REST paths and response JSON shape from your
Oracle/IT team, confirm the real auth scheme (likely OAuth2
client-credentials or SOA Gateway, not plain basic-auth), and update
`_BASE_PATHS` plus the response parsing in each method to match.

### 9.3 Move rate limiting into Redis
**File:** `api/dependencies.py`
The current rate limiter (`_rate_limit_store`) is a plain Python
dictionary living in ONE process's memory. The moment you run more than
one copy of this API (which any real deployment will, for reliability),
each copy tracks limits separately — a user could make
`limit × number_of_copies` requests instead of `limit`. Fix: store the
counter in Redis using a sliding-window pattern (a Redis sorted set per
user, dropping entries older than the window, then counting what's
left) so all API instances share one source of truth. Libraries like
`slowapi` implement this pattern for you.

### 9.4 Swap the heuristic faithfulness check for real RAGAS
**File:** `core/evaluation/rag_evaluator.py`
This sandbox didn't have internet access to install `ragas`/`datasets`,
so a crude word-overlap heuristic stands in for now. Once you
`pip install ragas datasets` (already in `requirements.txt`), the file
automatically detects the real package and switches over — no code
changes needed. You will need an LLM configured for RAGAS to use as its
judge (defaults to OpenAI).

### 9.5 Add GraphRAG for multi-hop relationship questions
**File:** `core/retrieval/hybrid_retriever.py`
Plain chunk retrieval struggles with questions like "which customers
share the same coil supplier as Nextech?" — that's a relationship/graph
question, not a "find similar text" question. GraphRAG means building an
entity/relationship graph during ingestion (e.g. in Neo4j: nodes for
customers/products/specs, edges for relationships extracted from
documents) and adding a third retrieval branch that queries the graph,
then fusing its results with BM25 and vector search in
`_reciprocal_rank_fusion`. This is intentionally not built yet (it's
listed as a Phase 5 / advanced extension in the original spec) — the
class is structured so adding it later is a clean addition, not a
rewrite.

---

## 10. A note on the two Excel files

You mentioned both uploaded files are demo sheets you made yourself, not
the exact real production files. That actually made them a great test
case — they exposed real structural quirks (a sheet that's just an
unrelated embedded screenshot, an empty placeholder sheet, inconsistent
column counts per sheet, a column header typo'd as "cutomer name", no
literal "weld type" column in ESOR at all) that a hand-built synthetic
test fixture would never have caught. Expect your REAL files to have
their own quirks too — the shape-detection and "report uncertainty
instead of guessing" patterns built here (`detect_sheet_shape`,
`resolve_column_detailed`) are exactly the kind of defenses meant to
survive that, but always re-validate column names/aliases
(`core/data_ingestion/excel_loader.py`'s `_ALIASES` dict) against your
actual production headers before trusting the tools on real data.

---

## 11. How to keep learning from this project

A good way to internalize this codebase: pick ONE interview topic from
section 6, open the file(s) listed, and try to explain out loud (or
write down) what each line does BEFORE reading the comment blocks marked
BEGINNER GUIDE / INTERVIEW ANGLE / PRODUCTION UPGRADE PATH — then check
yourself against the comments. Repeat for each topic. The comments are
deliberately written to also tell you the "upgrade path" for each piece,
so once you understand the current scaffold, you'll already know what a
more senior engineer would change about it next — which is exactly the
kind of thing interviewers like to hear.
